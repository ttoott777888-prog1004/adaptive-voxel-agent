from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Iterable, Tuple

from ..scene.state import SceneState
from .episode_memory import EpisodeMemory, Dir

Pos = Tuple[int, int, int]

@dataclass(slots=True)
class EpisodeRewardConfig:
    # 성장(ΔN/T) 기준치: 이 값보다 높으면 성장 항이 1에 수렴합니다.
    growth_ref: float = 0.70

    # 가중치
    w_growth: float = 1.0
    w_frontier: float = 0.40
    w_dir_entropy: float = 0.20
    w_unsupported: float = 1.40

    # 리셋 사유별 패널티
    penalty_cap: float = 1.00
    penalty_stuck: float = 1.60
    penalty_no_candidates: float = 2.50

    # cap을 "너무 빨리" 맞으면 추가 벌점
    cap_time_target: int = 1000

    # frontier 계산 샘플 수 (N이 커져도 비용 안정화)
    frontier_sample_n: int = 220

def _iter_cube_positions(state: SceneState) -> list[Pos]:
    cubes = getattr(state, "cubes", {})
    if isinstance(cubes, dict):
        vals = cubes.values()
    else:
        vals = list(cubes)
    out: list[Pos] = []
    for c in vals:
        pos = getattr(c, "pos", None)
        if not isinstance(pos, (list, tuple)) or len(pos) < 3:
            continue
        x = int(round(float(pos[0])))
        y = int(round(float(pos[1])))
        z = int(round(float(pos[2])))
        out.append((x, y, z))
    return out

def _dir_entropy_01(dir_counts: dict[Dir, int]) -> float:
    total = sum(int(v) for v in dir_counts.values())
    if total <= 0:
        return 0.0
    # 정규화된 엔트로피: 0..1
    ent = 0.0
    for v in dir_counts.values():
        p = float(v) / float(total)
        if p > 1e-12:
            ent -= p * math.log(p)
    return float(ent) / math.log(26.0)

def _frontier_mean_01(state: SceneState, pos_list: list[Pos], cfg: EpisodeRewardConfig, rng: random.Random) -> float:
    if not pos_list:
        return 0.0
    occ = set(pos_list)
    bounds = getattr(state, "bounds", None)
    if bounds is None:
        return 0.0

    # 샘플링
    sample = pos_list
    if len(pos_list) > int(cfg.frontier_sample_n):
        sample = rng.sample(pos_list, int(cfg.frontier_sample_n))

    def in_bounds(p: Pos) -> bool:
        x, y, z = p
        return (int(bounds.x_min) <= x <= int(bounds.x_max) and
                int(bounds.y_min) <= y <= int(bounds.y_max) and
                int(bounds.z_min) <= z <= int(bounds.z_max))

    neigh: list[Dir] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                neigh.append((dx, dy, dz))

    tot = 0.0
    for (x, y, z) in sample:
        free = 0
        for (dx, dy, dz) in neigh:
            q = (x + dx, y + dy, z + dz)
            if not in_bounds(q):
                continue
            if q not in occ:
                free += 1
        tot += float(free) / 26.0
    return float(tot) / float(len(sample))

def compute_episode_reward(state: SceneState, mem: EpisodeMemory, reason: str, cfg: EpisodeRewardConfig, rng: random.Random | None = None) -> dict[str, Any]:
    """에피소드 보상과 주요 지표를 계산합니다.

    반환: {"R": float, "metrics": {...}}
    """
    rng = rng or random.Random(0)

    T = max(1, mem.episode_len())
    dN = mem.delta_cubes()
    growth = (float(dN) / float(T))
    g01 = 0.0
    if cfg.growth_ref > 1e-9:
        g01 = growth / float(cfg.growth_ref)
    if g01 < 0.0:
        g01 = 0.0
    if g01 > 1.0:
        g01 = 1.0

    # frontier: (1) observe로 누적된 값, (2) 종료 시점 샘플 스캔 값
    pos_list = _iter_cube_positions(state)
    frontier_scan = _frontier_mean_01(state, pos_list, cfg, rng)
    frontier_obs = mem.frontier_mean()
    frontier = 0.65 * float(frontier_scan) + 0.35 * float(frontier_obs)

    # 공중 성향
    unsupported = mem.unsupported_ratio()

    # 방향 엔트로피
    dir_ent = _dir_entropy_01(mem.dir_counts)

    # 리셋 패널티
    pen = 0.0
    if reason == "no_candidates":
        pen = float(cfg.penalty_no_candidates)
    elif reason == "stuck_or_no_growth":
        pen = float(cfg.penalty_stuck)
    elif reason == "cap_reached":
        pen = float(cfg.penalty_cap)

    cap_rush = 0.0
    if reason == "cap_reached":
        tgt = int(cfg.cap_time_target)
        if tgt > 0 and T < tgt:
            cap_rush = float(tgt - T) / float(tgt)

    growth_term = float(cfg.w_growth) * g01
    frontier_term = float(cfg.w_frontier) * frontier
    dir_term = float(cfg.w_dir_entropy) * dir_ent
    unsupported_term = float(cfg.w_unsupported) * unsupported

    R = growth_term + frontier_term + dir_term - unsupported_term - pen - cap_rush

    max_y = 0.0
    if pos_list:
        max_y = float(max(y for (_, y, _) in pos_list))
    y_max = float(getattr(getattr(state, "bounds", None), "y_max", 1.0) or 1.0)
    height01 = 0.0 if y_max <= 1e-9 else max(0.0, min(1.0, max_y / y_max))

    return {
        "R": float(R),
        "metrics": {
            "reason": str(reason),
            "T": int(T),
            "dN": int(dN),
            "growth": float(growth),
            "g01": float(g01),
            "frontier": float(frontier),
            "frontier_scan": float(frontier_scan),
            "frontier_obs": float(frontier_obs),
            "unsupported": float(unsupported),
            "dir_entropy": float(dir_ent),
            "height01": float(height01),
            "penalty": float(pen),
            "cap_rush": float(cap_rush),
            "cube_count_end": int(mem.cube_count_last),
        }
    }
