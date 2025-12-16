from __future__ import annotations

import random
from pathlib import Path
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..protocol.types import Bounds
from ..scene.state import SceneState
from ..learning.episode_memory import EpisodeMemory
from ..learning.reward import EpisodeRewardConfig, compute_episode_reward
from ..learning.learner import BanditArm, BanditTuner, DirectionLearner, AdaptiveLearner
from ..learning.param_store import ParamStore


def _iter_cubes(state: SceneState) -> list[Any]:
    cubes = getattr(state, "cubes", [])
    if isinstance(cubes, dict):
        return list(cubes.values())
    return list(cubes)


def _quant_pos(cube: Any) -> tuple[int, int, int] | None:
    if cube is None:
        return None
    pos = getattr(cube, "pos", None)
    if isinstance(pos, (list, tuple)) and len(pos) >= 3:
        return (int(round(float(pos[0]))), int(round(float(pos[1]))), int(round(float(pos[2]))))

    # 호환: Cube(x,y,z) 타입일 경우
    x = getattr(cube, "x", None)
    y = getattr(cube, "y", None)
    z = getattr(cube, "z", None)
    if x is not None and y is not None and z is not None:
        try:
            return (int(round(float(x))), int(round(float(y))), int(round(float(z))))
        except Exception:
            return None
    return None


@dataclass(slots=True)
class ScoreWeights:
    # [개선] 기본값을 중립적으로 설정하여 특정 방향(위/옆) 강요 제거
    support: float = 6.0
    novelty: float = 2.2
    spread: float = 0.0   # 0.08 -> 0.0 (옆으로 퍼지는 것에 대한 편견 제거)
    height: float = 0.0   # 0.03 -> 0.0 (무조건 위로 가려는 성질 제거)
    dir_w: float = 0.6
    air_penalty: float = 12.0
    noise: float = 0.05   # 0.02 -> 0.05 (랜덤성/창의성 약간 증가)

    def to_dict(self) -> dict[str, Any]:
        return {
            "support": float(self.support),
            "novelty": float(self.novelty),
            "spread": float(self.spread),
            "height": float(self.height),
            "dir_w": float(self.dir_w),
            "air_penalty": float(self.air_penalty),
            "noise": float(self.noise),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ScoreWeights:
        w = ScoreWeights()
        try:
            w.support = float(d.get("support", w.support))
            w.novelty = float(d.get("novelty", w.novelty))
            w.spread = float(d.get("spread", w.spread))
            w.height = float(d.get("height", w.height))
            w.dir_w = float(d.get("dir_w", w.dir_w))
            w.air_penalty = float(d.get("air_penalty", w.air_penalty))
            w.noise = float(d.get("noise", w.noise))
        except Exception:
            pass
        return w


@dataclass(slots=True)
class EngineParams:
    # 서버가 쓰는 것
    action_budget: int = 240

    # [개선] 대규모 확장을 위한 설정 변경
    max_cubes: int = 5000       # 2048 -> 5000 (최대 큐브 수 증가)

    # 정책 핵심 파라미터
    dup_prob: float = 0.55
    pick_top_k: int = 6         # 4 -> 6 (더 다양한 후보 선택 허용)
    probe_n: int = 100          # 48 -> 100 (시각적 탐색 범위 대폭 확대)

    # 리셋/정체 감지
    episode_cap: int = 6000     # 2200 -> 6000 (거대 구조물을 위한 충분한 시간 확보)
    reset_cooldown: int = 240
    stuck_window: int = 80
    head_move_eps: float = 0.001

    # 시각적 보조
    color_on_dup: bool = True
    color_on_move: bool = True

    # 점수 가중치
    weights: ScoreWeights = field(default_factory=ScoreWeights)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_budget": int(self.action_budget),
            "max_cubes": int(self.max_cubes),
            "dup_prob": float(self.dup_prob),
            "pick_top_k": int(self.pick_top_k),
            "probe_n": int(self.probe_n),
            "episode_cap": int(self.episode_cap),
            "reset_cooldown": int(self.reset_cooldown),
            "stuck_window": int(self.stuck_window),
            "head_move_eps": float(self.head_move_eps),
            "color_on_dup": bool(self.color_on_dup),
            "color_on_move": bool(self.color_on_move),
            "weights": self.weights.to_dict(),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> EngineParams:
        p = EngineParams()
        try:
            p.action_budget = int(d.get("action_budget", p.action_budget))
            p.max_cubes = int(d.get("max_cubes", p.max_cubes))
            p.dup_prob = float(d.get("dup_prob", p.dup_prob))
            p.pick_top_k = int(d.get("pick_top_k", p.pick_top_k))
            p.probe_n = int(d.get("probe_n", p.probe_n))
            p.episode_cap = int(d.get("episode_cap", p.episode_cap))
            p.reset_cooldown = int(d.get("reset_cooldown", p.reset_cooldown))
            p.stuck_window = int(d.get("stuck_window", p.stuck_window))
            p.head_move_eps = float(d.get("head_move_eps", p.head_move_eps))
            p.color_on_dup = bool(d.get("color_on_dup", p.color_on_dup))
            p.color_on_move = bool(d.get("color_on_move", p.color_on_move))
            w = d.get("weights", {})
            if isinstance(w, dict):
                p.weights = ScoreWeights.from_dict(w)
        except Exception:
            pass
        return p


@dataclass(slots=True)
class EnginePolicyConfig:
    bounds: Bounds = field(default_factory=Bounds)
    reward_cfg: EpisodeRewardConfig = field(default_factory=EpisodeRewardConfig)

    # 학습 저장 위치
    store_filename: str = "adaptive_policy.json"
    schema_version: int = 1

    # 밴딧 팔 개수/탐색 강도
    bandit_ucb_c: float = 1.2

    # 방향 학습
    dir_lr: float = 0.08
    dir_baseline_beta: float = 0.10
    dir_decay_on_reset: float = 0.03


class EnginePolicy:
    """절차적 성장 + (에피소드 보상 기반) 적응형 학습 정책."""

    def __init__(
        self,
        params: EngineParams | None = None,
        *,
        cfg: EnginePolicyConfig | None = None,
        rng: random.Random | None = None,
        store_dir: str | None = None,
        enable_adapt: bool = True,
    ) -> None:
        self.cfg = cfg or EnginePolicyConfig()
        self.rng = rng or random.Random(0)

        self.params = params or EngineParams()
        self.enable_adapt = bool(enable_adapt)

        # 내부 상태
        self._last_probes: list[dict[str, Any]] = []
        self._visited: set[tuple[int, int, int]] = set()

        self._since_reset: int = 10_000
        self._cube_count_hist: deque[int] = deque(maxlen=int(self.params.stuck_window))
        self._head_pos_hist: deque[tuple[int, int, int]] = deque(maxlen=int(self.params.stuck_window))

        # 학습기 구성
        self._default_arms = self._build_default_arms()
        self._store = ParamStore(path=self._resolve_store_path(store_dir))
        self._learner = self._load_or_init_learner()

        # 에피소드 메모리
        self._episode = EpisodeMemory()

        self._trend_ema: float = 0.0

    # ========= 외부 제어 =========
    def set_adapt(self, on: bool) -> None:
        self.enable_adapt = bool(on)

    def trend_ema(self) -> float:
        return float(self._learner.reward_ema)

    def policy_status(self) -> dict[str, Any]:
        return {
            "arm_id": self._learner.current_arm_id(),
            "last_reward": float(self._learner.last_reward),
            "reward_ema": float(self._learner.reward_ema),
            "last_metrics": dict(self._learner.last_metrics),
        }

    def last_probes(self) -> list[dict[str, Any]]:
        return list(self._last_probes)

    # ========= 코어 루프 =========
    def decide(self, state: SceneState) -> list[dict[str, Any]]:
        self._ensure_episode_started(state)

        cubes = _iter_cubes(state)
        cube_count = len(cubes)

        max_cubes = getattr(state, "max_cubes", None)
        if max_cubes is None:
            max_cubes = int(self.params.max_cubes)
        else:
            try:
                max_cubes = int(max_cubes)
            except Exception:
                max_cubes = int(self.params.max_cubes)

        # 0) cap 리셋
        if cube_count >= max_cubes or cube_count >= int(self.params.episode_cap):
            self._finalize_episode(state, reason="cap_reached")
            return [{"type": "EPISODE_RESET", "reason": "cap_reached"}]

        # 1) head 선택
        head = self._select_head(cubes)
        if head is None:
            self._finalize_episode(state, reason="no_candidates")
            return [{"type": "EPISODE_RESET", "reason": "no_candidates"}]
        head_id = getattr(head, "id", "1")
        head_p = _quant_pos(head) or (0, 0, 0)

        # 2) 정체 감지
        self._cube_count_hist.append(cube_count)
        self._head_pos_hist.append(head_p)
        self._since_reset += 1

        if self._should_reset():
            self._finalize_episode(state, reason="stuck_or_no_growth")
            return [{"type": "EPISODE_RESET", "reason": "stuck_or_no_growth"}]

        # 3) 후보 생성/스코어링
        cand = self._generate_candidates(state, head_id, head_p)
        if not cand:
            self._finalize_episode(state, reason="no_candidates")
            return [{"type": "EPISODE_RESET", "reason": "no_candidates"}]

        cand.sort(key=lambda x: x[0], reverse=True)

        # probes (시각적 디버그용)
        self._last_probes = []
        nprobe = min(int(self.params.probe_n), len(cand))
        for i in range(nprobe):
            score, (x, y, z), (dx, dy, dz) = cand[i]
            self._last_probes.append(
                {
                    "x": x,
                    "y": y,
                    "z": z,
                    "score": float(score),
                    "dx": dx,
                    "dy": dy,
                    "dz": dz,
                    "color": "#00ff66",
                    "alpha": 0.20,
                }
            )

        top_k = min(int(self.params.pick_top_k), len(cand))
        _, (tx, ty, tz), (dx, dy, dz) = cand[self.rng.randrange(0, top_k)]

        # 4) 액션 선택
        can_dup = cube_count < max_cubes
        if can_dup and self.rng.random() < float(self.params.dup_prob):
            new_id = f"c{getattr(state, 'tick', 0)}_{self.rng.randrange(1_000_000)}"
            self._visited.add((tx, ty, tz))

            out: list[dict[str, Any]] = [
                {
                    "type": "DUPLICATE",
                    "source_id": head_id,
                    "new_id": new_id,
                    "offset": [dx, dy, dz],
                }
            ]
            if self.params.color_on_dup and self.rng.random() < 0.35:
                out.append({"type": "SET_COLOR", "id": new_id, "color": self._rand_color()})
            return out

        self._visited.add((tx, ty, tz))
        out2: list[dict[str, Any]] = [
            {
                "type": "MOVE",
                "id": head_id,
                "pos": [tx, ty, tz],
            }
        ]
        if self.params.color_on_move and self.rng.random() < 0.20:
            out2.append({"type": "SET_COLOR", "id": head_id, "color": self._rand_color()})
        return out2

    def observe(self, applied: list[dict[str, Any]], state: SceneState) -> None:
        if not self._episode.active:
            self._ensure_episode_started(state)

        occ = self._occupancy_set(state)

        head = self._select_head(_iter_cubes(state))
        if head is not None:
            hp = _quant_pos(head)
            if hp is not None:
                fr = self._frontier_01(occ, hp)
                self._episode.record_frontier(fr)

        id_to_pos: dict[str, tuple[int, int, int]] = {}
        for c in _iter_cubes(state):
            cid = getattr(c, "id", None)
            cp = _quant_pos(c)
            if cid is not None and cp is not None:
                id_to_pos[str(cid)] = cp

        for a in applied:
            t = a.get("type")
            if t == "DUPLICATE":
                off = a.get("offset")
                if isinstance(off, (list, tuple)) and len(off) == 3:
                    d = (int(off[0]), int(off[1]), int(off[2]))
                else:
                    d = (0, 0, 0)

                self._episode.record_duplicate(d)

                src_id = str(a.get("source_id", ""))
                sp = id_to_pos.get(src_id)
                if sp is not None:
                    np = (sp[0] + d[0], sp[1] + d[1], sp[2] + d[2])
                    supported = self._has_support(occ, np)
                    self._episode.record_support(supported)

            elif t == "MOVE":
                self._episode.record_move()

        self._episode.end_snapshot(getattr(state, "tick", 0), len(_iter_cubes(state)))

    def finish_episode(self, state: SceneState, reason: str) -> None:
        if not self._episode.active:
            return
        try:
            self._episode.end_snapshot(getattr(state, "tick", 0), len(_iter_cubes(state)))
            pack = compute_episode_reward(
                state,
                self._episode,
                reason=str(reason),
                cfg=self.cfg.reward_cfg,
                rng=self.rng,
            )
            self._learner.on_episode_end(
                float(pack["R"]),
                dict(pack.get("metrics", {})),
                dict(self._episode.dir_counts),
                enable=self.enable_adapt,
            )
            self._save()
        finally:
            self._episode.clear()

    def on_episode_reset(self, *, manual: bool = False) -> None:
        self._visited.clear()
        self._last_probes = []

        self._since_reset = 0
        self._cube_count_hist.clear()
        self._head_pos_hist.clear()

        self._episode.clear()

        self._learner.dir_learner.decay(float(self.cfg.dir_decay_on_reset))
        self._apply_selected_params()

    # ========= 내부 유틸 =========
    def _resolve_store_path(self, store_dir: str | None) -> Path:
        if store_dir:
            return (Path(store_dir).expanduser() / str(self.cfg.store_filename)).resolve()
        return Path(str(self.cfg.store_filename)).resolve()

    def _build_default_arms(self) -> list[BanditArm]:
        """
        [개선] 단순한 설정 대신 4가지 뚜렷한 '성격(Persona)'을 가진 팔(Arm)을 정의합니다.
        AI는 이 중 하나를 선택해 해당 스타일대로 구조물을 짓습니다.
        """
        base = self.params.to_dict()
        arms: list[BanditArm] = []

        def arm(arm_id: str, dup_prob: float, pick_top_k: int, w: ScoreWeights) -> BanditArm:
            p = dict(base)
            p["dup_prob"] = float(dup_prob)
            p["pick_top_k"] = int(pick_top_k)
            p["weights"] = w.to_dict()
            return BanditArm(arm_id=arm_id, params=p)

        # 1. Broad: 옆으로 퍼지는 것을 선호 (Spread 음수, Height 0)
        w_broad = ScoreWeights(support=4.0, novelty=3.0, spread=-0.1, height=0.0, dir_w=0.4, air_penalty=5.0, noise=0.1)
        
        # 2. Tall: 위로 솟구치는 것을 선호 (Height 보너스 있음)
        w_tall  = ScoreWeights(support=6.0, novelty=2.0, spread=0.1, height=0.15, dir_w=0.6, air_penalty=15.0, noise=0.01)
        
        # 3. Dense: 빈틈없이 빽빽하게 채움 (Spread 양수: 퍼짐 억제)
        w_dense = ScoreWeights(support=8.0, novelty=1.0, spread=0.2, height=0.0, dir_w=0.5, air_penalty=10.0, noise=0.0)

        # 4. Chaos: 완전 무작위, 엉뚱한 행동 허용 (Noise 대폭 증가)
        w_chaos = ScoreWeights(support=2.0, novelty=4.0, spread=0.0, height=0.0, dir_w=0.2, air_penalty=0.0, noise=0.3)

        # 전략 등록
        arms.append(arm("broad_mode", 0.60, 6, w_broad))
        arms.append(arm("tall_mode", 0.45, 3, w_tall))
        arms.append(arm("dense_mode", 0.75, 4, w_dense))
        arms.append(arm("chaos_mode", 0.50, 8, w_chaos))

        return arms

    def _load_or_init_learner(self) -> AdaptiveLearner:
        data = self._store.load()
        if isinstance(data, dict) and int(data.get("schema_version", 0)) == int(self.cfg.schema_version):
            try:
                learner = AdaptiveLearner.from_dict(data.get("learner", {}), default_arms=self._default_arms)
                p = data.get("params", {})
                if isinstance(p, dict):
                    self.params = EngineParams.from_dict(p)
                return learner
            except Exception:
                pass

        tuner = BanditTuner(arms=self._default_arms, ucb_c=float(self.cfg.bandit_ucb_c))
        dir_learner = DirectionLearner(lr=float(self.cfg.dir_lr), baseline_beta=float(self.cfg.dir_baseline_beta))
        dir_learner.ensure_full_dirs()
        return AdaptiveLearner(tuner=tuner, dir_learner=dir_learner)

    def _save(self) -> None:
        data = {
            "schema_version": int(self.cfg.schema_version),
            "params": self.params.to_dict(),
            "learner": self._learner.to_dict(),
        }
        self._store.save(data)

    def _apply_selected_params(self) -> None:
        sel = self._learner.select_params()
        try:
            self.params = EngineParams.from_dict(sel)
        except Exception:
            pass
        self._cube_count_hist = deque(self._cube_count_hist, maxlen=int(self.params.stuck_window))
        self._head_pos_hist = deque(self._head_pos_hist, maxlen=int(self.params.stuck_window))

    def _ensure_episode_started(self, state: SceneState) -> None:
        if self._episode.active:
            return
        self._apply_selected_params()
        self._episode.begin(getattr(state, "tick", 0), len(_iter_cubes(state)))

    def _finalize_episode(self, state: SceneState, reason: str) -> None:
        self._episode.end_snapshot(getattr(state, "tick", 0), len(_iter_cubes(state)))

        out = compute_episode_reward(state, self._episode, reason=str(reason), cfg=self.cfg.reward_cfg, rng=self.rng)
        R = float(out["R"])
        metrics = out.get("metrics", {}) if isinstance(out.get("metrics", {}), dict) else {}

        self._learner.on_episode_end(R, metrics, dir_counts=dict(self._episode.dir_counts), enable=bool(self.enable_adapt))
        self._trend_ema = float(self._learner.reward_ema)

        try:
            self._save()
        except Exception:
            pass

    def _select_head(self, cubes: list[Any]) -> Any | None:
        if not cubes:
            return None
        
        # [개선] 제일 높은 큐브만 선택(best_y)하던 로직 삭제
        # 전체 큐브 중 '무작위'로 하나를 골라, 구조물 전체 어디서든 가지가 뻗어나가도록 함
        return self.rng.choice(cubes)

    def _occupancy_set(self, state: SceneState) -> set[tuple[int, int, int]]:
        occ: set[tuple[int, int, int]] = set()
        for c in _iter_cubes(state):
            p = _quant_pos(c)
            if p is not None:
                occ.add(p)
        return occ

    def _in_bounds(self, x: int, y: int, z: int) -> bool:
        b = self.cfg.bounds
        return (
            int(b.x_min) <= x <= int(b.x_max)
            and int(b.y_min) <= y <= int(b.y_max)
            and int(b.z_min) <= z <= int(b.z_max)
        )

    def _frontier_01(self, occ: set[tuple[int, int, int]], p: tuple[int, int, int]) -> float:
        x, y, z = p
        free = 0
        tot = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    q = (x + dx, y + dy, z + dz)
                    if not self._in_bounds(q[0], q[1], q[2]):
                        continue
                    tot += 1
                    if q not in occ:
                        free += 1
        return 0.0 if tot <= 0 else float(free) / float(tot)

    def _has_support(self, occ: set[tuple[int, int, int]], p: tuple[int, int, int]) -> bool:
        x, y, z = p
        if y <= int(self.cfg.bounds.y_min):
            return True
        return (x, y - 1, z) in occ

    def _generate_candidates(
        self,
        state: SceneState,
        head_id: str,
        head_p: tuple[int, int, int],
    ) -> list[tuple[float, tuple[int, int, int], tuple[int, int, int]]]:
        occ = self._occupancy_set(state)
        hx, hy, hz = head_p

        offs: list[tuple[int, int, int]] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    offs.append((dx, dy, dz))

        dir_w = self._learner.dir_learner.dir_w
        out: list[tuple[float, tuple[int, int, int], tuple[int, int, int]]] = []
        w = self.params.weights

        for (dx, dy, dz) in offs:
            tx, ty, tz = hx + dx, hy + dy, hz + dz
            
            # 여기서 ty < hy 체크를 하지 않습니다. 
            # (아래로도 자랄 수 있어야 'Chaos' 모드 등에서 다양한 패턴이 나옴)

            if not self._in_bounds(tx, ty, tz):
                continue
            if (tx, ty, tz) in occ:
                continue

            support = 1.0 if self._has_support(occ, (tx, ty, tz)) else 0.0
            novelty = 1.0 if (tx, ty, tz) not in self._visited else 0.0
            
            # Spread: 가로축(x, z) 거리. w.spread가 0.0이면 패널티 없음
            spread = (abs(tx) + abs(tz)) * float(w.spread)
            
            # Height: 높이. w.height가 0.0이면 높이 가산점 없음
            height = float(ty) * float(w.height)

            dw = float(dir_w.get((dx, dy, dz), 0.0))
            score = (
                float(w.support) * support
                + float(w.novelty) * novelty
                - float(spread)
                + float(height)
                + float(w.dir_w) * dw
                + (self.rng.random() * float(w.noise))
            )

            # 공중 부양 패널티 (지지는 없는데 바닥보다 높은 경우)
            if ty > int(self.cfg.bounds.y_min) and support <= 0.0:
                score -= float(w.air_penalty)

            out.append((float(score), (tx, ty, tz), (dx, dy, dz)))

        return out

    def _should_reset(self) -> bool:
        if self._since_reset < int(self.params.reset_cooldown):
            return False
        win = int(self.params.stuck_window)
        if len(self._cube_count_hist) < win or len(self._head_pos_hist) < win:
            return False

        c0 = self._cube_count_hist[0]
        c1 = self._cube_count_hist[-1]
        no_growth = (c1 - c0) <= 1

        p0 = self._head_pos_hist[0]
        p1 = self._head_pos_hist[-1]
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        dz = float(p1[2] - p0[2])
        moved = (dx * dx + dy * dy + dz * dz) > float(self.params.head_move_eps)

        return bool(no_growth and (not moved))

    def _rand_color(self) -> str:
        h = self.rng.random()
        s = 0.65 + 0.35 * self.rng.random()
        v = 0.70 + 0.30 * self.rng.random()
        r, g, b = self._hsv_to_rgb(h, s, v)
        return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"

    @staticmethod
    def _hsv_to_rgb(h: float, s: float, v: float) -> tuple[float, float, float]:
        h = h % 1.0
        i = int(h * 6.0)
        f = (h * 6.0) - i
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)
        i = i % 6
        if i == 0:
            return (v, t, p)
        if i == 1:
            return (q, v, p)
        if i == 2:
            return (p, v, t)
        if i == 3:
            return (p, q, v)
        if i == 4:
            return (t, p, v)
        return (v, p, q)