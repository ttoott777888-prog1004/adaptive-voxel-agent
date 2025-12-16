from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

Dir = Tuple[int, int, int]

@dataclass(slots=True)
class EpisodeMemory:
    """에피소드 단위 경험(trajectory) 요약.

    - 서버 틱 루프에서 `policy.observe(applied, state)`를 호출할 때 누적됩니다.
    - 리셋(EPISODE_RESET) 직전에 `compute_episode_reward(...)`가 이 데이터를 사용합니다.
    """
    active: bool = False
    tick_start: int = 0
    cube_count_start: int = 0

    tick_last: int = 0
    cube_count_last: int = 0

    dup_count: int = 0
    move_count: int = 0

    # DUPLICATE 방향 분포
    dir_counts: Dict[Dir, int] = field(default_factory=dict)

    # 공중(지지 없음) 성향 카운트 (관측 시점의 state에서 판정)
    unsupported_new_cubes: int = 0
    observed_new_cubes: int = 0

    # 확장 가능성(Frontier) 샘플 통계: observe()에서 가볍게 누적
    frontier_sum: float = 0.0
    frontier_n: int = 0
    frontier_min: float = 1.0

    def begin(self, tick: int, cube_count: int) -> None:
        self.active = True
        self.tick_start = int(tick)
        self.cube_count_start = int(cube_count)
        self.tick_last = int(tick)
        self.cube_count_last = int(cube_count)

        self.dup_count = 0
        self.move_count = 0
        self.dir_counts.clear()

        self.unsupported_new_cubes = 0
        self.observed_new_cubes = 0

        self.frontier_sum = 0.0
        self.frontier_n = 0
        self.frontier_min = 1.0

    def end_snapshot(self, tick: int, cube_count: int) -> None:
        self.tick_last = int(tick)
        self.cube_count_last = int(cube_count)

    def clear(self) -> None:
        self.active = False

    def record_duplicate(self, d: Dir) -> None:
        self.dup_count += 1
        self.dir_counts[d] = int(self.dir_counts.get(d, 0)) + 1

    def record_move(self) -> None:
        self.move_count += 1

    def record_frontier(self, v01: float) -> None:
        # v01은 0..1 정규화(권장)
        v = 0.0 if v01 < 0.0 else 1.0 if v01 > 1.0 else float(v01)
        self.frontier_sum += v
        self.frontier_n += 1
        if v < self.frontier_min:
            self.frontier_min = v

    def record_support(self, supported: bool) -> None:
        self.observed_new_cubes += 1
        if not supported:
            self.unsupported_new_cubes += 1

    def episode_len(self) -> int:
        if not self.active:
            return 0
        return max(0, int(self.tick_last) - int(self.tick_start) + 1)

    def delta_cubes(self) -> int:
        if not self.active:
            return 0
        return int(self.cube_count_last) - int(self.cube_count_start)

    def unsupported_ratio(self) -> float:
        if self.observed_new_cubes <= 0:
            return 0.0
        return float(self.unsupported_new_cubes) / float(self.observed_new_cubes)

    def frontier_mean(self) -> float:
        if self.frontier_n <= 0:
            return 0.0
        return float(self.frontier_sum) / float(self.frontier_n)
