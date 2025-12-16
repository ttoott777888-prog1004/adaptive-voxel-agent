from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

Dir = Tuple[int, int, int]

def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v

@dataclass(slots=True)
class BanditArm:
    """밴딧 팔: 파라미터/가중치 세트."""
    arm_id: str
    params: Dict[str, Any]  # 직렬화 가능한 dict
    n: int = 0
    mean: float = 0.0

    def ucb_score(self, total_n: int, c: float) -> float:
        if self.n <= 0:
            return float("inf")
        return self.mean + float(c) * math.sqrt(math.log(max(1, total_n)) / float(self.n))

    def update(self, reward: float) -> None:
        r = float(reward)
        self.n += 1
        # online mean
        self.mean += (r - self.mean) / float(self.n)

@dataclass(slots=True)
class BanditTuner:
    """UCB1 기반 파라미터 세트 선택/업데이트."""
    arms: List[BanditArm]
    ucb_c: float = 1.2
    _total_updates: int = 0
    _current_arm_id: str | None = None

    def select(self) -> BanditArm:
        if not self.arms:
            raise RuntimeError("BanditTuner: arms is empty")

        # 1) 아직 한 번도 안 뽑힌 팔 우선
        for a in self.arms:
            if a.n <= 0:
                self._current_arm_id = a.arm_id
                return a

        total = sum(a.n for a in self.arms)
        best = max(self.arms, key=lambda a: a.ucb_score(total, self.ucb_c))
        self._current_arm_id = best.arm_id
        return best

    def update_current(self, reward: float) -> None:
        if self._current_arm_id is None:
            return
        for a in self.arms:
            if a.arm_id == self._current_arm_id:
                a.update(float(reward))
                self._total_updates += 1
                return

    def current_arm(self) -> BanditArm | None:
        if self._current_arm_id is None:
            return None
        for a in self.arms:
            if a.arm_id == self._current_arm_id:
                return a
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ucb_c": float(self.ucb_c),
            "total_updates": int(self._total_updates),
            "current_arm_id": self._current_arm_id,
            "arms": [
                {"arm_id": a.arm_id, "params": a.params, "n": int(a.n), "mean": float(a.mean)}
                for a in self.arms
            ],
        }

    @staticmethod
    def from_dict(d: Dict[str, Any], default_arms: List[BanditArm]) -> BanditTuner:
        # default_arms의 params를 기준으로, 저장된 n/mean만 입히는 방식 (스키마 변화 안전)
        tuner = BanditTuner(arms=default_arms, ucb_c=float(d.get("ucb_c", 1.2)))
        tuner._total_updates = int(d.get("total_updates", 0))
        tuner._current_arm_id = d.get("current_arm_id") or None
        by_id = {a.arm_id: a for a in tuner.arms}
        for a in d.get("arms", []) if isinstance(d.get("arms", []), list) else []:
            if not isinstance(a, dict):
                continue
            arm_id = a.get("arm_id")
            if arm_id in by_id:
                by_id[arm_id].n = int(a.get("n", by_id[arm_id].n))
                by_id[arm_id].mean = float(a.get("mean", by_id[arm_id].mean))
        return tuner

@dataclass(slots=True)
class DirectionLearner:
    """26방향 dir_w를 에피소드 보상 기반으로 업데이트."""
    lr: float = 0.08
    baseline_beta: float = 0.10
    w_min: float = -2.5
    w_max: float = 2.5
    baseline: float = 0.0
    dir_w: Dict[Dir, float] = field(default_factory=dict)

    def ensure_full_dirs(self) -> None:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    self.dir_w.setdefault((dx, dy, dz), 0.0)

    def update(self, reward: float, dir_counts: Dict[Dir, int]) -> None:
        self.ensure_full_dirs()
        r = float(reward)
        # baseline EMA
        self.baseline = (1.0 - self.baseline_beta) * float(self.baseline) + self.baseline_beta * r
        adv = r - float(self.baseline)

        total = sum(int(v) for v in dir_counts.values())
        if total <= 0:
            return

        for d, cnt in dir_counts.items():
            if d not in self.dir_w:
                continue
            p = float(cnt) / float(total)
            self.dir_w[d] = _clamp(self.dir_w[d] + (self.lr * adv * p), self.w_min, self.w_max)

    def decay(self, rate: float) -> None:
        if rate <= 0.0:
            return
        self.ensure_full_dirs()
        for k in list(self.dir_w.keys()):
            self.dir_w[k] *= (1.0 - float(rate))
            self.dir_w[k] = _clamp(self.dir_w[k], self.w_min, self.w_max)

    def to_dict(self) -> Dict[str, Any]:
        def kstr(d: Dir) -> str:
            return f"{d[0]},{d[1]},{d[2]}"
        return {
            "lr": float(self.lr),
            "baseline_beta": float(self.baseline_beta),
            "baseline": float(self.baseline),
            "w_min": float(self.w_min),
            "w_max": float(self.w_max),
            "dir_w": {kstr(k): float(v) for k, v in self.dir_w.items()},
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> DirectionLearner:
        lr = float(d.get("lr", 0.08))
        bb = float(d.get("baseline_beta", 0.10))
        wmin = float(d.get("w_min", -2.5))
        wmax = float(d.get("w_max", 2.5))
        baseline = float(d.get("baseline", 0.0))
        raw = d.get("dir_w", {})
        out: Dict[Dir, float] = {}
        if isinstance(raw, dict):
            for ks, v in raw.items():
                if not isinstance(ks, str):
                    continue
                parts = ks.split(",")
                if len(parts) != 3:
                    continue
                try:
                    dx, dy, dz = int(parts[0]), int(parts[1]), int(parts[2])
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    out[(dx, dy, dz)] = float(v)
                except Exception:
                    continue
        obj = DirectionLearner(lr=lr, baseline_beta=bb, w_min=wmin, w_max=wmax, baseline=baseline, dir_w=out)
        obj.ensure_full_dirs()
        return obj

@dataclass(slots=True)
class AdaptiveLearner:
    """밴딧 + 방향학습을 묶은 상위 학습기."""
    tuner: BanditTuner
    dir_learner: DirectionLearner
    reward_ema_alpha: float = 0.08
    reward_ema: float = 0.0
    last_reward: float = 0.0
    last_metrics: Dict[str, Any] = field(default_factory=dict)

    def on_episode_end(self, reward: float, metrics: Dict[str, Any], dir_counts: Dict[Dir, int], enable: bool) -> None:
        r = float(reward)
        self.last_reward = r
        self.last_metrics = dict(metrics)
        self.reward_ema = (1.0 - self.reward_ema_alpha) * float(self.reward_ema) + self.reward_ema_alpha * r
        if not enable:
            return
        self.tuner.update_current(r)
        self.dir_learner.update(r, dir_counts)

    def select_params(self) -> Dict[str, Any]:
        arm = self.tuner.select()
        return dict(arm.params)

    def current_arm_id(self) -> str | None:
        a = self.tuner.current_arm()
        return None if a is None else a.arm_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reward_ema_alpha": float(self.reward_ema_alpha),
            "reward_ema": float(self.reward_ema),
            "last_reward": float(self.last_reward),
            "last_metrics": dict(self.last_metrics),
            "tuner": self.tuner.to_dict(),
            "dir_learner": self.dir_learner.to_dict(),
        }

    @staticmethod
    def from_dict(d: Dict[str, Any], default_arms: List[BanditArm]) -> AdaptiveLearner:
        tuner_raw = d.get("tuner", {}) if isinstance(d.get("tuner", {}), dict) else {}
        tuner = BanditTuner.from_dict(tuner_raw, default_arms=default_arms)
        dir_raw = d.get("dir_learner", {}) if isinstance(d.get("dir_learner", {}), dict) else {}
        dir_learner = DirectionLearner.from_dict(dir_raw)
        obj = AdaptiveLearner(tuner=tuner, dir_learner=dir_learner)
        obj.reward_ema_alpha = float(d.get("reward_ema_alpha", obj.reward_ema_alpha))
        obj.reward_ema = float(d.get("reward_ema", obj.reward_ema))
        obj.last_reward = float(d.get("last_reward", obj.last_reward))
        lm = d.get("last_metrics", {})
        if isinstance(lm, dict):
            obj.last_metrics = dict(lm)
        return obj
