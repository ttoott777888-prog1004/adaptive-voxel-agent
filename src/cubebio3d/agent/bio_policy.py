from __future__ import annotations
import math
from dataclasses import dataclass, asdict
from typing import Any
from ..scene.state import SceneState

def _hex_color_from_height(y: float, y_max: float = 20.0) -> str:
    t = 0.0 if y_max <= 1e-6 else max(0.0, min(1.0, y / y_max))
    r = int(120 + 120 * t)
    g = int(211 - 160 * t)
    b = int(252 - 80 * t)
    return f"#{r:02x}{g:02x}{b:02x}"

def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v

@dataclass
class BioParams:
    spawn_per_tick: int = 1
    action_budget: int = 24
    radius_base: float = 0.35
    radius_jitter: float = 0.18
    pull_strength: float = 0.92
    yaw_speed: float = 0.08
    yaw_height_gain: float = 0.12
    taper_strength: float = 0.35
    highlight_color: str = "#fbbf24"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BioParams":
        p = cls()
        for k in p.to_dict().keys():
            if k in d:
                setattr(p, k, d[k])
        p.spawn_per_tick = int(_clamp(int(p.spawn_per_tick), 0, 2))
        p.action_budget = int(_clamp(int(p.action_budget), 8, 64))
        p.radius_base = float(_clamp(float(p.radius_base), 0.15, 1.50))
        p.radius_jitter = float(_clamp(float(p.radius_jitter), 0.00, 1.00))
        p.pull_strength = float(_clamp(float(p.pull_strength), 0.80, 0.98))
        p.yaw_speed = float(_clamp(float(p.yaw_speed), 0.00, 0.30))
        p.yaw_height_gain = float(_clamp(float(p.yaw_height_gain), 0.00, 0.40))
        p.taper_strength = float(_clamp(float(p.taper_strength), 0.00, 0.70))
        return p

@dataclass
class BioPolicy:
    params: BioParams
    enable_adapt: bool = True
    _trend_ema: float = 0.0
    _last_score: float | None = None

    def set_adapt(self, on: bool) -> None:
        self.enable_adapt = bool(on)

    def trend_ema(self) -> float:
        return float(self._trend_ema)

    def decide(self, st: SceneState) -> list[dict[str, Any]]:
        actions: list[dict[str, Any]] = []
        cubes = list(st.cubes.values())
        if not cubes:
            return actions
        top = max(cubes, key=lambda c: c.pos[1])
        base_id = "1" if "1" in st.cubes else top.id
        next_id_int = self._next_id_int(st)
        want_more = len(st.cubes) < min(st.max_cubes, 80)

        spawn_count = 0
        while want_more and spawn_count < int(self.params.spawn_per_tick):
            layer = len(st.cubes) + spawn_count
            ang = (st.tick * 0.15) + (layer * 0.35)
            radius = self.params.radius_base + self.params.radius_jitter * math.sin(st.tick * 0.07)
            nx = radius * math.cos(ang)
            nz = radius * math.sin(ang)
            ny = min(st.bounds.y_max, top.pos[1] + 1.05)
            new_id = str(next_id_int); next_id_int += 1
            actions.append({"type":"DUPLICATE","source_id":base_id,"new_id":new_id,"offset":[nx, ny - st.cubes[base_id].pos[1], nz]})
            spawn_count += 1
            if len(st.cubes) + spawn_count >= st.max_cubes:
                break

        budget = int(self.params.action_budget) - len(actions)
        if budget <= 0:
            return actions

        selected_id = top.id
        for c in cubes:
            if budget <= 0:
                break
            tx = c.pos[0] * float(self.params.pull_strength)
            tz = c.pos[2] * float(self.params.pull_strength)
            ty = c.pos[1]
            actions.append({"type":"MOVE","id":c.id,"pos":[tx, ty, tz]}); budget -= 1
            if budget <= 0: break
            yaw = (st.tick * float(self.params.yaw_speed)) + (c.pos[1] * float(self.params.yaw_height_gain))
            actions.append({"type":"ROTATE_YAW","id":c.id,"yaw":yaw}); budget -= 1
            if budget <= 0: break
            t = max(0.0, min(1.0, c.pos[1] / max(1e-6, st.bounds.y_max)))
            s = 1.0 - float(self.params.taper_strength) * t
            actions.append({"type":"SCALE","id":c.id,"scale":[s, 1.0, s]}); budget -= 1
            if budget <= 0: break
            col = str(self.params.highlight_color) if c.id == selected_id else _hex_color_from_height(c.pos[1], st.bounds.y_max)
            actions.append({"type":"SET_COLOR","id":c.id,"color":col}); budget -= 1
        return actions

    def adapt_after_score(self, score: float) -> None:
        if not self.enable_adapt:
            self._last_score = score
            return
        if self._last_score is None:
            self._last_score = score
            return
        delta = score - float(self._last_score)
        self._last_score = score
        alpha = 0.10
        self._trend_ema = (1 - alpha) * float(self._trend_ema) + alpha * float(delta)

        t = float(self._trend_ema)
        p = self.params

        if t < -0.05:
            p.spawn_per_tick = int(_clamp(p.spawn_per_tick - 1, 0, 2))
            p.radius_base = float(_clamp(p.radius_base + 0.03, 0.15, 1.50))
            p.pull_strength = float(_clamp(p.pull_strength - 0.01, 0.80, 0.98))
            p.taper_strength = float(_clamp(p.taper_strength + 0.01, 0.00, 0.70))
        elif t > 0.05:
            p.spawn_per_tick = int(_clamp(p.spawn_per_tick + 1, 0, 2))
            p.radius_base = float(_clamp(p.radius_base - 0.02, 0.15, 1.50))
            p.pull_strength = float(_clamp(p.pull_strength + 0.005, 0.80, 0.98))
            p.taper_strength = float(_clamp(p.taper_strength - 0.005, 0.00, 0.70))

        self.params = BioParams.from_dict(p.to_dict())

    def _next_id_int(self, st: SceneState) -> int:
        mx = 0
        for k in st.cubes.keys():
            try: mx = max(mx, int(k))
            except Exception: continue
        return mx + 1
