from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_DEFAULT_MEMORY = {
    "best_score": None,
    "best_params": None,
    "runs": 0,
    "last": {"score": None, "trend_ema": 0.0},
}

def _safe_float(v: Any, default: float) -> float:
    try: return float(v)
    except Exception: return default

@dataclass
class MemoryStore:
    path: Path
    data: dict[str, Any]

    @classmethod
    def open(cls, session_root: str) -> "MemoryStore":
        root = Path(session_root); root.mkdir(parents=True, exist_ok=True)
        p = root / "_memory.json"
        if p.exists():
            try: data = json.loads(p.read_text(encoding="utf-8"))
            except Exception: data = dict(_DEFAULT_MEMORY)
        else:
            data = dict(_DEFAULT_MEMORY)
        if "last" not in data or not isinstance(data["last"], dict):
            data["last"] = dict(_DEFAULT_MEMORY["last"])
        if "runs" not in data: data["runs"] = 0
        return cls(path=p, data=data)

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def get_best_params(self) -> dict[str, Any] | None:
        bp = self.data.get("best_params")
        return bp if isinstance(bp, dict) else None

    def maybe_update_best(self, score: float, params: dict[str, Any]) -> bool:
        best = self.data.get("best_score")
        if best is None or score > float(best):
            self.data["best_score"] = float(score)
            self.data["best_params"] = dict(params)
            return True
        return False

    def update_last(self, score: float, trend_ema: float) -> None:
        self.data["last"]["score"] = float(score)
        self.data["last"]["trend_ema"] = float(trend_ema)

    def bump_runs(self) -> None:
        self.data["runs"] = int(self.data.get("runs", 0)) + 1
