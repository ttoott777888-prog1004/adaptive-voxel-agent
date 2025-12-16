from __future__ import annotations

import asyncio
import colorsys
import json
import random
import time
from dataclasses import dataclass
from importlib import resources
from typing import Any

from aiohttp import WSMsgType, web

from ..agent.engine_policy import EngineParams, EnginePolicy, EnginePolicyConfig
from ..protocol.types import Bounds
from ..scene.state import SceneState
from ..storage.logger import SessionLogger
from ..storage.memory import MemoryStore
from .tick import Ticker


@dataclass
class EngineConfig:
    tick_hz: float
    max_cubes: int
    seed: int
    session_root: str
    enable_memory: bool
    enable_adapt: bool


class Engine:
    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        self.bounds = Bounds()
        self.rng = random.Random(cfg.seed)

        # SceneState가 (bounds, max_cubes, rng)를 받는 구조를 전제로 함
        self.state = SceneState(bounds=self.bounds, max_cubes=cfg.max_cubes, rng=self.rng)

        self.memory = MemoryStore.open(cfg.session_root)

        base_params = EngineParams()
        if cfg.enable_memory:
            best = self.memory.get_best_params()
            if best:
                base_params = EngineParams.from_dict(best)

        self.policy = EnginePolicy(
            params=base_params,
            cfg=EnginePolicyConfig(bounds=self.bounds),
            rng=self.rng,
            store_dir=cfg.session_root,
            enable_adapt=cfg.enable_adapt,
        )

        self.running = False
        self.ws_clients: set[web.WebSocketResponse] = set()

        self.logger = SessionLogger.create(cfg.session_root)
        self.state.reset()

        # ✅ 리셋(에피소드)마다 바뀌는 테마 색
        self.episode_color: str = self._new_episode_color()

        self.memory.bump_runs()
        self.memory.save()

    def _new_episode_color(self) -> str:
        # 밝고 채도 높은 색만 뽑아서 배경 대비 확보
        h = self.rng.random()
        s = 0.80 + 0.20 * self.rng.random()   # 0.80~1.00
        v = 0.85 + 0.15 * self.rng.random()   # 0.85~1.00
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"

    async def close(self) -> None:
        self.logger.close()
        self.memory.save()

    def status_payload(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "tick": self.state.tick,
            "cube_count": len(self.state.cubes),
            "session_id": self.logger.session_id,
            "session_dir": str(self.logger.session_dir),
            "tick_hz": self.cfg.tick_hz,
            "max_cubes": self.cfg.max_cubes,
            "memory_on": bool(self.cfg.enable_memory),
            "adapt_on": bool(self.policy.enable_adapt),
            "best_score": self.memory.data.get("best_score"),
            "trend_ema": self.policy.trend_ema(),
            "params": self.policy.params.to_dict(),
            "policy": self.policy.policy_status(),
            # ✅ 프론트가 fallback 색으로 쓸 수 있도록 노출
            "episode_color": self.episode_color,
        }

    async def broadcast(self, msg_type: str, payload: dict[str, Any]) -> None:
        dead: list[web.WebSocketResponse] = []
        data = json.dumps({"type": msg_type, "payload": payload}, ensure_ascii=False)
        for ws in list(self.ws_clients):
            try:
                await ws.send_str(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    def _safe_probes(self) -> list[dict[str, Any]]:
        # EnginePolicy에 last_probes()가 있는 경우에만 노출
        try:
            fn = getattr(self.policy, "last_probes", None)
            if callable(fn):
                out = fn()
                return out if isinstance(out, list) else []
        except Exception:
            pass
        return []

    def _snapshot_payload(self) -> dict[str, Any]:
        snap = self.state.snapshot()
        if isinstance(snap, dict):
            snap["episode_color"] = self.episode_color
        return snap

    async def engine_loop(self) -> None:
        ticker = Ticker(self.cfg.tick_hz)
        t = time.perf_counter()

        try:
            while True:
                if self.running:
                    actions = self.policy.decide(self.state)

                    # EPISODE_RESET은 상태를 바로 바꾸면 로그/점수가 사라지므로,
                    # 이 틱의 점수/로그/브로드캐스트를 먼저 처리하고 마지막에 리셋합니다.
                    reset_action: dict[str, Any] | None = None
                    if actions and actions[0].get("type") == "EPISODE_RESET":
                        reset_action = dict(actions[0])
                        applied: list[dict[str, Any]] = [reset_action]
                    else:
                        applied = self.apply_actions(actions)

                    score = self.state.score_tower()

                    # 정책 관측(학습용): 리셋 틱에서는 observe를 건너뜁니다.
                    if reset_action is None:
                        try:
                            self.policy.observe(applied, self.state)
                        except Exception:
                            pass

                    trend = self.policy.trend_ema()
                    policy_status = self.policy.policy_status()
                    probes = self._safe_probes()

                    if self.cfg.enable_memory:
                        updated = self.memory.maybe_update_best(score, self.policy.params.to_dict())
                        self.memory.update_last(score, trend)
                        if updated:
                            self.memory.save()

                    self.logger.write_actions({"tick": self.state.tick, "actions": applied})
                    self.logger.write_summary(
                        {
                            "tick": self.state.tick,
                            "cube_count": len(self.state.cubes),
                            "score": score,
                            "trend_ema": trend,
                            "memory_on": bool(self.cfg.enable_memory),
                            "adapt_on": bool(self.policy.enable_adapt),
                            "params": self.policy.params.to_dict(),
                            "policy": policy_status,
                            "episode_color": self.episode_color,
                        }
                    )
                    self.logger.write_snapshot(self.state.snapshot())

                    # ✅ ACTION_BATCH에 probes + episode_color 포함
                    await self.broadcast(
                        "ACTION_BATCH",
                        {
                            "tick": self.state.tick,
                            "actions": applied,
                            "score": score,
                            "trend_ema": trend,
                            "params": self.policy.params.to_dict(),
                            "policy": policy_status,
                            "best_score": self.memory.data.get("best_score"),
                            "probes": probes,
                            "episode_color": self.episode_color,
                        },
                    )

                    await self.broadcast("STATE_SNAPSHOT", self._snapshot_payload())
                    await self.broadcast("SERVER_STATUS", self.status_payload())

                    if reset_action is not None:
                        self.state.reset()
                        try:
                            self.policy.on_episode_reset(manual=False)
                        except Exception:
                            pass

                        # ✅ 리셋마다 테마 색 갱신
                        self.episode_color = self._new_episode_color()

                        await self.broadcast("STATE_SNAPSHOT", self._snapshot_payload())
                        await self.broadcast("SERVER_STATUS", self.status_payload())
                    else:
                        self.state.step_age()
                        self.state.tick += 1
                else:
                    await self.broadcast("SERVER_STATUS", self.status_payload())

                t = await ticker.sleep_next(t)

        except asyncio.CancelledError:
            # 정상 종료 경로
            return

    def apply_actions(self, actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        applied: list[dict[str, Any]] = []
        max_actions = int(self.policy.params.action_budget)

        for a in actions[:max_actions]:
            t = a.get("type")
            ok = False

            if t == "EPISODE_RESET":
                ok = True
            elif t == "DUPLICATE":
                ok = self.state.duplicate_cube(str(a["source_id"]), str(a["new_id"]), list(a["offset"]))
            elif t == "MOVE":
                ok = self.state.move_cube_abs(str(a["id"]), list(a["pos"]))
            elif t == "ROTATE_YAW":
                ok = self.state.rotate_cube_yaw(str(a["id"]), float(a["yaw"]))
            elif t == "SCALE":
                ok = self.state.scale_cube_abs(str(a["id"]), list(a["scale"]))
            elif t == "SET_COLOR":
                ok = self.state.set_color(str(a["id"]), str(a["color"]))

            if ok:
                applied.append(a)

        return applied


async def run_server(
    host: str,
    port: int,
    tick_hz: float,
    max_cubes: int,
    seed: int,
    session_root: str,
    enable_memory: bool,
    enable_adapt: bool,
) -> None:
    cfg = EngineConfig(tick_hz, max_cubes, seed, session_root, enable_memory, enable_adapt)
    engine = Engine(cfg)
    app = web.Application()

    async def _serve_pkg_file(pkg_rel: str, content_type: str) -> web.Response:
        # aiohttp 3.13+ does not allow 'charset=' inside the content_type argument.
        base_ct = content_type
        charset = None
        if ";" in content_type:
            parts = [p.strip() for p in content_type.split(";")]
            base_ct = parts[0]
            for p in parts[1:]:
                if p.lower().startswith("charset="):
                    charset = p.split("=", 1)[1].strip()
                    break

        with resources.files("cubebio3d.web").joinpath(pkg_rel).open("rb") as f:
            body = f.read()

        if charset:
            return web.Response(body=body, content_type=base_ct, charset=charset)
        return web.Response(body=body, content_type=base_ct)

    async def index(request: web.Request) -> web.Response:
        return await _serve_pkg_file("index.html", "text/html; charset=utf-8")

    async def app_js(request: web.Request) -> web.Response:
        return await _serve_pkg_file("app.js", "application/javascript; charset=utf-8")

    async def style_css(request: web.Request) -> web.Response:
        return await _serve_pkg_file("style.css", "text/css; charset=utf-8")

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        engine.ws_clients.add(ws)

        # 접속 직후 초기 상태 전송
        await ws.send_str(json.dumps({"type": "SERVER_STATUS", "payload": engine.status_payload()}, ensure_ascii=False))
        await ws.send_str(json.dumps({"type": "STATE_SNAPSHOT", "payload": engine._snapshot_payload()}, ensure_ascii=False))

        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except Exception:
                    continue

                mtype = data.get("type")
                payload = data.get("payload", {}) or {}

                if mtype == "HELLO":
                    await ws.send_str(json.dumps({"type": "SERVER_STATUS", "payload": engine.status_payload()}, ensure_ascii=False))

                elif mtype == "UI_START":
                    engine.running = True

                elif mtype == "UI_STOP":
                    engine.running = False

                elif mtype == "RESET":
                    engine.running = False
                    try:
                        engine.policy.finish_episode(engine.state, reason="manual_reset")
                    except Exception:
                        pass
                    engine.state.reset()
                    try:
                        engine.policy.on_episode_reset(manual=True)
                    except Exception:
                        pass

                    # ✅ 수동 리셋도 테마 색 갱신
                    engine.episode_color = engine._new_episode_color()

                elif mtype == "UI_SET_FLAGS":
                    if "adapt_on" in payload:
                        engine.policy.set_adapt(bool(payload["adapt_on"]))

                await engine.broadcast("SERVER_STATUS", engine.status_payload())
                await engine.broadcast("STATE_SNAPSHOT", engine._snapshot_payload())

            elif msg.type == WSMsgType.ERROR:
                break

        engine.ws_clients.discard(ws)
        return ws

    app.add_routes(
        [
            web.get("/", index),
            web.get("/app.js", app_js),
            web.get("/style.css", style_css),
            web.get("/ws", ws_handler),
        ]
    )

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host=host, port=port)
    loop_task = asyncio.create_task(engine.engine_loop())

    print(f"서버 시작: http://{host}:{port}")
    print(f"세션: {engine.logger.session_id}  (저장 위치: {engine.logger.session_dir})")
    print(f"기억(Memory): {'ON' if enable_memory else 'OFF'} | 적응(Adapt): {'ON' if enable_adapt else 'OFF'}")
    if enable_memory:
        print(f"기억 파일: {engine.memory.path}")

    try:
        await site.start()
        while True:
            await asyncio.sleep(3600)
    finally:
        loop_task.cancel()
        try:
            await engine.close()
        except Exception:
            pass
        await runner.cleanup()
