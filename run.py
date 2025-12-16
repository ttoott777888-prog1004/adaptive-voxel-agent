from __future__ import annotations
import asyncio
import os
import sys

# Ensure 'src' is importable without installation.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cubebio3d.runtime.server import run_server  # noqa: E402

def main() -> None:
    host = os.environ.get("CUBEBIO_HOST", "127.0.0.1")
    port = int(os.environ.get("CUBEBIO_PORT", "8000"))
    tick_hz = float(os.environ.get("CUBEBIO_TICK_HZ", "10.0"))
    max_cubes = int(os.environ.get("CUBEBIO_MAX_CUBES", "512"))
    seed = int(os.environ.get("CUBEBIO_SEED", "1234"))
    session_root = os.environ.get("CUBEBIO_SESSION_ROOT", os.path.join(BASE_DIR, "sessions"))
    enable_memory = os.environ.get("CUBEBIO_MEMORY", "1") not in ("0", "false", "False")
    enable_adapt = os.environ.get("CUBEBIO_ADAPT", "1") not in ("0", "false", "False")

    os.makedirs(session_root, exist_ok=True)
    asyncio.run(
        run_server(
            host=host,
            port=port,
            tick_hz=tick_hz,
            max_cubes=max_cubes,
            seed=seed,
            session_root=session_root,
            enable_memory=enable_memory,
            enable_adapt=enable_adapt,
        )
    )

if __name__ == "__main__":
    main()
