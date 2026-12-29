from __future__ import annotations

import argparse

import uvicorn

from .api import create_app
from .config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only hosted bilingual transcription service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    arguments = parser.parse_args()
    settings = Settings.from_env()
    uvicorn.run(
        create_app(settings),
        host=arguments.host,
        port=arguments.port,
        workers=1,
        limit_concurrency=32,
        timeout_keep_alive=5,
        h11_max_incomplete_event_size=8192,
        access_log=False,
    )


if __name__ == "__main__":
    main()
