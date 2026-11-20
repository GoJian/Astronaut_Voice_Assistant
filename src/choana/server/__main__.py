"""Run the Choana gateway: python -m choana.server [--host 127.0.0.1] [--port 7860]."""

import argparse

import uvicorn


def main() -> None:
    p = argparse.ArgumentParser(description="Choana gateway (web UI + WebRTC voice sessions)")
    p.add_argument("--host", default="127.0.0.1", help="bind address (default: localhost only; use an SSH tunnel)")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    uvicorn.run("choana.server.app:app", host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
