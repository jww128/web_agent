"""Stable module entrypoint; application behavior lives in app.cli."""
from web_agent.app.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
