"""Unified startup is opt-in; web_agent.main retains its original behavior."""
from web_agent.app.launcher.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
