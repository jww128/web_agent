"""Local read-only observation console; never starts Agent or dependencies."""
from web_agent.app.viewer.server import main


if __name__ == "__main__":
    raise SystemExit(main())
