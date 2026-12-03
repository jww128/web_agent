"""Unified local startup, status and explicit shutdown commands."""
import argparse
import json
from pathlib import Path
import sys

from web_agent.app.launcher.config import LaunchConfig
from web_agent.app.launcher.manager import Launcher
from web_agent.app.launcher.state import StateStore
from web_agent.app.launcher.windows import WindowsBackend
from web_agent.app.paths import DEFAULT_PATHS


DEFAULT_STATE_DIRECTORY = DEFAULT_PATHS.deployment_directory / ".services"


def main(argv=None, *, backend=None, store=None):
    parser = argparse.ArgumentParser(prog="python -m web_agent.launch", description=__doc__)
    parser.add_argument("--config", type=Path, help="non-secret TOML configuration (absolute local paths)")
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIRECTORY,
                        help="service registry directory; use the same directory for run/status/stop")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="prepare dependencies and run one Agent")
    run.add_argument("--no-rag", action="store_true", help="explicitly disable RAG; do not start its dependencies")
    run.add_argument("agent_arguments", nargs=argparse.REMAINDER, help="original Agent arguments after --")
    commands.add_parser("status", help="show recorded process liveness without invoking models or RAG")
    commands.add_parser("stop", help="interrupt Agent, then stop registered RAG and Embedding")
    args = parser.parse_args(argv)
    try:
        config = LaunchConfig.read(args.config)
        manager = Launcher(config, StateStore(args.state_dir) if store is None else store,
                           WindowsBackend() if backend is None else backend,
                           report=lambda message: print(message, flush=True))
        if args.command == "run":
            arguments = args.agent_arguments
            if arguments[:1] == ["--"]:
                arguments = arguments[1:]
            if "--snapshot-reviews" in arguments:
                parser.error("use the original CLI for read-only snapshot commands")
            return manager.run(arguments, rag_enabled=not args.no_rag)
        if args.command == "stop":
            manager.stop()
            print("All registered services stopped.", flush=True)
        else:
            print(json.dumps(manager.status(), ensure_ascii=False, indent=2), flush=True)
        return 0
    except KeyboardInterrupt:
        print("Command interrupted; retained services remain registered. Run stop to close them.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Launch control failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
