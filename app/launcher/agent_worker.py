"""Agent child entrypoint; a named event supports stop from another terminal."""


def main():
    import logging
    import os
    from web_agent.app.launcher.windows import NativeWindows
    from web_agent.app.cli import main as agent_main
    from web_agent.app.paths import DEFAULT_PATHS
    from web_agent.storage.active_run import SESSION_ENV, finish_active
    try:
        NativeWindows().listen_for_interrupt()
        return agent_main()
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            finish_active(DEFAULT_PATHS.runtime_directory, os.environ.get(SESSION_ENV))
        except Exception as exc:
            logging.getLogger(__name__).warning("active task cleanup unavailable: error_type=%s", type(exc).__name__)


if __name__ == "__main__":
    raise SystemExit(main())
