"""Agent child entrypoint; a named event supports stop from another terminal."""


def main():
    from web_agent.app.launcher.windows import NativeWindows
    from web_agent.app.cli import main as agent_main
    try:
        NativeWindows().listen_for_interrupt()
        return agent_main()
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
