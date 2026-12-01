"""Load the existing code tool without preparing its execution environment."""


def create_tools(services):
    from web_agent.tools.packs.code.tools import run_python_in_docker

    return (run_python_in_docker.model_copy(deep=True),)
