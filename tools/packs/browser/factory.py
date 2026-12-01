"""Bind one browser session to this capability assembly."""


def create_tools(services):
    from web_agent.tools.packs.browser.tools import make_browser_tool

    return (make_browser_tool(services.browser_session),)
