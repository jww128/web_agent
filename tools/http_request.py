"""Legacy external import; implementation loads only when the tool is requested."""


def __getattr__(name):
    if name == "http_request":
        from web_agent.tools.packs.web.http_request import http_request
        return http_request
    raise AttributeError(name)
