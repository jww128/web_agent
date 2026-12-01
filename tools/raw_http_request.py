"""Legacy external import; implementation loads only when the tool is requested."""


def __getattr__(name):
    if name == "raw_http_request":
        from web_agent.tools.packs.web.raw_http_request import raw_http_request
        return raw_http_request
    raise AttributeError(name)
