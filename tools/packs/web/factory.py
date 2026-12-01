"""Load the web pack only on explicit registry selection."""


def create_tools(services):
    from web_agent.tools.packs.web.http_request import http_request
    from web_agent.tools.packs.web.raw_http_request import raw_http_request
    from web_agent.tools.packs.web.source_reader import source_reader
    from web_agent.tools.packs.web.dirsearch_scan import dirsearch_scan
    from web_agent.tools.packs.web.port_scan import port_scan
    from web_agent.tools.packs.web.sqlmap_scan import sqlmap_scan

    return tuple(tool.model_copy(deep=True) for tool in (
        http_request, raw_http_request, source_reader, dirsearch_scan, port_scan, sqlmap_scan,
    ))
