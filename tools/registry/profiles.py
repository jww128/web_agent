"""Current static tool selection; future selectors can use the same registry."""
from types import MappingProxyType

from web_agent.tools.registry.catalog import ToolRegistry, ToolServices


STATIC_PROFILES = MappingProxyType({
    "recon": ("http_request", "dirsearch_scan", "browser", "port_scan"),
    "exploit": ("raw_http_request", "http_request", "source_reader", "run_python_in_docker", "browser", "sqlmap_scan"),
})


def load_static_profiles(*, registry: ToolRegistry | None = None, services: ToolServices | None = None):
    return (registry or ToolRegistry()).select_profiles(STATIC_PROFILES, services or ToolServices())
