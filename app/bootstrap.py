"""Production composition root; import alone never loads environment or services."""
from langgraph.graph.state import CompiledStateGraph
from types import SimpleNamespace
import os
from web_agent.app.paths import DEFAULT_PATHS
from web_agent.context.compression import SUMMARY_EXTRA
from web_agent.domain.fact_fields import configured_fact_fields
from web_agent.rag.client import RagClient, RagSettings
from web_agent.rag.runtime import RagPolicy
from web_agent.runtime.node_persistence import NodePersistence
from web_agent.workflow.entrypoints import _ENTRY_NODES


def load_services(settings):
    # 延迟导入：本地图测试无需初始化模型、知识库或业务工具。
    from langchain.chat_models import init_chat_model
    from web_agent.models.providers.deepseek import DeepSeekToolChat
    from web_agent.tools.registry.profiles import load_static_profiles
    from web_agent.observability.http_capture import install_http_observer
    profiles = load_static_profiles()
    return SimpleNamespace(
        model=install_http_observer(DeepSeekToolChat(model="deepseek-v4-flash", max_tokens=settings.output_reserve, max_retries=0)),
        summarizer=install_http_observer(init_chat_model(model="deepseek-flash", model_provider="deepseek",
                                  max_tokens=settings.summary_output_limit, max_retries=0,
                                  extra_body=SUMMARY_EXTRA)),
        recon_tools=profiles["recon"],
        exploit_tools=profiles["exploit"],
    )


def build_runtime_graph(
    *,
    persistence: NodePersistence,
    entry_node: str,
) -> CompiledStateGraph:
    if entry_node not in _ENTRY_NODES:
        raise ValueError(f"unknown entry node: {entry_node}")
    # Python 语法：函数内导入用于延迟初始化。
    # 只有确定要执行节点时，才加载配置、模型和业务图。
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=DEFAULT_PATHS.find_environment_file())
    from web_agent.context.settings import ContextSettings
    settings = ContextSettings.from_environment()
    rag_settings = RagSettings.from_environment()
    rag_policy = RagPolicy.from_environment()
    # Reject malformed configuration before creating any production clients.
    configured_fact_fields(os.environ.get("WEB_AGENT_FACT_FIELDS"))
    from web_agent.workflow.graph import build_graph

    services = load_services(settings)
    rag_client = RagClient(rag_settings) if rag_settings.enabled else None
    return build_graph(
        persistence=persistence, entry_node=entry_node, settings=settings,
        services=services, rag_settings=rag_settings, rag_policy=rag_policy, rag_client=rag_client,
    )
