"""knowledge_retrieve 工具：Memory 记忆系统——agent 卡住时检索相似攻击经验注入。"""
from typing import Annotated
from langchain.tools import tool
from knowledge.store import KnowledgeStore

_store = KnowledgeStore()

@tool
def knowledge_retrieve(
    query: Annotated[str, "当前遇到的情况描述，如：登录口SQL注入、Flask模板注入、JWT伪造、文件上传"],
    top_k: Annotated[int, "返回条数，默认 3"] = 3,
)->dict:
    """
    从 CTF 攻击知识库检索相似题型的利用方法（指纹特征/利用步骤/关键payload/验证方法）。
    当你对目标漏洞类型不确定、或常规攻击无进展卡住时调用。
    """
    try:
        hits=_store.recall(query, top_k=top_k)
    except Exception as e:
        return {
            "ok": False,
            "tool": "knowledge_retrieve",
            "data":{},
            "error": f"检索失败: {type(e).__name__}: {e}"
        }

    if not hits:
        return {
            "ok": True,
            "tool": "knowledge_retrieve",
            "data":{
                "query": query,
                "hits":[]
            },
            "error":""
        }

    entries=[]
    for e,score in hits:
        entries.append({
            "id": e.id,
            "title": e.title,
            "category": e.category,
            "score": score,
            "fingerprint": e.fingerprint[:10],
            "rendered":e.render()
        })

    return {
        "ok": True,
        "tool": "knowledge_retrieve",
        "data":{
            "query": query,
            "hits":entries
        },
        "error":""
    }