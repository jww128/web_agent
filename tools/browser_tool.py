"""
browser 工具：无头浏览器，让 LLM 像人一样浏览/操作网页。

关键设计：所有 playwright 操作固定在【单一后台线程】中执行。
原因：LangGraph 运行时会跨线程调度节点/工具调用，而 playwright 同步对象是线程绑定的，
跨线程使用会报 greenlet.error: cannot switch to a different thread。
用"专属线程 + 请求队列"把浏览器会话锁死在一个线程里，cookie/登录态/当前页面跨调用保留。
"""
import queue
import threading
from typing import Annotated, Optional

from langchain.tools import tool

from web_agent.tools.compress import FLAG_RE, _extract_zones,_cut

TEXT_LIMIT = 1500
HTML_LIMIT = 2000

_req_q: "queue.Queue" = queue.Queue()   # 每项: (应答队列, action, kwargs字典)
_init_error: str | None = None
_worker_started = False
_start_lock = threading.Lock()


def _start_worker() -> None:
    """确保浏览器工作线程已启动（幂等）。"""
    global _worker_started
    with _start_lock:
        if not _worker_started:
            threading.Thread(target=_worker_main, daemon=True,
                             name="browser-worker").start()
            _worker_started = True


def _worker_main():
    """浏览器专属线程：启动 playwright 后循环处理请求，页面永不离开此线程。"""
    global _init_error
    page = None
    try:
        from playwright.sync_api import sync_playwright
        pw = sync_playwright().start()
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
    except Exception as e:
        _init_error = f"[错误] 浏览器初始化失败: {type(e).__name__}: {e}"

    while True:
        resp_q, action, kw = _req_q.get()
        if page is None:                      # 初始化失败：每个请求都回同一个错误
            resp_q.put({
                "ok":False,
                "tool":"browser",
                "data":{
                    "action":action,
                },
                "error":_init_error
            })
            continue
        try:
            result = _handle(page, action, kw)
        except Exception as e:
            result = {
                "ok":False,
                "tool":"browser",
                "data":{
                    "action":action,
                },
                "error":f"执行失败: {type(e).__name__}: {e}"
            }
        resp_q.put(result)


def _settle(page):
    try:
        page.wait_for_load_state("networkidle", timeout=8000)
    except Exception:
        pass


def _visible_text(page) -> dict:
    text = page.inner_text("body")
    flag_hit = FLAG_RE.search(text)
    if len(text) > TEXT_LIMIT:
        text = text[:TEXT_LIMIT] + f"\n...[文本已截断，完整长度 {len(page.inner_text('body'))}]"
    return {
        "url": page.url,
        "title": page.title(),
        "text": text,
        "flag_found":flag_hit.group(0) if flag_hit else None,
    }


def _handle(page, action: str, kw: dict) -> dict:
    a = action.lower()
    if a == "navigate":
        page.goto(kw["url"], timeout=30000, wait_until="load")
        _settle(page)
        v=_visible_text(page)
        return {
            "ok":True,
            "tool":"browser",
            "data":{
                "action":"navigate",
                **v
            },
            "error":""
        }

    elif a == "click":
        if kw["selector"]:
            page.click(kw["selector"], timeout=10000)
        elif kw["text"]:
            page.get_by_text(kw["text"], exact=False).first.click(timeout=10000)
        else:
            return {
                "ok":False,
                "tool":"browser",
                "data":{
                    "action":"click",
                },
                "error":"click 需要 selector 或 text 参数"
            }
        _settle(page)
        v=_visible_text(page)
        return {
            "ok":True,
            "tool":"browser",
            "data":{
                "action":"click",
                "target":kw["target"] or kw["text"],
                **v
            },
            "error":""
        }

    elif a == "type":
        if not kw["selector"]:
            return {
                "ok":False,
                "tool":"browser",
                "data":{
                    "action":"type",
                },
                "error":"type 需要 selector 参数"
            }
        page.fill(kw["selector"], kw["text"] or "")
        return {
            "ok":True,
            "tool":"browser",
            "data":{
                "action":"type",
                "selector":kw["selector"],
                "value":kw["text"],
            },
            "error":""
        }

    elif a == "press":
        page.keyboard.press(kw["text"] or "Enter")
        _settle(page)
        v=_visible_text(page)
        return {
            "ok":True,
            "tool":"browser",
            "data":{
                "action":"press",
                "key":kw["text"] or "Enter",
                **v
            },
            "error":""
        }

    elif a == "read_text":
        v=_visible_text(page)
        return {
            "ok":True,
            "tool":"browser",
            "data":{
                "action":"read_text",
                **v
            },
            "error":""
        }

    elif a == "read_html":
        html = page.content()
        zones=_extract_zones(html)
        flag_hit=FLAG_RE.search(html)
        return {
            "ok":True,
            "tool":"browser",
            "data":{
                "action":"read_html",
                "url":page.url,
                "html_size":len(html),
                "text":_cut(zones["text"],HTML_LIMIT),
                "flag_found":flag_hit.group(0) if flag_hit else None,
                "zones":{
                    k: [i.strip()[:200] for i in v][:10]
                    for k, v in zones.items() if k != "text"
                }
            },
            "error":""
        }

    elif a == "eval":
        if not kw["js"]:
            return {
                "ok":False,
                "tool":"browser",
                "data":{
                    "action":"eval",
                },
                "error":"eval 需要 js 参数"
            }
        result = page.evaluate(kw["js"])
        return {
            "ok":True,
            'tool':'browser',
            "data":{
                "action":"eval",
                "result":str(result)[:500],
            },
            "error":""
        }

    elif a == "wait":
        page.wait_for_timeout(kw["milliseconds"] or 500)
        return {
            "ok":True,
            "tool":"browser",
            "data":{
                "action":"wait",
                "waited_ms":kw["milliseconds"] or 500,
            },
            "error":""
        }

    elif a == "back":
        page.go_back()
        _settle(page)
        v=_visible_text(page)
        return {
            "ok":True,
            "tool":"browser",
            "data":{
                "action":"back",
                **v
            },
            "error":""
        }

    else:
        return {
            "ok":False,
            "tool":"browser",
            "data":{
                "action":action,
            },
            "error":f"未知操作 '{action}'"
        }


@tool
def browser(
    action: Annotated[str, "操作: navigate(跳转) / click(点击) / type(输入) / press(按键) / read_text(读可见文本) / read_html(读HTML) / eval(执行JS) / wait(等待) / back(后退)"],
    url: Annotated[Optional[str], "navigate 时填目标 URL"] = None,
    selector: Annotated[Optional[str], "click/type 用的 CSS 选择器，如 #btn、input[name=user]、button.submit"] = None,
    text: Annotated[Optional[str], "type 时填输入内容；click 时若 selector 为空，则按页面文本匹配元素点击"] = None,
    js: Annotated[Optional[str], "eval 时填要执行的 JavaScript 代码"] = None,
    milliseconds: Annotated[Optional[int], "wait 操作的等待毫秒数"] = 500,
) -> dict:
    """无头浏览器操作：能加载 JS 渲染后的完整页面、点击按钮、填写表单、按键提交、执行页面内 JS。
    会话在 Agent 运行期间持续保留，登录态和当前页面不丢失。"""
    _start_worker()
    resp_q: "queue.Queue" = queue.Queue()
    _req_q.put((resp_q, action, {
        "url": url, "selector": selector, "text": text,
        "js": js, "milliseconds": milliseconds,
    }))
    try:
        return resp_q.get(timeout=90)      # 90 秒上限，防工具永久挂起
    except queue.Empty:
        return {
            "ok":False,
            "tool":"browser",
            "data":{
                "action":action,
            },
            "error":"浏览器操作超时（90 秒），请重试"
        }