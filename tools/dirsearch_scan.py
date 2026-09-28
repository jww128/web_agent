import time
import requests
from typing import Annotated
import dirsearch
from langchain.tools import tool

# CTF 高频探测词表（显式全路径，不靠扩展名展开，控制请求量）
CTF_WORDLIST = [
    # 信息泄露类
    "robots.txt", "sitemap.xml", ".env", ".git/", ".svn/", ".htaccess",
    ".DS_Store", ".gitignore", "www.zip", "web.zip", "backup.zip",
    "source.zip", "site.zip", "index.php.bak", "index.php~",
    "index.php.swp", "index.php.old", "config.php.bak", "db.sql",
    "database.sql", "dump.sql", "data.sql", "flag.php", "flag.txt",
    "flag", "flag1.php", "flag2.php", "h1dd3n.txt", "secret",
    "secret.txt", "hidden",
    # 常见入口类
    "admin", "admin/", "admin.php", "admin.html", "login", "login.php",
    "login.html", "register.php", "api", "api.php", "api/", "upload",
    "upload.php", "uploads/", "file.php", "read.php", "view.php",
    "download.php", "include.php", "test.php", "info.php", "phpinfo.php",
    "console", "debug", "editor", "swagger", "graphql", "backup",
    "backups", "source", "src", "config.php", "config", "shell.php",
    "cmd.php", "eval.php", "webshell.php",
]

#类的继承，session即为保存会话的http请求
class _SlowSession(requests.Session):
    #子类的初始化
    def __init__(self, delay: float):
        #父类的初始化
        super().__init__()
        self.delay = delay

    #子类重写父类的request方法
    """
    *args接收任意数量的位置参数
    **kwargs接收任意数量的关键字参数
    不管给 request() 传什么参数，先全部接住
    """
    def request(self, *args, **kwargs):
        #先进行暂停sleep
        time.sleep(self.delay)
        #直接返回父类request的全部调用，子类只是为了实现暂停，不涉及父类核心代码的改动
        return super().request(*args, **kwargs)

@tool
def dirsearch_scan(
    url: Annotated[str, "要扫描的授权 Web 目标根 URL，如 http://xxx.challenge.ctf.show/"],
    delay: Annotated[float, "每个请求之间的间隔秒数（限速），默认 0.05"] = 0.05,
)->dict:
    """
    使用 dirsearch 对授权 Web 目标做目录/文件发现（内置 CTF 高频词表约 65 条），
    返回发现的路径、状态码、响应大小和 Content-Type（404 已过滤）。
    """

    results:list=[]
    errors:list=[]

    def handle_result(result: dirsearch.FuzzerResult)->None:
        results.append(result)

    def handle_error(error: Exception) -> None:
        errors.append(f"{type(error).__name__}: {error}")

    config=dirsearch.FuzzerConfig(
        url=url,
        wordlist=CTF_WORDLIST,
        extensions=(),
        timeout=10.0,
        exclude_status_codes=frozenset({404}),
        session_factory=lambda: _SlowSession(delay),
    )

    try:
        fuzzer=dirsearch.DirsearchFuzzer(
            config=config,
            on_result=handle_result,
            on_error=handle_error,
        )
        fuzzer.run()
    except Exception as e:
        return {
            "ok": False,
            "tool":"dirsearch_scan",
            "data":{
                "url":url,
            },
            "error":f"扫描失败: {type(e).__name__}: {e}"
        }

    paths=[
        {
            "path":r.path,"status": r.status,"length":r.length,
            "content_type":r.content_type,"redirect":r.redirect,
        }
        for r in results
    ][:30]

    return {
        "ok": True,
        "tool":"dirsearch_scan",
        "data":{
            "url":url,
            "wordlist_size":len(CTF_WORDLIST),
            "paths_found":len(results),
            "paths":paths,
            "truncated":len(results)>30,
            "errors":errors[:3],
        },
        "error":" "
    }