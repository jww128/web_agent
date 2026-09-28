import re#正则表达式
import html as html_mod

KEEP_HEADERS={
    "content-type","content-length","location","set-cookie",
    "server","x-powered-by","www-authenticate","refresh",
    "x-frame-options","content-security-policy","x-requested-with",
}#集合白名单，可用于判断是否在白名单内
BODY_LIMIT=1000
DEFAULT_BODY_LIMIT=1000
#编译正则表达式，方便后续直接使用
FLAG_RE=re.compile(r"(?<![\w.\-#])(?:flag|ctfshow)\{[^\s;:,}]{4,80}\}",re.I)
#r表示原始字符串，将引号内所有字符看为独立单独的字符，忽视转义
#|代表或，\在正则中代表匹配，[]代表除了，^代表任意，+代表前面的式子出现一次或多次，re.I代表忽略大小写
def _compress_headers(headers:dict)->list[str]:
    """只保留白名单响应头(含所有X-自定义头)"""
    out=[]
    #k,v序列解包，k为header字段，v为字段值
    for k,v in headers.items():
        #lower为转小写，startswith为以什么开头
        if k.lower() in KEEP_HEADERS or k.lower().startswith("x-"):
            #out字典中追加格式化后的k，v值
            out.append(f"{k}:{v}")
    return out

def _extract_zones(body:str)->dict:
    """从HTML中抽取CTF关键区域(注释/脚本/表单/链接)+压缩后的纯文本"""
    zones={
        #.任意字符，*0个或多个，?非贪婪匹配，S表示可以匹配到换行符
        "comments":re.findall(r"<!--(.*?)-->",body,re.S),
        "scripts":re.findall(r"<script[^>]*>(.*?)</script>",body,re.S),
        "forms":re.findall(r"<form[^>]*>.*?</form>",body,re.S),
        "links":re.findall(r'<a[^>]+href=["\']([^"\']+)["\']',body,re.I),
    }
    text=re.sub(r"<style.*?</style>"," ",body,flags=re.S)
    text=re.sub(r"<[^>]+>"," ",text)
    text=html_mod.unescape(text)
    text=re.sub(r"\s+"," ",text).strip()
    zones["text"]=text
    return zones

def _cut(s:str,limit:int)->str:
    #:表示索引到目标值，往后进行截断
    return s if len(s) <= limit else s[:limit] + f"...[截断 {len(s)}→{limit}]"

def _clean_source(txt:str)->str:
    """源码清洗：去行尾空白、折叠连续空行。注释保留（CTF 的 flag/hint 常在注释里）。"""
    out,blank=[],0
    for line in txt.splitlines():
        line=line.rstrip()
        if not line.strip():
            blank+=1
            if blank>1:
                continue
        else:
            blank=0
        out.append(line)
    return "\n".join(out)

def _parse_response(resp,body_limit:int=BODY_LIMIT)->dict:
    """把 requests 响应解析成结构化 dict（程序可读，所有字段有界）。"""
    if not resp.encoding or resp.encoding.lower() in ("iso-8859-1","ascii"):
        resp.encoding = resp.apparent_encoding or "utf-8"
    zones = _extract_zones(resp.text)
    flag_hit = FLAG_RE.search(resp.text)
    return {
        "status": resp.status_code,
        "url": resp.url,
        "headers":dict((k, v) for k, v in resp.headers.items()
                       if k.lower() in KEEP_HEADERS or k.lower().startswith("x-")),
        "text":_cut(zones["text"],body_limit),
        "flag_found":flag_hit.group(0) if flag_hit else None,
        "zones":{
            k:[i.strip()[:200] for i in v][:10]
            for k, v in zones.items() if k!="text"
        }
    }