"""运行时观测工具：token 累计统计 + 模型/工具调用日志。个人调试用。"""
# 单次进程运行的累计器（跨节点共享）
TOTALS={"calls":0,"input":0,"output":0,"reasoning":0}

def _meta(result)->dict:
    """安全取 usage_metadata，避免拿到 None 时报错。"""
    return getattr(result,"usage_metadata",None) or {}

def log_model_call(tag:str,result)->int:
    """每次模型调用后调用：打印本次 + 累计 token（含推理 token）。"""
    m=_meta(result)
    inp=m.get("input_tokens",0)
    out=m.get("output_tokens",0)
    det = m.get("input_token_details") or {}
    cache_read = det.get("cache_read", 0)
    cache_cre = det.get("cache_creation", 0)
    miss = max(0, inp - cache_read - cache_cre)
    hit_rate = (cache_read + cache_cre) / inp if inp else 0
    reason=(m.get("output_token_details") or {}).get("reasoning",0)
    TOTALS["calls"]+=1
    TOTALS["input"]+=inp
    TOTALS["output"]+=out
    TOTALS["reasoning"]+=reason
    print(f"[{tag}] in={inp} out={out} (推理{reason}) | "
          f"累计 {TOTALS['calls']}次 in={TOTALS['input']:,} out={TOTALS['output']:,} "
          f"合计={TOTALS['input'] + TOTALS['output']:,}")
    print(f"[{tag}] in={inp} (read={cache_read} cre={cache_cre} miss={miss} 缓存相关={hit_rate:.0%})")
    cost = cache_read * 1 + cache_cre * 5 + miss * 30 + out * 30
    print(f"          相对成本≈{cost:,}")
    return inp

def log_tool_call(result)->None:
    """打印模型请求参数的工具"""
    for tc in (result.tool_calls or []):
        print(f"  [工具请求] {tc['name']} args={str(tc['args'])[:300]}")

def log_tool_results(messages,n:int=3)->None:
    """打印最近 n 条工具结果（模型当前能看到的历史）。"""
    for m in messages[-n:]:
        if m.type=="tool":
            print(f"[工具结果]{str(m.content)[:200]}")

def report()->None:
    """运行结束调用：总统计"""
    t=TOTALS
    print("="*56)
    print(f"[总统计] 模型调用 {t['calls']} 次")
    print(f"  input  : {t['input']:,}")
    print(f"  output : {t['output']:,} (其中推理 {t['reasoning']:,})")
    print(f"  合计   : {t['input'] + t['output']:,}")
    print("=" * 56)