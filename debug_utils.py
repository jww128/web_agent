"""运行时观测工具：token 累计统计 + 模型/工具调用日志。个人调试用。"""
from web_agent.model_calls import normalize_usage
from web_agent.tools.result import tool_failure_kind

# 仅用于控制台展示的进程累计；任务级持久化以 ModelCallRecorder 为准。
TOTALS={"calls":0,"input":0,"output":0,"reasoning":0,"unknown_input":0,"unknown_output":0}

def _meta(result)->dict:
    """安全取 usage_metadata，避免拿到 None 时报错。"""
    return getattr(result,"usage_metadata",None) or {}

def log_model_call(tag:str,result)->int | None:
    """每次模型调用后调用：打印本次 + 累计 token（含推理 token）。"""
    m=normalize_usage(result)
    inp, out, reason = m["input_tokens"], m["output_tokens"], m["reasoning_tokens"]
    TOTALS["calls"]+=1
    TOTALS["input"]+=inp if inp is not None else 0
    TOTALS["output"]+=out if out is not None else 0
    TOTALS["reasoning"]+=reason if reason is not None else 0
    TOTALS["unknown_input"]+=int(inp is None)
    TOTALS["unknown_output"]+=int(out is None)
    show=lambda value: "未知" if value is None else str(value)
    rate="未知" if m["cache_hit_rate"] is None else f"{m['cache_hit_rate']:.1%}"
    print(f"[{tag}] in={show(inp)} out={show(out)} 推理={show(reason)} "
          f"cache_read={show(m['cache_read'])} cache_creation={show(m['cache_creation'])} 读取命中率={rate}")
    return inp

def log_tool_call(result)->None:
    """打印模型请求参数的工具"""
    for tc in (result.tool_calls or []):
        print(f"  [工具请求] {tc['name']} args={str(tc['args'])[:300]}")

def log_tool_results(messages,n:int=3)->None:
    """打印最近 n 条工具结果（模型当前能看到的历史）。"""
    for m in messages[-n:]:
        if m.type=="tool":
            kind = tool_failure_kind(m)
            label = f"工具失败/{kind}" if kind else "工具结果"
            print(f"[{label}]{str(m.content)[:200]}")

def report()->None:
    """运行结束调用：总统计"""
    t=TOTALS
    print("="*56)
    print(f"[总统计] 模型调用 {t['calls']} 次")
    print(f"  input  : {t['input']:,}")
    print(f"  output : {t['output']:,} (其中推理 {t['reasoning']:,})")
    print(f"  合计   : {t['input'] + t['output']:,}")
    print(f"  未知用量调用: input={t['unknown_input']} output={t['unknown_output']}")
    print("=" * 56)
