"""Context runtime error categories shared with recovery callers."""
class ContextBudgetExceeded(RuntimeError):
    """快照已经保存；停止调用模型，由终端报告原因。"""
