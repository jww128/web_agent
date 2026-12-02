"""Existing persisted model-call reservation policy."""
from dataclasses import dataclass
from decimal import Decimal
from web_agent.storage.events import EventStore, EventType


class ApiBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class FlashPeakPrices:
    """2026-11-06 官方人民币峰价，单位：元/百万 token。

    https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
    使用峰价得出费用上界，不冒充账户实际账单。
    """
    input_miss: Decimal = Decimal("2")
    input_hit: Decimal = Decimal("0.04")
    output: Decimal = Decimal("8")

    def cost(self, inputs, outputs, hits=0):
        return (Decimal(inputs - hits) * self.input_miss + Decimal(hits) * self.input_hit + Decimal(outputs) * self.output) / Decimal(1000000)


class ApiBudget:
    def __init__(self, events: EventStore, thread_id: str, *, limit_cny="9", max_calls=30,
                 scope=None, scope_limit_cny=None, scope_max_calls=None):
        self.events, self.thread_id = events, thread_id
        self.limit = Decimal(limit_cny)
        if not self.limit.is_finite() or not 0 < self.limit <= 9:
            raise ValueError("验收预算阈值必须在 0 与 9 元之间")
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("max_calls must be positive")
        self.max_calls = max_calls
        self.scope = scope
        self.scope_limit = None
        self.scope_max_calls = scope_max_calls
        if scope is not None:
            if not isinstance(scope, str) or not scope or scope_limit_cny is None:
                raise ValueError("验收子预算需要名称和费用上限")
            self.scope_limit = Decimal(scope_limit_cny)
            if not self.scope_limit.is_finite() or not 0 < self.scope_limit <= self.limit:
                raise ValueError("验收子预算应大于零且不超过总阈值")
            if type(scope_max_calls) is not int or not 0 < scope_max_calls <= max_calls:
                raise ValueError("验收子预算的调用次数上限无效")
        elif scope_limit_cny is not None or scope_max_calls is not None:
            raise ValueError("验收子预算需要名称")
        self.prices = FlashPeakPrices()

    def ledger(self, *, scope=None, reserved_only=False):
        started, finished = {}, {}
        for event in self.events.iter_events(self.thread_id):
            if event.event_type == EventType.MODEL_CALL_STARTED:
                row = self.events.load_content(event)
                reservation = row.get("budget")
                if reservation is not None and (scope is None or reservation.get("scope") == scope):
                    started[row["call_id"]] = Decimal(reservation["reserved_cny"])
            elif event.event_type == EventType.MODEL_CALL_FINISHED and not reserved_only:
                row = self.events.load_content(event)
                if row.get("charged_upper_cny") is not None:
                    finished[row["call_id"]] = Decimal(row["charged_upper_cny"])
        spent = sum((finished.get(key, reserved) for key, reserved in started.items()), Decimal(0))
        return spent, len(started)

    def reserve(self, *, thread_id, model_name, estimated_input, max_output):
        if thread_id != self.thread_id or model_name != "deepseek-flash":
            raise ValueError("验收预算只适用于同一任务的 deepseek-flash 串行调用")
        if type(max_output) is not int or max_output < 1:
            raise ValueError("预算调用必须显式设置输出上限")
        if type(estimated_input) is not int or estimated_input < 0:
            raise ValueError("estimated_input must be non-negative")
        spent, count = self.ledger()
        reserved = self.prices.cost(estimated_input, max_output)
        if count >= self.max_calls or spent + reserved > self.limit:
            raise ApiBudgetExceeded(f"验收预算停止：已占用 {spent} 元，下一请求预留 {reserved} 元，阈值 {self.limit} 元，调用 {count}/{self.max_calls}")
        reservation = {"reserved_cny": str(reserved), "limit_cny": str(self.limit),
                       "pricing": "deepseek-flash-peak-cny-2026-11-06"}
        if self.scope is not None:
            committed, scoped_count = self.ledger(scope=self.scope, reserved_only=True)
            settled, _ = self.ledger(scope=self.scope)
            if scoped_count >= self.scope_max_calls or max(committed, settled) + reserved > self.scope_limit:
                raise ApiBudgetExceeded(f"验收子预算停止：{self.scope} 已预留 {committed} 元，调用 {scoped_count}/{self.scope_max_calls}")
            reservation["scope"] = self.scope
        return reservation

    def check_settled(self):
        if self.ledger()[0] > self.limit or (
            self.scope is not None and self.ledger(scope=self.scope)[0] > self.scope_limit
        ):
            raise ApiBudgetExceeded("接口实际用量超过费用阈值，记录已保存，停止验收")
