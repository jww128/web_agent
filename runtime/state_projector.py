from __future__ import annotations
from collections.abc import Callable,Mapping
from typing import Any,Final,TypeAlias,cast

from web_agent.storage.checkpoint import CHECKPOINT_STATE_FIELDS
from web_agent.domain.state import State,merge_environment,merge_mutable_records,merge_immutable_records

RecordReducer:TypeAlias=Callable[
    [dict | None,dict | None],
    dict,
]

_RECORD_REDUCERS: Final[
    dict[str, RecordReducer]
]={
    "facts":merge_immutable_records,
    "hints":merge_immutable_records,

    "intents":merge_mutable_records,
    "attempts":merge_mutable_records,

    "environment":merge_environment,
}

_PROJECTABLE_FIELDS: Final[frozenset[str]]=(
    frozenset(CHECKPOINT_STATE_FIELDS)
)

class StateProjector:
    """
        根据节点执行前 State 和节点 update，
        计算节点执行后的结构化 State。

        注意：
        这里只计算 Checkpoint 所需字段，
        不负责更新 LangGraph 本身。
    """
    def apply(
            self,
            *,
            state_before: State,
            update:Mapping[str, Any],
    )->State:
        projected:dict[str, Any]={
            field: state_before[field]
            for field in CHECKPOINT_STATE_FIELDS
            if field in state_before
        }

        for field,value in update.items():
            if field=="messages":
                continue

            if field not in _PROJECTABLE_FIELDS:
                raise KeyError(
                    "node updated an unknown "
                    f"checkpoint field: {field}"
                )
            reducer=_RECORD_REDUCERS.get(field)

            if reducer is not None:
                projected[field]=(
                    self._apply_record_reducer(
                        field=field,
                        current=projected.get(field),
                        update=value,
                        reducer=reducer,
                    )
                )
                continue

            if field=="findings":
                projected[field]=(
                    self._append_findings(
                        current=projected.get(field),
                        update=value,
                    )
                )
                continue

            projected[field]=value

        return cast(State,projected)

    @staticmethod
    def _apply_record_reducer(
            *,
            field: str,
            current:Any,
            update:Any,
            reducer:RecordReducer,
    )->dict:
        if current is not None and not isinstance(
            current,
            dict
        ):
            raise TypeError(
                f"state field '{field}' must be a dict"
            )
        if update is not None and not isinstance(
            update,
            dict
        ):
            raise TypeError(
                f"update field '{field}' must be a dict"
            )

        return reducer(current, update)

    @staticmethod
    def _append_findings(
            *,
            current:Any,
            update:Any,
    )->list[dict]:
        if current is None:
            current=[]
        if not isinstance(current, list):
            raise TypeError(
                "state field 'findings' must be a list"
            )
        if not isinstance(update, list):
            raise TypeError(
                "update field 'findings' must be a list"
            )

        return [
            *current,
            *update,
        ]