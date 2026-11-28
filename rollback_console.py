"""Compact console output for snapshot and rollback lifecycle events."""


_REASONS = {
    "summary_timeout": "摘要超时", "summary_truncated": "摘要截断", "invalid_summary": "摘要格式无效",
    "invalid_reference": "证据引用无效", "unreadable_reference": "证据不可读",
    "invalid_environment_summary": "环境记录无效", "invalid_environment_order": "环境事件顺序无效",
    "model_failed": "模型调用失败", "interrupted_attempt": "上次调用已中断，结果未知",
    "summary_input_too_large": "分支总结单批输入预算不足",
    "summary_history_lost": "累计总结丢失已有引用或环境变化",
    "input_budget_exceeded": "输入超出预算", "candidate_source_invalid": "候选来源无效",
    "handoff_compression_failed": "交接压缩失败", "invalid_compressed_handoff": "压缩结果校验失败",
    "request_builder_failed": "请求组装失败", "no_usable_snapshot": "暂无可用快照",
    "incomplete_tool_pairs": "调用与结果未配对", "reference_outside_checkpoint": "引用超出提交范围",
    "invalid_checkpoint": "来源 Checkpoint 无效", "invalid_request": "请求格式无效",
}


def _text(value):
    return " ".join("".join(char if char.isprintable() else " " for char in str(value)).split())


def reason_label(reason):
    return f"{_REASONS.get(reason, '处理失败')}（{_text(reason)}）"


def emit_progress(callback, event, **details):
    if callback is not None:
        callback(event, details)


def show_rollback_progress(event, details):
    mode = "紧急" if details.get("mode") == "emergency" else "普通"
    match event:
        case "fact_registry":
            source = {"default": "内置默认", "configured": "环境配置", "injected": "显式注入"}[details["source"]]
            status = "已启用" if details["tools"] else "未启用"
            line = f"事实采集 · {status} · {source} · 登记 {details['tools']} 个工具 / {details['fields']} 个字段"
        case "fact_scan":
            if details["status"] != "scanned":
                label = "未启用" if details["status"] == "disabled" else "来源提交不可用"
                line = f"  事实采集 · {label}"
            else:
                line = f"  事实采集 · 扫描结果 {details['scanned']} 个 · 入账 {details['admitted']} 条 · 重复观察 {details['duplicate']} 条"
                labels = {"unregistered": "未登记结果", "failed": "失败结果", "invalid_result": "格式不符",
                          "missing_scope": "对象依据不足", "missing_fields": "字段缺失", "invalid_fields": "字段值无效"}
                skipped = [f"{label} {details[key]}" for key, label in labels.items() if details[key]]
                if skipped:
                    line += "\n  采集跳过 · " + " · ".join(skipped)
        case "snapshot_saved":
            line = f"\n快照 · 第 {details['round']} 大轮 · 已保存 {details['snapshot_id']} · 有效事实 {details['facts']} 条"
        case "snapshot_review_started":
            line = "  进展评估 · 开始"
        case "snapshot_review":
            record = details["record"]
            if record["status"] == "reviewed":
                level = "有阶段性进展" if record["progress"] else "维持普通快照"
                qualification = "可回退" if record.get("eligible") else "未取得回退资格"
                line = f"  进展评估 · {level} · {qualification}\n  理由 · {_text(record['reason'])}"
            else:
                category = record.get("diagnostic") or record.get("error_type") or record["status"]
                line = f"  进展评估 · 失败 · {_text(category)}"
        case "snapshot_review_skipped":
            line = "  进展评估 · 跳过 · " + details["reason"]
        case "stall":
            status = details["status"]
            if status == "scanned":
                line = f"  停滞结算 · 新增 {details['added']} 条 · 连续 {details['count']}/3 大轮无新增"
                if details["baseline"]:
                    line += " · 建立比较基线"
            else:
                label = "采集未启用" if status == "disabled" else "采集状态未知"
                line = f"  停滞结算 · {label} · 等待已扫描轮建立基线"
        case "trigger":
            line = f"  回退触发 · 分支 {details['branch_id']} · 连续 {details['count']} 大轮无新增"
        case "anchor":
            line = f"  快照选择 · 第 {details['round']} 大轮 · {details['snapshot_id']}"
        case "no_anchor":
            line = "回退准备 · 暂无可用快照，继续当前分支。"
        case "limit":
            line = f"  回退跳过 · 已用额度 {details['count']}/{details['limit']}"
        case "prepare_started":
            line = f"\n回退准备 · 分支 {details['branch_id']} · 来源 {details['checkpoint_id']}"
        case "summary_started":
            line = f"  分支总结 · 第 {details['attempt']}/2 次 · 开始"
        case "summary_batch_started":
            line = f"  分支总结 · 批次 {details['batch']} · 第 {details['attempt']}/2 次 · 开始"
        case "summary_batch_finished":
            line = f"  分支总结 · 批次 {details['batch']} · 已保存"
        case "summary_batch_reused":
            line = f"  分支总结 · 复用已保存批次 {details['batch']}"
        case "summary_batch_failed":
            retry = " · 将重试该批次" if details['attempt'] == 1 and details['reason'] not in ("summary_input_too_large", "interrupted_attempt") else ""
            line = f"  分支总结 · 批次 {details['batch']} · {reason_label(details['reason'])}{retry}"
        case "summary_batches_reused":
            line = "  分支总结 · 复用已保存的分批总结"
        case "summary_batches_finished":
            outcome = "全部已保存" if details['status'] == "ready" else reason_label(details['reason'])
            line = f"  分支总结 · 完成 {details['batches']} 批 · {outcome} · 单批上限 {details['input_limit']}"
        case "summary_finished":
            line = f"  分支总结 · 第 {details['attempt']}/2 次 · 已保存 · 环境记录 {details['environment_count']} 条"
        case "summary_reused":
            line = f"  分支总结 · 复用第 {details['attempt']}/2 次的已保存结果"
        case "summary_failed":
            retry = " · 将进行第 2 次尝试" if details["attempt"] == 1 else " · 尝试已用尽"
            reused = " · 已记录" if details.get("reused") else ""
            line = f"  分支总结 · 第 {details['attempt']}/2 次 · {reason_label(details['reason'])}{reused}{retry}"
        case "candidate_started":
            line = "  候选窗口 · 开始组装与检查"
        case "preflight":
            check = details["check"]
            count = f"{check.estimated_input:,}" if check.estimated_input is not None else "未知"
            result = "通过" if check.ok else reason_label(check.reason)
            line = f"  候选预检 · 输入估算 {count}/{details['budget']:,} token · {result}"
        case "compression_started":
            line = f"  交接压缩 · {mode} · 处理中"
        case "compression_finished":
            line = f"  交接压缩 · {mode} · 结构和引用校验通过"
        case "compression_reused":
            line = f"  交接压缩 · {mode} · 复用已保存结果"
        case "compression_unknown":
            line = f"  交接压缩 · {mode} · 上次调用结果未知"
        case "candidate_ready":
            line = "  候选窗口 · 准备完成 · 等待切换提交"
        case "candidate_reused":
            line = "  回退恢复 · 复用已保存候选窗口 · 重新检查来源和预算"
        case "candidate_failed":
            line = f"  候选准备 · {reason_label(details['reason'])}"
        case "commit_started":
            line = "  回退提交 · 开始保存窗口、分支和次数"
        case "commit_failed":
            line = f"回退提交 · 异常 · {_text(details['error_type'])} · 恢复时以最后已提交 Checkpoint 为准"
        case "committed":
            line = (f"回退完成 · {details['old_branch']} → {details['new_branch']}"
                    f" · 累计 {details['count']} 次\n  下一节点 · 分析")
        case "cancelled":
            line = f"回退取消 · {reason_label(details['reason'])} · 继续当前分支"
        case _:
            return
    print(line, flush=True)
