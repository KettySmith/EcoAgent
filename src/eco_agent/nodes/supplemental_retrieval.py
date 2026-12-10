"""Retrieve concrete evidence gaps and return to the requesting branch."""

import asyncio
import hashlib
import json
import math
from typing import List, Dict

from eco_agent.inference_logging import log_inference, record_inference_event


def _format_table_docs(tables: List[Dict]) -> str:
    """将 Meilisearch 表格检索结果中的 data 转为 Markdown 表格"""
    if not tables:
        return ""

    parts: list[str] = []
    for t in tables:
        data = t.get("data", {})
        if not data:
            continue

        # 标题行: 表名 + 地点/时间
        meta = t.get("meta", {})
        index = t.get("index", {})
        title = meta.get("table_name", "")
        location = index.get("location", "")
        time = index.get("time", "")
        info = " | ".join(
            x for x in [f"地点: {location}", f"时间: {time}"] if x.split(": ")[1]
        )

        lines: list[str] = []
        lines.append(f"【{title}】{info}")

        # data dict → Markdown 表格（参考 table_to_markdown）
        lines.append("| 指标 | 值 |")
        lines.append("| --- | --- |")
        for attr, val in data.items():
            lines.append(f"| {attr} | {val} |")

        parts.append("\n".join(lines))

    return "\n\n".join(parts)



def evidence_items(results):
    """Keep separate evidence units so repeated results do not grow the context."""
    items = []
    for doc in results.get("docs", []):
        if doc.page_content.strip():
            items.append({"kind": "document", "text": doc.page_content,
                          "metadata": dict(doc.metadata)})
    for doc in results.get("tavily_docs", []):
        if doc.get("content", "").strip():
            items.append({"kind": "document", "text": doc["content"],
                          "metadata": {"title": doc.get("title"), "source": doc.get("source") or doc.get("url")}})
    for table in results.get("tables", []):
        text = _format_table_docs([table])
        if text.strip():
            items.append({"kind": "table", "text": text, "metadata": table.get("meta", {}),
                          "table_source": results.get("table_source", "")})
    return unique_items(items)


def unique_items(items):
    unique = {}
    for item in items:
        # Ignore retrieval scores/IDs: identical content is not new evidence.
        key = hashlib.sha256((item["kind"] + "\n" + item["text"].strip()).encode()).hexdigest()
        unique.setdefault(key, {**item, "id": key})
    return list(unique.values())


def evidence_state(items):
    def render(kind):
        return "\n\n".join(
            "【证据 " + item["id"][:12] + "】" +
            (json.dumps(item.get("metadata", {}), ensure_ascii=False, default=str) + "\n") + item["text"]
            for item in items if item["kind"] == kind)
    sources = {i.get("table_source", "") for i in items if i["kind"] == "table"}
    return {"retrieval_items": items, "retrieved_docs": render("document"),
            "retrieved_tables": render("table"),
            "table_source": next(iter(sources)) if len(sources) == 1 else ""}


def branch_next(state):
    return "supplemental_retrieval" if (state.get("reasoning_result") or {}).get("decision") == "needs_retrieval" else "answer_node"


def retrieval_next(state):
    if state.get("retrieval_stop_reason"):
        return "answer_node"
    return "cot_node" if state["reasoning_result"]["source"] == "cot" else "numerical_node"


@log_inference(terminal=False)
async def supplemental_retrieval(state, runtime):
    result = state["reasoning_result"]
    request = result.get("retrieval_request") or {}
    rounds = state.get("retrieval_rounds", 0)
    history = list(state.get("retrieval_history") or [])

    def stop(reason, **details):
        record_inference_event("retrieval_stopped", reason=reason, **details)
        return {"retrieval_rounds": rounds, "retrieval_history": history,
                "retrieval_stop_reason": reason,
                "reasoning_result": {**result, "decision": "incomplete", "status": "partial"}}

    try:
        limit = int(getattr(runtime.context, "max_supplemental_retrievals", 2))
        timeout = float(getattr(runtime.context, "retrieval_timeout_seconds", 45))
        if limit < 0 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("补充检索配置无效")
        if rounds >= limit:
            return stop("retrieval_limit")
        if any(not isinstance(request.get(k), str) or not request[k].strip()
               for k in ("missing_information", "reason", "query")):
            return stop("invalid_retrieval_request")
        from eco_agent.rag.pipeline import AdvancedRAGPipeline
        # Preserve the original task and its document/source restrictions.
        query = (f"原始任务（必须遵守其中的文档、来源、时间与对象限制）：{state['question']}\n"
                 f"本轮仅补充：{request['query']}\n缺少信息：{request['missing_information']}")
        rounds += 1
        async with asyncio.timeout(timeout):
            pipeline = await asyncio.to_thread(AdvancedRAGPipeline, model_name=runtime.context.model, top_k=3)
            results = await pipeline.retrieve(query)
        old = list(state.get("retrieval_items") or [])
        if not old:
            # Compatibility with callers that provide formatted RAG fields directly.
            for kind, field in (("document", "retrieved_docs"), ("table", "retrieved_tables")):
                if state.get(field, "").strip():
                    old.append({"kind": kind, "text": state[field], "metadata": {},
                                "table_source": state.get("table_source", "")})
        old = unique_items(old)
        merged = unique_items(old + evidence_items(results))
        added = len(merged) - len(old)
        history.append({"round": rounds, "source": result["source"], "request": request,
                        "added_evidence": added})
        record_inference_event("supplemental_retrieval", **history[-1])
        if added == 0:
            return stop("no_new_evidence")
        return {**evidence_state(merged), "retrieval_rounds": rounds, "retrieval_history": history,
                "retrieval_stop_reason": ""}
    except Exception as error:
        history.append({"round": rounds, "error_type": type(error).__name__, "error": str(error)})
        return stop("retrieval_failed", error_type=type(error).__name__, error=str(error))
