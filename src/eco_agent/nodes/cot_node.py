"""Generate, review and repair grounded semantic answers within a shared budget."""

import time

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from eco_agent.branch_validation import SEMANTIC_REVIEW_RULES, branch_result, parse_verdict
from eco_agent.context import Context
from eco_agent.inference_logging import log_inference, record_inference_event
from eco_agent.numerical_runtime import (
    ACTIVE_BUDGET, BudgetExceeded, InferenceBudget, NumericalRetryPolicy, dumps, invoke_model,
)
from eco_agent.prompts import COT_PROMPT
from eco_agent.state import State
from eco_agent.utils import load_chat_model


@log_inference(terminal=False)
async def cot_node(state: State, runtime: Runtime[Context]):
    policy = NumericalRetryPolicy(**(getattr(runtime.context, "cot_retry_policy", None) or {}))
    budget = InferenceBudget(policy)
    budget.counts.update(state.get("cot_retry_stats") or {})
    budget.started -= state.get("cot_elapsed_seconds", 0)
    token = ACTIVE_BUDGET.set(budget)
    validations = list(state.get("cot_validation") or [])
    messages = []

    def finish(answer, status):
        return {"messages": messages, "reasoning_result": branch_result("cot", status, answer, validations),
                "final_answer": answer, "cot_validation": validations,
                "cot_retry_stats": dict(budget.counts),
                "cot_elapsed_seconds": time.monotonic() - budget.started}

    try:
        model = load_chat_model(runtime.context.model, max_retries=0)
        payload = {"question": state["question"], "retrieved_docs": state.get("retrieved_docs", ""),
                   "retrieved_tables": state.get("retrieved_tables", "")}
        messages = [HumanMessage(content=COT_PROMPT.format(
            question=payload["question"], document=payload["retrieved_docs"], table=payload["retrieved_tables"]))]
        if validations:
            messages.append(HumanMessage(content="补充检索后请重新回答，注意此前问题：" + dumps(validations[-1])))
        while True:
            response = await invoke_model(model, messages, purpose="semantic_reasoning")
            messages.append(response)
            if not isinstance(response.content, str) or not response.content.strip() or getattr(response, "tool_calls", None):
                verdict = parse_verdict("")
            else:
                review = await invoke_model(model, [SystemMessage(content=SEMANTIC_REVIEW_RULES),
                    HumanMessage(content=dumps({**payload, "candidate_answer": response.content}))],
                    purpose="semantic_validation")
                verdict = parse_verdict(review.content) if not getattr(review, "tool_calls", None) else parse_verdict("")
            validations.append(verdict)
            record_inference_event("cot_validation", **verdict)
            if verdict["passed"]:
                return finish(response.content, "validated")
            if verdict["decision"] == "needs_retrieval":
                return finish("现有材料不足以完整回答该问题。", "needs_retrieval")
            if budget.counts["validation_repairs"] >= policy.max_validation_repairs:
                return finish("目前还无法根据现有材料确认可靠的回答。", "partial")
            budget.counts["validation_repairs"] += 1
            messages.append(HumanMessage(content="请依据原始问题和材料修复：" + dumps(verdict["issues"])))
    except Exception as error:
        record_inference_event("cot_stopped", error_type=type(error).__name__, error=str(error))
        return finish("这次分析暂时未能完成，目前还无法确认答案。",
                      "budget_exhausted" if isinstance(error, BudgetExceeded) else "error")
    finally:
        ACTIVE_BUDGET.reset(token)
