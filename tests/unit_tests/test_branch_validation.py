"""Exercise branch repairs, retrieval return routes and terminal fallbacks offline."""

import asyncio
import importlib
import json
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
# Import NumPy before patch.dict snapshots sys.modules; its C extensions cannot be reloaded.
import numpy as np

from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END

_package = types.ModuleType("eco_agent")
_package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/eco_agent")]
with patch.dict(sys.modules, {"eco_agent": _package}):
    review = importlib.import_module("eco_agent.branch_validation")
    cot = importlib.import_module("eco_agent.nodes.cot_node")
    numerical = importlib.import_module("eco_agent.nodes.numerical_node")
    retrieval = importlib.import_module("eco_agent.nodes.supplemental_retrieval")
    answer = importlib.import_module("eco_agent.nodes.answer_node")
    state_module = importlib.import_module("eco_agent.state")
    _modules = {k: v for k, v in sys.modules.items() if k == "eco_agent" or k.startswith("eco_agent.")}


class Model:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return AIMessage(content=response)


def verdict(decision="passed"):
    return json.dumps({"passed": decision == "passed", "decision": decision,
        "issues": [] if decision == "passed" else [{"code": "MISSING_SECTION", "message": "缺少第三项政策",
        "repair_action": "补充第三项政策的原文"}], "retrieval_request": {
        "missing_information": "第三项政策的原文", "reason": "用户要求总结三项政策",
        "query": "指定报告第三项政策"} if decision == "needs_retrieval" else None})


def results(text):
    return {"docs": [Document(page_content=text)], "tables": [], "tavily_docs": [], "table_source": "meilisearch"}


class BranchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.patch = patch.dict(sys.modules, _modules)
        self.patch.start()
        self.env = patch.dict(os.environ, {"ECO_AGENT_LOG_ENABLED": "false"})
        self.env.start()
        self.runtime = SimpleNamespace(context=SimpleNamespace(model="test/model",
            cot_retry_policy={"base_delay_seconds": 0, "max_validation_repairs": 1},
            numerical_retry_policy={"base_delay_seconds": 0},
            max_supplemental_retrievals=2, retrieval_timeout_seconds=1, answer_polish_enabled=False))
        self.state = {"question": "总结指定报告三项政策", "retrieved_docs": "第一项政策", "messages": []}

    def tearDown(self):
        self.env.stop()
        self.patch.stop()

    def test_strict_contract_rejects_missing_gap_and_inconsistent_pass(self):
        value = json.loads(verdict("needs_retrieval"))
        value["retrieval_request"] = None
        self.assertEqual(review.parse_verdict(json.dumps(value))["decision"], "repair")
        value = json.loads(verdict())
        value["decision"] = "needs_retrieval"
        self.assertFalse(review.parse_verdict(json.dumps(value))["passed"])
        self.assertFalse(review.parse_verdict('not JSON')["passed"])

    async def test_cot_local_repair_then_pass(self):
        model = Model("偏题草稿", verdict("repair"), "完整回答", verdict())
        with patch.object(cot, "load_chat_model", return_value=model):
            result = await cot.cot_node(self.state, self.runtime)
        self.assertEqual(result["reasoning_result"]["decision"], "passed")
        self.assertEqual(result["cot_retry_stats"]["validation_repairs"], 1)
        self.assertEqual(model.calls, 4)
        final = await answer.answer_node({**self.state, **result}, self.runtime)
        self.assertEqual(final["final_answer"], "完整回答")
        self.assertEqual(final["answer_status"], "validated")

    async def test_cot_repair_limit_does_not_publish_bad_draft(self):
        model = Model("胡编草稿", verdict("repair"), "胡编草稿2", verdict("repair"))
        with patch.object(cot, "load_chat_model", return_value=model):
            result = await cot.cot_node(self.state, self.runtime)
        self.assertEqual(result["reasoning_result"]["decision"], "incomplete")
        final = await answer.answer_node({**self.state, **result}, self.runtime)
        self.assertNotIn("胡编", final["final_answer"])

    async def test_cot_exception_is_terminal_failed(self):
        with patch.object(cot, "load_chat_model", return_value=Model(ValueError("bad key"))):
            result = await cot.cot_node(self.state, self.runtime)
        self.assertEqual(result["reasoning_result"]["decision"], "failed")

    async def test_numerical_evidence_gap_requests_retrieval_without_local_repair(self):
        with patch.object(numerical, "load_chat_model", return_value=Model("材料不足", verdict("needs_retrieval"))):
            result = await numerical.numerical_node(self.state, self.runtime)
        self.assertEqual(result["reasoning_result"]["decision"], "needs_retrieval")
        self.assertEqual(result["numerical_retry_stats"]["validation_repairs"], 0)

    async def test_budget_is_not_reset_after_retrieval(self):
        model = Model("材料不足", verdict("needs_retrieval"))
        self.runtime.context.cot_retry_policy["max_model_executions"] = 2
        with patch.object(cot, "load_chat_model", return_value=model):
            first = await cot.cot_node(self.state, self.runtime)
            second = await cot.cot_node({**self.state, **first, "retrieved_docs": "新增材料"}, self.runtime)
        self.assertEqual(second["reasoning_result"]["status"], "budget_exhausted")
        self.assertEqual(model.calls, 2)

    def pipeline(self, response=None, error=None):
        module = types.ModuleType("eco_agent.rag.pipeline")
        class Pipeline:
            def __init__(self, **kwargs):
                pass
            async def retrieve(self, query):
                if error:
                    raise error
                return response
        module.AdvancedRAGPipeline = Pipeline
        return patch.dict(sys.modules, {"eco_agent.rag.pipeline": module})

    def gap_state(self, source="cot"):
        return {**self.state, **retrieval.evidence_state(retrieval.evidence_items(results("第一项政策"))),
                "reasoning_result": review.branch_result(source, "needs_retrieval", "材料不足",
                    [review.parse_verdict(verdict("needs_retrieval"))])}

    async def test_retrieval_merge_dedup_and_return_to_requester(self):
        for source, target in (("cot", "cot_node"), ("numerical", "numerical_node")):
            state = self.gap_state(source)
            with self.pipeline(results("第三项政策")):
                update = await retrieval.supplemental_retrieval(state, self.runtime)
            self.assertEqual(update["retrieval_rounds"], 1)
            self.assertEqual(len(update["retrieval_items"]), 2)
            self.assertEqual(retrieval.retrieval_next({**state, **update}), target)

    async def test_no_new_evidence_and_round_limit_stop(self):
        state = self.gap_state()
        with self.pipeline(results("第一项政策")):
            update = await retrieval.supplemental_retrieval(state, self.runtime)
        self.assertEqual(update["retrieval_stop_reason"], "no_new_evidence")
        self.assertEqual(retrieval.retrieval_next({**state, **update}), "answer_node")
        final = await answer.answer_node({**state, **update}, self.runtime)
        self.assertIn("第三项政策", final["final_answer"])
        update = await retrieval.supplemental_retrieval({**state, "retrieval_rounds": 2}, self.runtime)
        self.assertEqual(update["retrieval_stop_reason"], "retrieval_limit")

    async def test_retrieval_error_is_not_reported_as_missing_source_material(self):
        state = self.gap_state()
        with self.pipeline(error=ConnectionError("offline")):
            update = await retrieval.supplemental_retrieval(state, self.runtime)
        final = await answer.answer_node({**state, **update}, self.runtime)
        self.assertEqual(update["retrieval_stop_reason"], "retrieval_failed")
        self.assertIn("查询暂时未能完成", final["final_answer"])

    async def test_retrieval_timeout_is_bounded(self):
        state = self.gap_state()
        module = types.ModuleType("eco_agent.rag.pipeline")
        class Pipeline:
            def __init__(self, **kwargs):
                pass
            async def retrieve(self, query):
                await asyncio.sleep(10)
        module.AdvancedRAGPipeline = Pipeline
        self.runtime.context.retrieval_timeout_seconds = 0.01
        with patch.dict(sys.modules, {"eco_agent.rag.pipeline": module}):
            result = await retrieval.supplemental_retrieval(state, self.runtime)
        self.assertEqual(result["retrieval_stop_reason"], "retrieval_failed")
        self.assertEqual(result["retrieval_history"][-1]["error_type"], "TimeoutError")

    async def test_numerical_round_budget_survives_retrieval(self):
        model = Model("材料不足", verdict("needs_retrieval"))
        self.runtime.context.numerical_retry_policy["max_react_rounds"] = 1
        with patch.object(numerical, "load_chat_model", return_value=model):
            first = await numerical.numerical_node(self.state, self.runtime)
            second = await numerical.numerical_node({**self.state, **first}, self.runtime)
        self.assertEqual(second["reasoning_result"]["decision"], "incomplete")
        self.assertEqual(second["numerical_retry_stats"]["react_rounds"], 1)
        self.assertEqual(model.calls, 2)

    async def test_invalid_request_does_not_search(self):
        state = self.gap_state()
        state["reasoning_result"]["retrieval_request"] = {}
        result = await retrieval.supplemental_retrieval(state, self.runtime)
        self.assertEqual(result["retrieval_stop_reason"], "invalid_retrieval_request")
        self.assertEqual(result["retrieval_rounds"], 0)

    async def test_graph_gap_retrieve_resume_and_finalize(self):
        builder = StateGraph(state_module.State, context_schema=cot.Context)
        for name, fn in (("cot_node", cot.cot_node), ("supplemental_retrieval", retrieval.supplemental_retrieval),
                         ("answer_node", answer.answer_node)):
            builder.add_node(name, fn)
        builder.add_edge(START, "cot_node")
        builder.add_conditional_edges("cot_node", retrieval.branch_next, ["supplemental_retrieval", "answer_node"])
        builder.add_conditional_edges("supplemental_retrieval", retrieval.retrieval_next, ["cot_node", "answer_node"])
        builder.add_edge("answer_node", END)
        model = Model("材料不足", verdict("needs_retrieval"), "三项政策的总结", verdict())
        # Runtime is supplied by LangGraph; use the real Context schema.
        with self.pipeline(results("第三项政策")), patch.object(cot, "load_chat_model", return_value=model):
            result = await builder.compile().ainvoke(self.state,
                context=cot.Context(model="test/model", answer_polish_enabled=False))
        self.assertEqual(result["answer_status"], "validated")
        self.assertEqual(result["retrieval_rounds"], 1)
        self.assertEqual(result["cot_retry_stats"]["model_executions"], 4)


if __name__ == "__main__":
    unittest.main()
