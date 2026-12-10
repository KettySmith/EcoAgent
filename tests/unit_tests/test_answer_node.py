"""Verify final output and full graph handoff without external model/RAG services."""

import asyncio
import importlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Import NumPy before patch.dict snapshots sys.modules; its C extensions cannot be reloaded.
import numpy as np

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

_package = types.ModuleType("eco_agent")
_package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/eco_agent")]
with patch.dict(sys.modules, {"eco_agent": _package}):
    answer = importlib.import_module("eco_agent.nodes.answer_node")
    numerical = importlib.import_module("eco_agent.nodes.numerical_node")
    cot = importlib.import_module("eco_agent.nodes.cot_node")
    logging = importlib.import_module("eco_agent.inference_logging")
    _test_modules = {key: value for key, value in sys.modules.items()
                     if key == "eco_agent" or key.startswith("eco_agent.")}


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0
        self.messages = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        self.messages.append(messages)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class AnswerNodeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.modules = patch.dict(sys.modules, _test_modules)
        self.modules.start()
        self.env = patch.dict(os.environ, {"ECO_AGENT_LOG_ENABLED": "false", "ANSWER_POLISH_ENABLED": "false"})
        self.env.start()
        self.runtime = SimpleNamespace(context=SimpleNamespace(model="test/model", answer_polish_enabled=False))
        self.validations = [{"passed": True, "issues": []}]

    def tearDown(self):
        for logger in logging._LOGGERS.values():
            for handler in logger.handlers:
                handler.close()
        logging._LOGGERS.clear()
        self.env.stop()
        self.modules.stop()

    def state(self, status="validated", text="合肥74%不高于武汉76%。"):
        return {"question": "合肥12月湿度是否高于武汉？", "numerical_status": status,
                "reasoning_result": {"source": "numerical", "status": status, "answer": text},
                "numerical_validation": self.validations, "numerical_evidence": []}

    async def test_validated_answer_is_preserved_without_model_or_old_sql_fields(self):
        state = self.state(text="**合肥为74%，武汉为76%，合肥不高于武汉。**")
        state.update({"sql_result": [[999]], "sql_headers": ["旧字段"],
                      "messages": [ToolMessage(content='{"result": 888}', tool_call_id="old")],
                      "final_answer": "旧答案"})
        with patch.object(numerical, "load_chat_model", side_effect=AssertionError("不能再调用模型")):
            result = await answer.answer_node(state, self.runtime)
        self.assertEqual(result["final_answer"], state["reasoning_result"]["answer"])
        self.assertEqual(result["answer"], result["final_answer"])
        self.assertEqual(result["messages"][0].content, result["final_answer"])
        self.assertEqual(result["answer_status"], "validated")
        self.assertNotIn("2", result["final_answer"])

    async def test_legacy_numerical_snapshot_supported(self):
        state = self.state()
        state["final_answer"] = state.pop("reasoning_result")["answer"]
        self.assertEqual((await answer.answer_node(state, self.runtime))["final_answer"], state["final_answer"])

    async def test_incomplete_statuses_never_publish_unchecked_candidate(self):
        for status in ("partial", "budget_exhausted", "error", "unknown"):
            with self.subTest(status=status):
                state = self.state(status, "错误结论：合肥更高，数据库密码=secret")
                state["numerical_validation"] = [{"passed": False, "issues": [{
                    "code": "TIME_GRAIN_MISMATCH", "message": "使用了年度值", "repair_action": "改用12月数据"}]}]
                state["numerical_evidence"] = [
                    {"tool": "calculate", "args": {"expression": "74 > 76"},
                     "result": {"success": True, "result": False}},
                    {"tool": "get_temp_table_info", "result": {"success": True, "schema": "internal_schema"}},
                    {"tool": "calculate", "result": {"success": False, "result": 999}},
                ]
                result = await answer.answer_node(state, self.runtime)
                text = result["final_answer"]
                self.assertNotIn("错误结论", text)
                self.assertNotIn("secret", text)
                self.assertNotIn("internal_schema", text)
                self.assertNotIn("999", text)
                if status not in {"budget_exhausted", "error"}:
                    self.assertIn("使用了年度值", text)
                self.assertIn("使用了年度值", result["answer_draft"])
                self.assertNotIn("74 > 76", text)
                self.assertNotIn("false", text)
                self.assertNotIn("中间结果", text)
                self.assertIn("改用12月数据", result["answer_draft"])
                self.assertIn("74 > 76", result["answer_draft"])
                self.assertNotEqual(result["answer_status"], "validated")

    async def test_validated_flag_without_passing_verdict_is_not_enough(self):
        for validations in ([], [{"passed": False, "issues": []}], [{"passed": True, "issues": [{}]}]):
            state = self.state(text="不能公开的候选结论")
            state["numerical_validation"] = validations
            result = await answer.answer_node(state, self.runtime)
            self.assertEqual(result["answer_status"], "unverified")
            self.assertNotIn("不能公开的候选结论", result["final_answer"])

    async def test_empty_validated_answer_is_not_published(self):
        result = await answer.answer_node(self.state(text="  "), self.runtime)
        self.assertEqual(result["answer_status"], "unverified")
        self.assertTrue(result["final_answer"].strip())

    async def test_sql_and_percentage_intermediates_preserve_recorded_values(self):
        state = self.state("partial")
        state["numerical_evidence"] = [
            {"tool": "calculate_percentage", "result": {"success": True, "result": 25, "unit": "percent"}},
            {"tool": "execute_sqlite", "result": {"success": True, "row_count": 1, "result": "| 湿度 |\n| --- |\n| 74 |"}},
        ]
        result = await answer.answer_node(state, self.runtime)
        self.assertIn("25%", result["answer_draft"])
        self.assertIn("| 74 |", result["answer_draft"])
        self.assertNotIn("25%", result["final_answer"])
        self.assertNotIn("| 74 |", result["final_answer"])

    async def test_empty_query_is_not_presented_as_zero(self):
        state = self.state("partial")
        state["numerical_evidence"] = [{"tool": "execute_sql", "result": {
            "success": True, "row_count": 0, "result": "| x |\n| --- |"}}]
        result = await answer.answer_node(state, self.runtime)
        self.assertIn("未返回数据", result["answer_draft"])
        self.assertIn("空结果不能视为数值零", result["answer_draft"])
        self.assertNotIn("0", result["final_answer"])

    async def test_current_cot_branch_takes_precedence_over_old_numerical_state(self):
        state = self.state()
        state["reasoning_result"] = {"source": "cot", "status": "generated", "answer": "经济增长受到多方面因素影响。"}
        result = await answer.answer_node(state, self.runtime)
        self.assertEqual(result["answer_status"], "unverified")
        self.assertEqual(result["final_answer"], state["reasoning_result"]["answer"])

    async def test_cot_content_blocks_only_publish_visible_text(self):
        state = {"reasoning_result": {"source": "cot", "status": "generated", "answer": [
            {"type": "reasoning", "text": "private reasoning"}, {"type": "text", "text": "公开回答"}]}}
        result = await answer.answer_node(state, self.runtime)
        self.assertEqual(result["final_answer"], "公开回答")

    async def test_missing_result_does_not_fall_back_to_router_or_tool_messages(self):
        result = await answer.answer_node({"messages": [AIMessage(content='{"router":"Numerical"}')],
            "final_answer": "checkpoint旧答案"}, self.runtime)
        self.assertEqual(result["answer_status"], "missing_result")
        self.assertNotIn("checkpoint", result["final_answer"])
        self.assertNotIn("router", result["final_answer"])

    async def run_polish(self, state, responses):
        self.runtime.context.answer_polish_enabled = True
        model = FakeModel(responses)
        with patch.object(answer, "load_chat_model", return_value=model) as loader:
            result = await answer.answer_node(state, self.runtime)
        loader.assert_called_once_with("test/model", max_retries=0)
        return result, model

    async def test_polish_produces_natural_reply_and_preserves_status(self):
        rewritten = "合肥的相对湿度为74%，武汉为76%，因此合肥不高于武汉。"
        result, model = await self.run_polish(self.state(), [AIMessage(content=rewritten),
            AIMessage(content='{"faithful":true,"customer_friendly":true}')])
        self.assertEqual(result["final_answer"], rewritten)
        self.assertEqual(result["answer_status"], "validated")
        self.assertEqual(result["answer_draft"], self.state()["reasoning_result"]["answer"])
        self.assertEqual(result["answer_polish"], {"status": "applied", "model_calls": 2})
        self.assertEqual(model.calls, 2)

    async def test_polish_cannot_add_uncomputed_difference(self):
        result, model = await self.run_polish(self.state(), [AIMessage(content="合肥74%，武汉76%，合肥低2个百分点。")])
        self.assertEqual(result["final_answer"], self.state()["reasoning_result"]["answer"])
        self.assertEqual(result["answer_polish"]["reason"], "numeric_mismatch")
        self.assertEqual(model.calls, 1)

    async def test_polish_cannot_change_units(self):
        result, model = await self.run_polish(self.state(), [AIMessage(content="合肥74，武汉76，合肥不高于武汉。")])
        self.assertEqual(result["answer_polish"]["reason"], "numeric_mismatch")
        self.assertEqual(model.calls, 1)

    async def test_fidelity_review_rejects_swapped_city_values(self):
        result, model = await self.run_polish(self.state(), [AIMessage(content="合肥76%，武汉74%，合肥更高。"),
            AIMessage(content='{"faithful":false,"customer_friendly":true}')])
        self.assertEqual(result["final_answer"], self.state()["reasoning_result"]["answer"])
        self.assertEqual(result["answer_polish"]["reason"], "fidelity_check_failed")
        self.assertEqual(model.calls, 2)

    async def test_incomplete_polish_does_not_receive_unverified_numbers_or_raw_error(self):
        state = self.state("partial", "错误候选：合肥更高")
        state["numerical_validation"] = [{"passed": False, "issues": [{
            "message": "现有结果使用了年度平均值，尚不能回答12月的问题", "repair_action": "查询12月"}]}]
        state["numerical_evidence"] = [{"tool": "calculate", "args": {"expression": "82 > 81"},
            "result": {"success": True, "result": True}}]
        text = "目前还无法确认12月的比较结果，因为现有结果使用了年度平均值，还需要核对该月份的数据。"
        result, model = await self.run_polish(state, [AIMessage(content=text),
            AIMessage(content='{"faithful":true,"customer_friendly":true}')])
        self.assertEqual(result["final_answer"], text)
        self.assertEqual(result["answer_status"], "partial")
        self.assertIn("82 > 81", result["answer_draft"])
        for messages in model.messages:
            self.assertNotIn("82", messages[-1].content)
            self.assertNotIn("81", messages[-1].content)
            self.assertNotIn("错误候选", messages[-1].content)

    async def test_incomplete_polish_cannot_claim_confirmed_answer(self):
        state = self.state("error")
        result, _ = await self.run_polish(state, [AIMessage(content="已经确认合肥高于武汉。"),
            AIMessage(content='{"faithful":false,"customer_friendly":true}')])
        self.assertIn("还无法确认", result["final_answer"])
        self.assertEqual(result["answer_status"], "error")

    async def test_polish_failure_uses_readable_fallback_not_internal_report(self):
        result, model = await self.run_polish(self.state("budget_exhausted"), [TimeoutError("model unavailable")])
        self.assertIn("还无法确认", result["final_answer"])
        self.assertNotIn("调用次数", result["final_answer"])
        self.assertNotIn("model unavailable", result["final_answer"])
        self.assertEqual(result["answer_polish"]["status"], "fallback")
        self.assertEqual(model.calls, 1)

    async def test_polish_empty_output_and_invalid_review_fail_closed(self):
        for responses in ([AIMessage(content=" ")], [AIMessage(content="合肥74%，武汉76%，合肥不高于武汉。"),
                AIMessage(content='{"faithful":"true","customer_friendly":true}')],
                [AIMessage(content="合肥74%，武汉76%，合肥不高于武汉。"), AIMessage(content="not JSON")]):
            result, _ = await self.run_polish(self.state(), responses)
            self.assertEqual(result["final_answer"], self.state()["reasoning_result"]["answer"])
            self.assertEqual(result["answer_polish"]["status"], "fallback")

    async def test_polish_timeout_covers_entire_presentation_stage(self):
        class SlowModel:
            async def ainvoke(self, messages):
                await asyncio.sleep(1)
        self.runtime.context.answer_polish_enabled = True
        self.runtime.context.answer_polish_timeout_seconds = 0.001
        with patch.object(answer, "load_chat_model", return_value=SlowModel()):
            result = await answer.answer_node(self.state(), self.runtime)
        self.assertEqual(result["answer_polish"]["error_type"], "TimeoutError")
        self.assertEqual(result["final_answer"], self.state()["reasoning_result"]["answer"])

    async def test_polish_cancellation_is_not_swallowed(self):
        class CancelledModel:
            async def ainvoke(self, messages):
                raise asyncio.CancelledError()
        self.runtime.context.answer_polish_enabled = True
        with patch.object(answer, "load_chat_model", return_value=CancelledModel()):
            with self.assertRaises(asyncio.CancelledError):
                await answer.answer_node(self.state(), self.runtime)

    async def test_cot_polish_does_not_upgrade_validation_status(self):
        state = {"reasoning_result": {"source": "cot", "status": "generated", "answer": "经济增长受到多方面因素影响。"}}
        text = "经济增长通常受到多方面因素的共同影响。"
        result, _ = await self.run_polish(state, [AIMessage(content=text),
            AIMessage(content='{"faithful":true,"customer_friendly":true}')])
        self.assertEqual(result["final_answer"], text)
        self.assertEqual(result["answer_status"], "unverified")

    def load_main_graph(self, branch):
        @logging.log_inference(start=True)
        async def rag_node(state, runtime: Runtime[answer.Context]):
            return {"retrieved_docs": "参考文献", "retrieved_tables": "合肥12月74%，武汉12月76%", "table_source": "meilisearch"}

        @logging.log_inference
        async def router_node(state, runtime: Runtime[answer.Context]):
            return {"messages": [AIMessage(content=json.dumps({"router": branch}))]}

        rag_module = types.ModuleType("eco_agent.nodes.rag_node")
        rag_module.rag_node = rag_node
        router_module = types.ModuleType("eco_agent.nodes.router_node")
        router_module.router_node = router_node
        with patch.dict(sys.modules, {"eco_agent.nodes.rag_node": rag_module, "eco_agent.nodes.router_node": router_module}):
            module = importlib.import_module("eco_agent.graph")
        sys.modules["eco_agent.graph"] = module
        return module.graph

    async def test_actual_main_graph_reaches_answer_and_logs_one_complete_run(self):
        model = FakeModel([
            AIMessage(content="比较12月值", tool_calls=[{"name": "calculate", "args": {"expression": "74 > 76"}, "id": "compare"}]),
            AIMessage(content="合肥74%不高于武汉76%。"),
            AIMessage(content='{"passed":true,"issues":[]}'),
        ])
        graph = self.load_main_graph("Numerical")
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "ECO_AGENT_LOG_ENABLED": "true", "ECO_AGENT_LOG_DIR": directory,
        }), patch.object(numerical, "load_chat_model", return_value=model):
            events = [event async for event in graph.astream({"question": "合肥12月湿度是否高于武汉？"},
                context=answer.Context(model="test/model"), stream_mode="updates")]
            paths = list(Path(directory).glob("*.jsonl"))
            records = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
            self.assertEqual([next(iter(event)) for event in events], ["rag_node", "router_node", "numerical_node", "answer_node"])
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["final_answer"], "合肥74%不高于武汉76%。")
            self.assertEqual([event["node"] for event in records[0]["events"] if event["event"] == "node_end"],
                             ["rag_node", "router_node", "numerical_node", "answer_node"])
            self.assertEqual(model.calls, 3)
            self.assertEqual(records[0]["tool_calls"], {"started": 1, "succeeded": 1, "failed": 0, "cancelled": 0, "blocked": 0})
            start = next(event for event in records[0]["events"] if event["event"] == "tool_call_start")
            end = next(event for event in records[0]["events"] if event["event"] == "tool_call_end")
            self.assertEqual(start["execution_id"], end["execution_id"])
            self.assertEqual(end["step_id"], "compare")
            self.assertIs(end["result"]["result"], False)
            self.assertTrue(next(event for event in records[0]["events"] if event["event"] == "numerical_validation")["passed"])

            self.assertEqual(events[-1]["answer_node"]["answer_status"], "validated")
            self.assertEqual(events[-2]["numerical_node"]["inference_run_id"], events[-1]["answer_node"]["inference_run_id"])
            self.assertEqual(events[-1]["answer_node"]["inference_log"], {})

    async def test_main_graph_applies_polish_and_keeps_full_log(self):
        graph = self.load_main_graph("Numerical")
        reasoning = FakeModel([AIMessage(content="合肥74%不高于武汉76%。"), AIMessage(content='{"passed":true,"issues":[]}')])
        text = "合肥的相对湿度为74%，武汉为76%，合肥不高于武汉。"
        presentation = FakeModel([AIMessage(content=text), AIMessage(content='{"faithful":true,"customer_friendly":true}')])
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "ECO_AGENT_LOG_ENABLED": "true", "ECO_AGENT_LOG_DIR": directory, "ANSWER_POLISH_ENABLED": "true",
        }), patch.object(numerical, "load_chat_model", return_value=reasoning), patch.object(answer, "load_chat_model", return_value=presentation):
            result = await graph.ainvoke({"question": "合肥湿度是否高于武汉？"}, context=answer.Context(model="test/model"))
            records = [json.loads(line) for path in Path(directory).glob("*.jsonl") for line in path.read_text().splitlines()]
        self.assertEqual(result["final_answer"], text)
        self.assertEqual(result["answer_status"], "validated")
        self.assertEqual(result["answer_polish"]["status"], "applied")
        self.assertEqual(reasoning.calls, 2)
        self.assertEqual(presentation.calls, 2)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["final_answer"], text)
        self.assertEqual(records[0]["events"][-1]["output"]["answer_polish"]["model_calls"], 2)
        self.assertEqual(records[0]["schema_version"], 2)
        self.assertEqual(records[0]["answer_origin"], "polished")
        self.assertEqual(records[0]["answer_status"], "validated")
        self.assertEqual(records[0]["reasoning_source"], "numerical")
        self.assertEqual(records[0]["reasoning_result"]["answer"], "合肥74%不高于武汉76%。")
        self.assertEqual(records[0]["answer_basis"], "合肥74%不高于武汉76%。")
        self.assertEqual(records[0]["model_calls"]["started"], 4)
        self.assertEqual(records[0]["model_calls"]["succeeded"], 4)
        self.assertEqual(records[0]["model_calls"]["by_purpose"], {
            "reasoning": 1, "validation": 1, "answer_polish": 1, "answer_fidelity": 1})
        stages = records[0]["events"]
        rewritten = next(event for event in stages if event["event"] == "model_call_end" and event["purpose"] == "answer_polish")
        self.assertEqual(rewritten["response"]["content"], text)
        check = next(event for event in stages if event["event"] == "answer_fidelity_check")
        self.assertEqual(check["verdict"], {"faithful": True, "customer_friendly": True})


    async def test_log_retains_rejected_polish_and_authoritative_final_source(self):
        self.runtime.context.answer_polish_enabled = True
        model = FakeModel([AIMessage(content="合肥74%，武汉76%，低2个百分点。")])
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "ECO_AGENT_LOG_ENABLED": "true", "ECO_AGENT_LOG_DIR": directory,
        }), patch.object(answer, "load_chat_model", return_value=model):
            result = await answer.answer_node(self.state(), self.runtime)
            records = [json.loads(line) for path in Path(directory).glob("*.jsonl") for line in path.read_text().splitlines()]
        record = records[0]
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["answer_origin"], "reasoning_result")
        self.assertEqual(record["final_answer_node"], "answer_node")
        self.assertEqual(record["final_answer"], self.state()["reasoning_result"]["answer"])
        self.assertEqual(record["model_calls"]["started"], 1)
        call = next(event for event in record["events"] if event["event"] == "model_call_end")
        self.assertIn("2个百分点", call["response"]["content"])
        decision = next(event for event in record["events"] if event["event"] == "answer_polish_decision")
        self.assertEqual(decision["reason"], "numeric_mismatch")
        self.assertEqual(decision["selected_text"], result["final_answer"])
        self.assertFalse(next(event for event in record["events"] if event["event"] == "answer_numeric_check")["passed"])

    async def test_log_distinguishes_incomplete_draft_basis_and_customer_reply(self):
        state = self.state("partial")
        state["numerical_validation"] = [{"passed": False, "issues": [{
            "message": "使用了年度值", "repair_action": "改用12月数据"}]}]
        state["numerical_evidence"] = [{"tool": "calculate", "args": {"expression": "82 > 81"},
            "result": {"success": True, "result": True}}]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "ECO_AGENT_LOG_ENABLED": "true", "ECO_AGENT_LOG_DIR": directory,
        }):
            await answer.answer_node(state, self.runtime)
            records = [json.loads(line) for path in Path(directory).glob("*.jsonl") for line in path.read_text().splitlines()]
        record = records[0]
        self.assertEqual(record["answer_origin"], "customer_fallback")
        self.assertEqual(record["answer_status"], "partial")
        self.assertIn("82 > 81", record["answer_draft"])
        self.assertNotIn("82", record["answer_basis"])
        self.assertEqual(record["answer_basis"], record["final_answer"])
        self.assertEqual(record["model_calls"]["started"], 0)
        self.assertEqual(record["answer_polish"]["status"], "disabled")

    async def test_tool_retry_and_blocking_are_logged_separately(self):
        class Tool:
            name = "calculate"
            good_attempts = 0
            async def ainvoke(self, args):
                if args.get("expression") == "bad":
                    return {"success": False, "error": "invalid expression"}
                self.good_attempts += 1
                if self.good_attempts == 1:
                    raise TimeoutError("temporarily unavailable")
                return {"success": True, "result": False}
        @logging.log_inference
        async def numerical_node(state, runtime):
            budget = numerical.InferenceBudget(numerical.NumericalRetryPolicy(base_delay_seconds=0))
            executor = numerical.ToolExecutor({"calculate": Tool()}, budget)
            for expression in ("74 > 76", "bad", "bad"):
                await executor.run("calculate", {"expression": expression}, step_id="step", react_round=1)
            return {"final_answer": "test", "numerical_status": "partial"}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "ECO_AGENT_LOG_ENABLED": "true", "ECO_AGENT_LOG_DIR": directory,
        }):
            await numerical_node({"question": "test"}, self.runtime)
            records = [json.loads(line) for path in Path(directory).glob("*.jsonl") for line in path.read_text().splitlines()]
        record = records[0]
        self.assertEqual(record["tool_calls"], {"started": 3, "succeeded": 1, "failed": 2, "cancelled": 0, "blocked": 1})
        attempts = [event for event in record["events"] if event["event"] == "tool_call_end"]
        self.assertEqual([event["attempt"] for event in attempts], [1, 2, 1])
        blocked = next(event for event in record["events"] if event["event"] == "tool_call_blocked")
        self.assertEqual(blocked["error"]["code"], "REPEATED_FAILED_CALL")

    async def test_query_analysis_is_logged_inside_retrieval_node(self):
        analyzer_module = importlib.import_module("eco_agent.rag.query_analyzer")
        model = FakeModel([AIMessage(content='{"metrics":["湿度"],"time":["12月"],"location":["合肥"]}')])
        @logging.log_inference(start=True)
        async def rag_node(state, runtime):
            with patch.object(analyzer_module, "load_chat_model", return_value=model):
                result = await analyzer_module.QueryAnalyzer("test/model").query_analyze(state["question"])
            return {"final_answer": "检索分析完成", "query_analysis": result}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "ECO_AGENT_LOG_ENABLED": "true", "ECO_AGENT_LOG_DIR": directory,
        }):
            await rag_node({"question": "合肥12月湿度"}, self.runtime)
            records = [json.loads(line) for path in Path(directory).glob("*.jsonl") for line in path.read_text().splitlines()]
        self.assertEqual(records[0]["model_calls"]["by_purpose"], {"query_analysis": 1})
        response = next(event for event in records[0]["events"] if event["event"] == "model_call_end")
        self.assertIn("湿度", response["response"]["content"])

    async def test_actual_main_graph_cot_branch_uses_same_answer_node(self):
        graph = self.load_main_graph("Semantic")
        model = FakeModel([AIMessage(content="经济增长受到多方面因素影响。"),
                           AIMessage(content='{"passed":true,"issues":[]}')])
        with patch.object(cot, "load_chat_model", return_value=model):
            result = await graph.ainvoke({"question": "经济增长的影响因素有哪些？"}, context=answer.Context(model="test/model"))
        self.assertEqual(result["answer_status"], "validated")
        self.assertEqual(result["final_answer"], "经济增长受到多方面因素影响。")
        self.assertEqual(model.calls, 2)

    async def test_cli_only_prints_final_answer_at_answer_node(self):
        graph = self.load_main_graph("Numerical")
        model = FakeModel([AIMessage(content="合肥74%不高于武汉76%。"), AIMessage(content='{"passed":true,"issues":[]}')])
        with patch("dotenv.load_dotenv", return_value=False):
            main = importlib.import_module("eco_agent.main")
        with patch.object(main, "graph", graph), patch.object(numerical, "load_chat_model", return_value=model):
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                await main.main([])
        self.assertEqual(stdout.getvalue().count("最终答案："), 1)
        self.assertIn("执行节点：answer_node", stdout.getvalue())

    async def test_eval_graph_includes_finalization(self):
        # Importing the evaluation entry must not require the retrieval pipeline.
        with patch("dotenv.load_dotenv", return_value=False):
            evaluation = importlib.import_module("eco_agent.table_eval")
        model = FakeModel([AIMessage(content="已知数据不足，无法回答。"), AIMessage(content='{"passed":true,"issues":[]}')])
        with patch.object(numerical, "load_chat_model", return_value=model):
            events = [event async for event in evaluation.build_eval_graph().astream({"question": "q"},
                context=answer.Context(model="test/model"), stream_mode="updates")]
        self.assertEqual([next(iter(event)) for event in events], ["numerical_node", "answer_node"])
        self.assertEqual(events[-1]["answer_node"]["final_answer"], "已知数据不足，无法回答。")


if __name__ == "__main__":
    unittest.main()
