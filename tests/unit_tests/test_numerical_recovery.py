"""Exercise numerical inference without model APIs, MySQL or RAG startup."""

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

# Import NumPy before patch.dict snapshots sys.modules; its C extensions cannot be reloaded.
import numpy as np

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

# The production package imports the graph (and retrieval services) eagerly.
# Load the real numerical modules under an isolated package for offline tests.
_package = types.ModuleType("eco_agent")
_package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/eco_agent")]
with patch.dict(sys.modules, {"eco_agent": _package}):
    rt = importlib.import_module("eco_agent.numerical_runtime")
    node = importlib.import_module("eco_agent.nodes.numerical_node")
    recovery = importlib.import_module("eco_agent.nodes.numerical_recovery")
    sqlite = importlib.import_module("eco_agent.tools.sqlite_tools")
    sql = importlib.import_module("eco_agent.tools.sql_tools")
    basic = importlib.import_module("eco_agent.tools.basic_tools")
    utils = importlib.import_module("eco_agent.utils")
    _test_modules = {key: value for key, value in sys.modules.items() if key == "eco_agent" or key.startswith("eco_agent.")}


class FakeTool:
    def __init__(self, name, function):
        self.name, self.function, self.calls = name, function, []

    async def ainvoke(self, args):
        self.calls.append(args)
        result = self.function(args)
        return await result if hasattr(result, "__await__") else result


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.bound_names = []

    def bind_tools(self, tools):
        self.bound_names = [tool.name for tool in tools]
        return self

    async def ainvoke(self, messages):
        self.calls.append(list(messages) if isinstance(messages, list) else messages)
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


def verdict(passed=True):
    return AIMessage(content=json.dumps({"passed": passed, "issues": [] if passed else [
        {"code": "TIME_GRAIN_MISMATCH", "message": "用了年度值", "repair_action": "改用12月数据"}
    ]}))


def call(name="calculate", args=None, id="calc"):
    return {"name": name, "args": args or {"expression": "74 > 76"}, "id": id}


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.modules = patch.dict(sys.modules, _test_modules)
        self.modules.start()
        self.policy = rt.NumericalRetryPolicy(base_delay_seconds=0)
        self.budget = rt.InferenceBudget(self.policy)
        self.token = rt.ACTIVE_BUDGET.set(self.budget)
        self.env = patch.dict(os.environ, {"ECO_AGENT_LOG_ENABLED": "false"})
        self.env.start()

    def tearDown(self):
        rt.ACTIVE_BUDGET.reset(self.token)
        sqlite._temp_manager.close_all()
        self.env.stop()
        self.modules.stop()

    def executor(self, *tools, budget=None):
        return rt.ToolExecutor({tool.name: tool for tool in tools}, budget or self.budget, "12月湿度比较")

    async def run_tool(self, executor, name, args=None):
        return await executor.run(name, args or {}, step_id="step", react_round=1)

    async def run_node(self, model, **policy):
        runtime = SimpleNamespace(context=SimpleNamespace(model="test/model", numerical_retry_policy={
            "base_delay_seconds": 0, **policy,
        }))
        with patch.object(node, "load_chat_model", return_value=model):
            return await node.numerical_node({"question": "2020年12月合肥湿度是否高于武汉？",
                "table_source": "meilisearch", "retrieved_tables": "合肥12月74%，武汉12月76%"}, runtime)

    def test_error_protocol_and_false_result(self):
        self.assertEqual(rt.classify_error("SQLite: no such table: t")["code"], "TABLE_NOT_FOUND")
        self.assertEqual(rt.classify_error("SQLite: no such column: GDP")["code"], "COLUMN_NOT_FOUND")
        self.assertTrue(rt.parse_result('{"success": true, "result": false}')[0])
        self.assertTrue(rt.parse_result("SELECT 1")[0])
        explicit = rt.error_info("CUSTOM", "timeout", "stop", "stop")
        self.assertEqual(rt.failure(explicit)["error"]["retry_mode"], "stop")

    async def test_transient_tool_retries_and_audits_each_attempt(self):
        results = iter([TimeoutError(), ConnectionError(), {"success": True, "result": 5}])
        def invoke(args):
            item = next(results)
            if isinstance(item, Exception):
                raise item
            return item
        tool = FakeTool("calculate", invoke)
        executor = self.executor(tool)
        result = await self.run_tool(executor, tool.name)
        self.assertTrue(result["success"])
        self.assertEqual(self.budget.counts["tool_executions"], 3)
        self.assertEqual(self.budget.counts["tool_retries"], 2)
        self.assertEqual(self.budget.counts["tool_failures"], 0)
        self.assertEqual(len(self.budget.trace), 3)

    async def test_nontransient_repeat_blocked_but_new_args_allowed(self):
        tool = FakeTool("calculate", lambda args: {"success": False, "error": "invalid expression"})
        executor = self.executor(tool)
        await self.run_tool(executor, tool.name, {"expression": "bad"})
        repeated = await self.run_tool(executor, tool.name, {"expression": "bad"})
        self.assertEqual(repeated["error"]["code"], "REPEATED_FAILED_CALL")
        await self.run_tool(executor, tool.name, {"expression": "different"})
        self.assertEqual(len(tool.calls), 2)

    async def test_forbidden_call_blocked_and_failure_circuit_opens(self):
        tool = FakeTool("execute_sql", lambda args: rt.failure("禁止操作"))
        executor = self.executor(tool)
        for index in range(3):
            await self.run_tool(executor, tool.name, {"sql_query": str(index)})
        result = await self.run_tool(executor, tool.name, {"sql_query": "SELECT 1"})
        self.assertEqual(result["error"]["code"], "TOOL_CIRCUIT_OPEN")
        self.assertEqual(len(tool.calls), 3)

    async def test_tool_allowlist_enforced(self):
        executor = self.executor()
        result = await self.run_tool(executor, "execute_sql")
        self.assertEqual(result["error"]["code"], "TOOL_NOT_ALLOWED")
        self.assertEqual(self.budget.counts["tool_executions"], 0)
        self.assertNotIn("execute_sql", node._allowed_tools("meilisearch"))
        self.assertIn("get_table_info", node._allowed_tools("sql_table"))
        self.assertNotIn("execute_sql", node._allowed_tools(""))

    async def test_tool_budget_shared_by_attempts(self):
        budget = rt.InferenceBudget(rt.NumericalRetryPolicy(max_tool_executions=1, base_delay_seconds=0))
        tool = FakeTool("calculate", lambda args: {"success": True})
        executor = self.executor(tool, budget=budget)
        await self.run_tool(executor, tool.name)
        with self.assertRaises(rt.BudgetExceeded):
            await self.run_tool(executor, tool.name)
        self.assertEqual(len(tool.calls), 1)

    async def test_nested_model_failures_do_not_multiply_tool_retries(self):
        model = FakeModel([TimeoutError("timeout")] * 10)
        @rt.structured_result
        async def generate(args):
            return (await rt.invoke_model(model, "SQL", purpose="sql_generation")).content
        executor = self.executor(FakeTool("generate_sql", generate))
        result = await self.run_tool(executor, "generate_sql")
        self.assertEqual(len(model.calls), 3)
        self.assertEqual(self.budget.counts["tool_executions"], 1)
        self.assertEqual(result["error"]["code"], "MODEL_CALL_FAILED")
        self.assertEqual(self.budget.counts["model_retries"], 2)

    async def test_model_nontransient_not_retried(self):
        model = FakeModel([ValueError("invalid API key")])
        with self.assertRaises(rt.ModelInvocationFailed):
            await rt.invoke_model(model, [])
        self.assertEqual(len(model.calls), 1)

    async def test_model_transient_eventually_recovers(self):
        model = FakeModel([TimeoutError(), AIMessage(content="ok")])
        self.assertEqual((await rt.invoke_model(model, [])).content, "ok")
        self.assertEqual(self.budget.counts["model_executions"], 2)

    async def test_retry_after_respects_remaining_deadline(self):
        error = RuntimeError("limited")
        error.response = SimpleNamespace(headers={"retry-after": "1000"})
        with self.assertRaises(rt.BudgetExceeded):
            await self.budget.backoff(1, error)

    async def test_tool_timeout_is_bounded(self):
        async def slow(args):
            await asyncio.sleep(1)
        budget = rt.InferenceBudget(rt.NumericalRetryPolicy(tool_timeout_seconds=0.001,
            max_transient_tool_attempts=1, base_delay_seconds=0))
        executor = self.executor(FakeTool("slow", slow), budget=budget)
        result = await self.run_tool(executor, "slow")
        self.assertFalse(result["success"])
        self.assertEqual(result["error"]["code"], "TRANSIENT_ERROR")

    async def test_cancellation_propagates(self):
        async def cancelled(args):
            raise asyncio.CancelledError()
        executor = self.executor(FakeTool("cancelled", cancelled))
        with self.assertRaises(asyncio.CancelledError):
            await self.run_tool(executor, "cancelled")

    async def test_real_calculator_returns_structured_error(self):
        value = json.loads(await basic.calculate.ainvoke({"expression": "1/0"}))
        self.assertFalse(value["success"])
        self.assertEqual(value["error"]["retry_mode"], "repair")
        value = json.loads(await basic.calculate.ainvoke({"expression": "74 > 76"}))
        self.assertIs(value["result"], False)

    async def test_sqlite_schema_repair_uses_actual_columns_and_original_error(self):
        generator = FakeTool("generate_sqlite_sql", lambda args: 'SELECT "值" FROM "humidity"')
        executor = self.executor(sqlite.create_table_from_markdown, sqlite.get_temp_table_info,
                                 sqlite.execute_sqlite, generator)
        await self.run_tool(executor, "create_table_from_markdown", {
            "markdown_table": "| 指标 | 值 |\n| --- | --- |\n| 12月 | 74 |", "table_name": "humidity"})
        args = {"sql_query": 'SELECT missing FROM "humidity"', "table_name": "humidity"}
        failed = await self.run_tool(executor, "execute_sqlite", args)
        self.assertEqual(failed["error"]["code"], "COLUMN_NOT_FOUND")
        result = await recovery.repair_sql_failure(executor, name="execute_sqlite", args=args,
            outcome=failed, step_id="sql", react_round=1, repair_counts={})
        self.assertTrue(result["success"])
        self.assertIn("74", result["result"]["result"])
        self.assertIn("missing", generator.calls[0]["sql_error"])
        self.assertIn("值", generator.calls[0]["table_info"])
        self.assertEqual(self.budget.counts["sql_repairs"], 1)

    async def test_missing_table_does_not_guess_or_build_combined_markdown(self):
        generator = FakeTool("generate_sqlite_sql", lambda args: "SELECT 1")
        executor = self.executor(sqlite.get_temp_table_info, sqlite.execute_sqlite, generator)
        args = {"sql_query": "SELECT * FROM missing"}
        failed = await self.run_tool(executor, "execute_sqlite", args)
        result = await recovery.repair_sql_failure(executor, name="execute_sqlite", args=args,
            outcome=failed, step_id="sql", react_round=1, repair_counts={})
        self.assertFalse(result["success"])
        self.assertEqual(len(generator.calls), 0)
        self.assertIn("create_table_from_markdown", result["recovery"][0]["instruction"])

    async def test_same_sql_allowed_after_missing_table_is_created(self):
        executor = self.executor(sqlite.create_table_from_markdown, sqlite.execute_sqlite)
        args = {"sql_query": "SELECT x FROM repaired", "table_name": "repaired"}
        self.assertFalse((await self.run_tool(executor, "execute_sqlite", args))["success"])
        await self.run_tool(executor, "create_table_from_markdown", {
            "markdown_table": "| x |\n| --- |\n| 1 |", "table_name": "repaired"})
        self.assertTrue((await self.run_tool(executor, "execute_sqlite", args))["success"])

    async def test_synchronous_sqlite_query_can_be_interrupted(self):
        await sqlite.create_table_from_markdown.ainvoke({
            "markdown_table": "| x |\n| --- |\n| 1 |", "table_name": "slow"})
        budget = rt.InferenceBudget(rt.NumericalRetryPolicy(tool_timeout_seconds=0.01))
        token = rt.ACTIVE_BUDGET.set(budget)
        try:
            result = json.loads(await sqlite.execute_sqlite.ainvoke({
                "table_name": "slow",
                "sql_query": "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<100000000) SELECT sum(x) FROM c",
            }))
            self.assertFalse(result["success"])
            self.assertEqual(result["error"]["code"], "TRANSIENT_ERROR")
            self.assertTrue(json.loads(await sqlite.execute_sqlite.ainvoke({
                "table_name": "slow", "sql_query": "SELECT x FROM slow"}))["success"])
        finally:
            rt.ACTIVE_BUDGET.reset(token)

    async def test_invalid_sql_arguments_return_to_model_without_schema_repair(self):
        executor = self.executor()
        result = await recovery.repair_sql_failure(executor, name="execute_sqlite",
            args={"sql_query": 42}, outcome=rt.failure(rt.error_info("INVALID_ARGUMENTS", "sql_query must be str", "repair", "fix_arguments")),
            step_id="sql", react_round=1, repair_counts={})
        self.assertFalse(result["success"])
        self.assertEqual(self.budget.counts["tool_executions"], 0)

    async def test_repair_limit_zero_prevents_extra_execution(self):
        budget = rt.InferenceBudget(rt.NumericalRetryPolicy(max_repairs_per_step=0))
        executor = self.executor(budget=budget)
        result = await recovery.repair_sql_failure(executor, name="execute_sqlite",
            args={"sql_query": "SELECT bad FROM x"}, outcome=rt.failure("no such column: bad"),
            step_id="sql", react_round=1, repair_counts={})
        self.assertFalse(result["success"])
        self.assertEqual(budget.counts["tool_executions"], 0)

    async def test_mysql_original_exception_and_identifier_escaping(self):
        recorded = []
        class DB:
            def execute_sql(self, query, **kwargs):
                recorded.append((query, kwargs))
                if query.startswith("SELECT"):
                    raise RuntimeError("Unknown column 'GDP'")
                return ["Field"], [("value", "double")]
            def close(self):
                pass
        with patch.object(sql, "QueryExecutor", DB):
            failed = json.loads(await sql.execute_sql.ainvoke({"sql_query": "SELECT GDP FROM t"}))
            schema = json.loads(await sql.get_table_info.ainvoke({"table_name": "a`b"}))
        self.assertEqual(failed["error"]["code"], "COLUMN_NOT_FOUND")
        self.assertEqual(recorded[0][1], {"raise_errors": True})
        self.assertEqual(recorded[1][0], "SHOW COLUMNS FROM `a``b`")
        self.assertEqual(schema["columns"][0]["name"], "value")

    async def test_validated_node_and_evidence(self):
        model = FakeModel([AIMessage(content="比较12月值", tool_calls=[call()]),
                           AIMessage(content="合肥74%不高于武汉76%。"), verdict()])
        result = await self.run_node(model)
        self.assertEqual(result["numerical_status"], "validated")
        self.assertEqual(len(result["numerical_evidence"]), 1)
        self.assertNotIn("execute_sql", model.bound_names)
        self.assertEqual(result["numerical_retry_stats"]["model_executions"], 3)
        self.assertIs(rt.ACTIVE_BUDGET.get(), self.budget)

    async def test_langgraph_sql_repair_shares_runtime_and_model_budget(self):
        model = FakeModel([
            AIMessage(content="建表", tool_calls=[call("create_table_from_markdown", {
                "markdown_table": "| 指标 | 值 |\n| --- | --- |\n| 12月 | 74 |", "table_name": "humidity"}, "build")]),
            AIMessage(content="查询", tool_calls=[call("execute_sqlite", {
                "sql_query": "SELECT missing FROM humidity", "table_name": "humidity"}, "query")]),
            AIMessage(content='SELECT "值" FROM "humidity"'),
            AIMessage(content="12月湿度为74%。"), verdict(),
        ])
        builder = StateGraph(node.State, context_schema=node.Context)
        builder.add_node("numerical_node", node.numerical_node)
        builder.add_edge(START, "numerical_node")
        builder.add_edge("numerical_node", END)
        with patch.object(node, "load_chat_model", return_value=model), patch.object(sqlite, "load_chat_model", return_value=model):
            result = await builder.compile().ainvoke({"question": "12月湿度是多少？", "table_source": "meilisearch"},
                context=node.Context(model="test/model", numerical_retry_policy={"base_delay_seconds": 0}))
        self.assertEqual(result["numerical_status"], "validated")
        self.assertEqual(result["numerical_retry_stats"]["model_executions"], 5)
        self.assertEqual(result["numerical_retry_stats"]["tool_executions"], 6)
        self.assertEqual(result["numerical_retry_stats"]["sql_repairs"], 1)
        self.assertEqual(sqlite._temp_manager._tables, {})

    async def test_wrong_month_validation_triggers_repair(self):
        model = FakeModel([AIMessage(content="使用年度平均82和81比较"), verdict(False),
            AIMessage(content="改用12月", tool_calls=[call()]),
            AIMessage(content="合肥12月74%不高于武汉76%。"), verdict()])
        result = await self.run_node(model)
        self.assertEqual(result["numerical_status"], "validated")
        self.assertEqual(result["numerical_retry_stats"]["validation_repairs"], 1)
        self.assertEqual(len(result["numerical_validation"]), 2)
        self.assertIn("TIME_GRAIN_MISMATCH", model.calls[2][-1].content)

    async def test_failed_validation_returns_partial_not_unchecked_candidate(self):
        model = FakeModel([AIMessage(content="错误结论"), verdict(False)])
        result = await self.run_node(model, max_validation_repairs=0)
        self.assertEqual(result["numerical_status"], "partial")
        self.assertNotIn("错误结论", result["final_answer"])
        self.assertIn("TIME_GRAIN_MISMATCH", result["final_answer"])

    async def test_malformed_validation_fails_closed(self):
        result = await node.validate_numerical_answer(FakeModel([AIMessage(content='{"passed": "true", "issues": []}')]),
            question="q", docs="", tables="", evidence=[], answer="answer")
        self.assertFalse(result["passed"])
        self.assertEqual(result["issues"][0]["code"], "INVALID_VALIDATION_RESULT")

    async def test_empty_answer_does_not_call_validator(self):
        model = FakeModel([])
        result = await node.validate_numerical_answer(model, question="q", docs="", tables="", evidence=[], answer="")
        self.assertFalse(result["passed"])
        self.assertEqual(len(model.calls), 0)

    async def test_budget_exhaustion_completes_all_tool_messages(self):
        model = FakeModel([AIMessage(content="", tool_calls=[call(id="one"), call(id="two"), call(id="three")])])
        result = await self.run_node(model, max_tool_executions=1)
        self.assertEqual(result["numerical_status"], "budget_exhausted")
        messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual([m.tool_call_id for m in messages], ["one", "two", "three"])
        self.assertEqual(len(result["numerical_evidence"]), 1)
        self.assertIn("中间结果", result["final_answer"])

    async def test_model_budget_includes_validation(self):
        result = await self.run_node(FakeModel([AIMessage(content="候选答案")]), max_model_executions=1)
        self.assertEqual(result["numerical_status"], "budget_exhausted")
        self.assertNotEqual(result["final_answer"], "候选答案")

    async def test_deadline_exhaustion(self):
        result = await self.run_node(FakeModel([]), max_elapsed_seconds=0)
        self.assertEqual(result["numerical_status"], "budget_exhausted")

    async def test_max_rounds_keeps_intermediate_results(self):
        result = await self.run_node(FakeModel([AIMessage(content="", tool_calls=[call()])]), max_react_rounds=1)
        self.assertEqual(result["numerical_status"], "partial")
        self.assertIn("calculate", result["final_answer"])

    async def test_sqlite_sessions_are_isolated_and_closed(self):
        managers = []
        @sqlite.isolated_temp_tables
        async def session():
            managers.append(sqlite._get_temp_manager())
            result = json.loads(await sqlite.create_table_from_markdown.ainvoke({
                "markdown_table": "| x |\n| --- |\n| 1 |", "table_name": "same"}))
            await asyncio.sleep(0)
            listing = json.loads(await sqlite.get_temp_table_info.ainvoke({}))
            self.assertEqual(listing["tables"], ["same"])
            return result["table_name"]
        self.assertEqual(await asyncio.gather(session(), session()), ["same", "same"])
        self.assertTrue(all(not manager._tables for manager in managers))

    def test_policy_rejects_invalid_limits(self):
        for policy in ({"max_react_rounds": 0}, {"max_tool_executions": 1.5},
                       {"model_timeout_seconds": float("nan")}, {"max_model_attempts": True}):
            with self.assertRaises(ValueError):
                rt.NumericalRetryPolicy(**policy)


if __name__ == "__main__":
    unittest.main()
