"""Exercise inference logging without model, database or retrieval services."""

import asyncio
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from contextvars import copy_context
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Loading the module directly avoids eco_agent.__init__ starting RAG services.
_MODULE_PATH = Path(__file__).resolve().parents[2] / "src/eco_agent/inference_logging.py"
_SPEC = importlib.util.spec_from_file_location("inference_logging", _MODULE_PATH)
inference_logging = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(inference_logging)


class Message:
    def model_dump(self, *, mode):
        return {"type": "ai", "content": "湿度更高", "tool_calls": []}


class InferenceLoggingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {
            "ECO_AGENT_LOG_DIR": self.directory.name,
            "ECO_AGENT_LOG_ENABLED": "true",
        })
        self.env.start()
        self.runtime = SimpleNamespace(context=SimpleNamespace(model="test/model"))

    def tearDown(self):
        for logger in inference_logging._LOGGERS.values():
            for handler in logger.handlers:
                handler.close()
        inference_logging._LOGGERS.clear()
        self.env.stop()
        self.directory.cleanup()

    def records(self):
        files = list(Path(self.directory.name).glob("*.jsonl"))
        self.assertEqual(len(files), 1)
        return [json.loads(line) for line in files[0].read_text().splitlines()]

    async def test_outputs_and_correlation(self):
        @inference_logging.log_inference
        async def retrieve(state, runtime):
            return {"retrieved_tables": "中文表格"}

        @inference_logging.log_inference
        async def answer(state, runtime):
            return {
                "messages": [Message()],
                "tool_trace": [{"tool": "execute_sql", "args": {"sql": "SELECT 1"}}],
                "final_answer": "湿度更高",
            }

        state = {"question": "合肥湿度是否更高？"}
        state.update(await retrieve(state, self.runtime))
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])
        result = await answer(state, self.runtime)
        records = self.records()
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["event"], "inference_end")
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["final_answer"], "湿度更高")
        self.assertEqual(record["run_id"], result["inference_run_id"])
        self.assertEqual(result["inference_log"], {})
        events = record["events"]
        self.assertEqual([r["event"] for r in events], [
            "node_start", "node_end", "node_start", "node_end"
        ])
        self.assertEqual({r["run_id"] for r in events}, {record["run_id"]})
        self.assertEqual(events[1]["output"]["retrieved_tables"], "中文表格")
        self.assertEqual(events[-1]["output"]["messages"][0]["content"], "湿度更高")
        self.assertEqual(events[-1]["output"]["tool_trace"][0]["tool"], "execute_sql")
        self.assertGreaterEqual(record["duration_ms"], 0)

    async def test_model_calls_capture_inputs_responses_metadata_and_summary(self):
        class Model:
            async def ainvoke(self, messages):
                return Message()

        @inference_logging.log_inference(terminal=False)
        async def numerical_node(state, runtime):
            messages = [{"role": "user", "content": "original input"}]
            await inference_logging.invoke_logged_model(Model(), messages, purpose="reasoning", attempt=2)
            messages[0]["content"] = "mutated later"
            return {"final_answer": "branch answer", "reasoning_result": {
                "source": "numerical", "status": "validated", "answer": "branch answer"},
                "numerical_status": "validated", "numerical_retry_stats": {"model_retries": 1},
                "numerical_validation": [{"passed": True, "issues": []}], "numerical_evidence": []}

        @inference_logging.log_inference
        async def answer_node(state, runtime):
            return {"final_answer": "customer reply", "answer_status": "validated", "answer_origin": "polished",
                    "answer_draft": "branch answer", "answer_basis": "branch answer",
                    "answer_polish": {"status": "applied", "model_calls": 2}}

        state = {"question": "test"}
        state.update(await numerical_node(state, self.runtime))
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])
        state.update(await answer_node(state, self.runtime))
        record = self.records()[0]
        self.assertEqual(record["schema_version"], 2)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["reasoning_source"], "numerical")
        self.assertEqual(record["reasoning_status"], "validated")
        self.assertEqual(record["answer_status"], "validated")
        self.assertEqual(record["answer_origin"], "polished")
        self.assertEqual(record["final_answer_node"], "answer_node")
        self.assertEqual(record["final_answer"], "customer reply")
        self.assertEqual(record["reasoning_result"]["answer"], "branch answer")
        self.assertEqual(record["node_sequence"], ["numerical_node", "answer_node"])
        self.assertEqual(record["model_calls"], {"started": 1, "succeeded": 1, "failed": 0, "cancelled": 0,
                                                "by_purpose": {"reasoning": 1}})
        start = next(event for event in record["events"] if event["event"] == "model_call_start")
        end = next(event for event in record["events"] if event["event"] == "model_call_end")
        self.assertEqual(start["input"][0]["content"], "original input")
        self.assertEqual(start["attempt"], 2)
        self.assertEqual(start["call_id"], end["call_id"])
        self.assertEqual(start["node"], "numerical_node")
        self.assertEqual(end["response"]["content"], "湿度更高")
        self.assertGreaterEqual(end["duration_ms"], 0)

    async def test_caught_model_failure_still_finishes_with_explicit_answer_status(self):
        class Model:
            async def ainvoke(self, messages):
                raise TimeoutError("provider timeout")

        @inference_logging.log_inference
        async def answer_node(state, runtime):
            try:
                await inference_logging.invoke_logged_model(Model(), "input", purpose="answer_polish")
            except TimeoutError:
                inference_logging.record_inference_event("answer_polish_decision", status="fallback", reason="timeout")
            return {"final_answer": "目前无法确认答案", "answer_status": "partial", "answer_origin": "customer_fallback"}

        await answer_node({"question": "test"}, self.runtime)
        record = self.records()[0]
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["answer_status"], "partial")
        self.assertEqual(record["answer_origin"], "customer_fallback")
        self.assertEqual(record["model_calls"]["failed"], 1)
        error = next(event for event in record["events"] if event["event"] == "model_call_error")
        self.assertEqual(error["error_type"], "TimeoutError")
        self.assertEqual(error["error"], "provider timeout")

    async def test_model_cancellation_records_attempt_and_node_cancellation(self):
        class Model:
            async def ainvoke(self, messages):
                raise asyncio.CancelledError()

        @inference_logging.log_inference
        async def answer_node(state, runtime):
            await inference_logging.invoke_logged_model(Model(), [], purpose="answer_fidelity")

        with self.assertRaises(asyncio.CancelledError):
            await answer_node({"question": "test"}, self.runtime)
        record = self.records()[0]
        self.assertEqual(record["status"], "cancelled")
        self.assertEqual(record["model_calls"]["cancelled"], 1)
        self.assertIsNone(record["final_answer_node"])
        self.assertIsNone(inference_logging._NODE_EVENTS.get())

    async def test_concurrent_model_records_stay_with_their_run(self):
        class Model:
            async def ainvoke(self, messages):
                await asyncio.sleep(0)
                return messages

        @inference_logging.log_inference
        async def answer_node(state, runtime):
            result = await inference_logging.invoke_logged_model(Model(), state["question"], purpose="answer_polish")
            return {"final_answer": result}

        await asyncio.gather(*(answer_node({"question": str(i)}, self.runtime) for i in range(8)))
        for record in self.records():
            call = next(event for event in record["events"] if event["event"] == "model_call_start")
            self.assertEqual(call["input"], record["question"])
            self.assertEqual(record["model_calls"]["started"], 1)
            self.assertEqual({event["run_id"] for event in record["events"]}, {record["run_id"]})

    async def test_disabling_logging_and_unserializable_values_do_not_change_model_results(self):
        class BadMessage:
            def model_dump(self, **kwargs):
                raise ValueError("cannot serialize")
        response = BadMessage()
        class Model:
            async def ainvoke(self, messages):
                return response
        @inference_logging.log_inference
        async def answer_node(state, runtime):
            actual = await inference_logging.invoke_logged_model(Model(), [response], purpose="test")
            self.assertIs(actual, response)
            return {"final_answer": "safe output"}

        with patch.dict(os.environ, {"ECO_AGENT_LOG_ENABLED": "false"}):
            self.assertEqual(await answer_node({}, self.runtime), {"final_answer": "safe output"})
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])
        await answer_node({}, self.runtime)
        record = self.records()[0]
        self.assertEqual(record["final_answer"], "safe output")
        event = next(event for event in record["events"] if event["event"] == "model_call_end")
        self.assertEqual(event["response"]["serialization_error"], "ValueError")

    async def test_summary_ignores_previous_checkpoint_branch(self):
        @inference_logging.log_inference(start=True)
        async def rag_node(state, runtime):
            return {"retrieved_docs": "new docs"}
        @inference_logging.log_inference
        async def fail(state, runtime):
            raise ValueError("routing failed")
        state = {"question": "new", "reasoning_result": {"source": "numerical", "status": "validated"},
                 "answer_status": "validated", "inference_log": {"events": [{"event": "node_end", "node": "old"}]}}
        state.update(await rag_node(state, self.runtime))
        with self.assertRaises(ValueError):
            await fail(state, self.runtime)
        record = self.records()[0]
        self.assertIsNone(record["reasoning_source"])
        self.assertIsNone(record["answer_status"])
        self.assertEqual(record["node_sequence"], ["rag_node", "fail"])

    async def test_exception_and_cancellation_are_logged_and_reraised(self):
        for error in (ValueError("推理失败"), asyncio.CancelledError()):
            @inference_logging.log_inference
            async def fail(state, runtime):
                raise error

            with self.assertRaises(type(error)):
                await fail({"question": "test"}, self.runtime)
            record = self.records()[-1]
            self.assertEqual(record["event"], "inference_end")
            self.assertEqual(record["status"], "cancelled" if isinstance(error, asyncio.CancelledError) else "error")
            self.assertEqual(record["events"][-1]["event"], "node_error")
            self.assertEqual(record["error_type"], type(error).__name__)
            self.assertIn(type(error).__name__, record["traceback"])

    async def test_failure_preserves_previous_nodes_and_fresh_entry_resets_history(self):
        @inference_logging.log_inference(start=True)
        async def retrieve(state, runtime):
            return {"retrieved_docs": "evidence"}

        @inference_logging.log_inference
        async def fail(state, runtime):
            raise ValueError("failed")

        state = {"question": "first"}
        state.update(await retrieve(state, self.runtime))
        previous_id = state["inference_run_id"]
        with self.assertRaises(ValueError):
            await fail(state, self.runtime)
        record = self.records()[0]
        self.assertEqual([event["node"] for event in record["events"]], [
            "retrieve", "retrieve", "fail", "fail"
        ])
        self.assertEqual(record["events"][1]["output"]["retrieved_docs"], "evidence")
        state.update(await retrieve(state, self.runtime))
        self.assertNotEqual(state["inference_run_id"], previous_id)
        self.assertEqual(len(state["inference_log"]["events"]), 2)

    async def test_concurrent_multinode_runs_remain_separate(self):
        @inference_logging.log_inference(start=True)
        async def retrieve(state, runtime):
            await asyncio.sleep(0)
            return {"retrieved_docs": state["question"]}

        @inference_logging.log_inference
        async def answer(state, runtime):
            await asyncio.sleep(0)
            return {"final_answer": state["retrieved_docs"]}

        async def run(question):
            state = {"question": question}
            state.update(await retrieve(state, self.runtime))
            return await answer(state, self.runtime)

        await asyncio.gather(*(run(str(i)) for i in range(10)))
        records = self.records()
        self.assertEqual(len(records), 10)
        self.assertEqual(len({record["run_id"] for record in records}), 10)
        for record in records:
            self.assertEqual(record["final_answer"], record["question"])
            self.assertEqual(len(record["events"]), 4)
            self.assertEqual({event["question"] for event in record["events"]}, {record["question"]})

    async def test_terminal_output_accumulates_across_nodes_and_stays_visible(self):
        @inference_logging.log_inference(start=True)
        async def retrieve(state, runtime):
            print("查询优化完成", flush=True)
            print("检索提示", file=sys.stderr)
            return {"retrieved_docs": "evidence"}

        @inference_logging.log_inference
        async def answer(state, runtime):
            print("最终答案：42")
            return {"final_answer": "42"}

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            state = {"question": "test"}
            state.update(await retrieve(state, self.runtime))
            await answer(state, self.runtime)
        self.assertEqual(stdout.getvalue(), "查询优化完成\n最终答案：42\n")
        self.assertEqual(stderr.getvalue(), "检索提示\n")
        self.assertEqual(self.records()[0]["terminal_output"], "查询优化完成\n检索提示\n最终答案：42\n")

    async def test_cli_capture_includes_prints_after_final_node_and_worker_output(self):
        @inference_logging.log_inference
        async def answer(state, runtime):
            print("node output")
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(copy_context().run, print, "worker output").result()
            return {"final_answer": "42"}

        @inference_logging.capture_terminal_output
        async def cli():
            print("启动模型")
            await answer({"question": "test"}, self.runtime)
            self.assertEqual(list(Path(self.directory.name).iterdir()), [])
            print("最终答案：42")

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            await cli()
            self.assertIs(sys.stdout, stdout)
        self.assertEqual(len(self.records()), 1)
        self.assertEqual(self.records()[0]["terminal_output"], stdout.getvalue())
        self.assertIn("最终答案：42\n", self.records()[0]["terminal_output"])
        self.assertIn("worker output\n", self.records()[0]["terminal_output"])

    async def test_concurrent_terminal_output_is_isolated(self):
        @inference_logging.log_inference(start=True)
        async def retrieve(state, runtime):
            print("start:" + state["question"])
            await asyncio.sleep(0)
            return {}

        @inference_logging.log_inference
        async def answer(state, runtime):
            await asyncio.sleep(0)
            print("end:" + state["question"])
            return {"final_answer": state["question"]}

        async def run(question):
            state = {"question": question}
            state.update(await retrieve(state, self.runtime))
            await answer(state, self.runtime)

        with redirect_stdout(io.StringIO()):
            await asyncio.gather(*(run(str(i)) for i in range(10)))
        for record in self.records():
            question = record["question"]
            self.assertEqual(record["terminal_output"], f"start:{question}\nend:{question}\n")

    async def test_error_output_is_saved_and_streams_are_restored(self):
        @inference_logging.log_inference
        async def fail(state, runtime):
            print("before failure")
            print("error detail", file=sys.stderr)
            raise ValueError("failed")

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            with self.assertRaises(ValueError):
                await fail({"question": "test"}, self.runtime)
            self.assertIs(sys.stdout, stdout)
            self.assertIs(sys.stderr, stderr)
        self.assertEqual(self.records()[0]["terminal_output"], "before failure\nerror detail\n")

    async def test_disabled_and_unwritable_destination_preserve_result(self):
        @inference_logging.log_inference
        async def answer(state, runtime):
            return {"final_answer": "answer"}

        with patch.dict(os.environ, {"ECO_AGENT_LOG_ENABLED": "false"}):
            result = await answer({}, self.runtime)
        self.assertEqual(result, {"final_answer": "answer"})
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

        with patch.object(inference_logging, "_get_logger", side_effect=OSError("disk full")):
            with self.assertLogs(inference_logging.__name__, level="WARNING"):
                result = await answer({}, self.runtime)
        self.assertEqual(result["final_answer"], "answer")

    async def test_concurrent_runs_and_rotation(self):
        @inference_logging.log_inference
        async def answer(state, runtime):
            return {"final_answer": state["question"]}

        results = await asyncio.gather(*(
            answer({"question": str(i)}, self.runtime) for i in range(10)
        ))
        self.assertEqual(len({r["inference_run_id"] for r in results}), 10)
        self.assertEqual(len(self.records()), 10)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i: inference_logging._record("parallel", index=i), range(20)))
        self.assertEqual(len(self.records()), 30)
        logger = inference_logging._get_logger()
        handler = logger.handlers[0]
        handler.maxBytes = 100
        inference_logging._record("rotation", content="中文" * 100)
        inference_logging._record("rotation", content="done")
        self.assertTrue(Path(handler.baseFilename + ".1").exists())
        self.assertEqual(self.records()[-1]["content"], "done")


if __name__ == "__main__":
    unittest.main()
