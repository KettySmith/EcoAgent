"""Test batch answer saving without invoking real models or retrieval services."""

import asyncio
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("economy_eval_script", ROOT / "eval/economy_eval.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class BatchAnswerTests(unittest.IsolatedAsyncioTestCase):
    def test_default_dataset_has_twenty_questions_and_limit_works(self):
        self.assertEqual(len(evaluation.load_cases(evaluation.DEFAULT_INPUT)), 20)
        self.assertEqual(len(evaluation.load_cases(evaluation.DEFAULT_INPUT, 2)), 2)

    def test_rejects_invalid_question(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.json'
            path.write_text('{"cases":[{"question":"  "}]}')
            with self.assertRaises(ValueError):
                evaluation.load_cases(path)

    async def test_only_questions_enter_graph_and_each_answer_is_saved_immediately(self):
        cases = evaluation.load_cases(evaluation.DEFAULT_INPUT)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'nested/results.json'
            class Graph:
                def __init__(self):
                    self.calls = []
                async def ainvoke(self, state, *, context):
                    current = json.loads(output.read_text())
                    self_test.assertEqual(current['completed'], len(self.calls))
                    self_test.assertEqual(set(state), {'question', 'messages'})
                    self_test.assertEqual(state['messages'][0].content, state['question'])
                    self.calls.append(state)
                    return {'final_answer': f"第{len(self.calls)}题回答", 'answer_status':'validated',
                            'reasoning_result': {'source':'numerical'}, 'inference_run_id':'run-id'}
            self_test = self
            graph = Graph()
            result = await evaluation.run_questions(cases, graph, SimpleNamespace(model='test/model'),
                output=output, input_path=evaluation.DEFAULT_INPUT)
            saved = json.loads(output.read_text())
            self.assertEqual(saved, result)
            self.assertEqual(saved['answered'], 20)
            self.assertEqual(saved['errors'], 0)
            self.assertEqual(saved['run_status'], 'finished')
            self.assertEqual(saved['results'][-1]['final_answer'], '第20题回答')
            self.assertEqual(saved['results'][0]['inference_run_id'], 'run-id')
            self.assertEqual(list(output.parent.glob('*.tmp')), [])

    async def test_error_does_not_stop_later_questions_and_partial_reply_is_preserved(self):
        class Graph:
            count = 0
            async def ainvoke(self, state, *, context):
                self.count += 1
                if self.count == 1:
                    raise ConnectionError('offline')
                return {'final_answer':'现有资料还不足以确认。','answer_status':'partial'}
        with tempfile.TemporaryDirectory() as directory:
            result = await evaluation.run_questions([{'question':'q1'},{'question':'q2'}], Graph(),
                SimpleNamespace(model='test/model'), output=Path(directory)/'out.json',
                input_path=evaluation.DEFAULT_INPUT)
        self.assertEqual(result['errors'], 1)
        self.assertEqual(result['answered'], 1)
        self.assertEqual(result['results'][0]['error']['type'], 'ConnectionError')
        self.assertEqual(result['results'][1]['final_answer'], '现有资料还不足以确认。')
        self.assertEqual(result['results'][1]['answer_status'], 'partial')

    async def test_timeout_and_missing_final_answer_are_recorded(self):
        class Graph:
            count = 0
            async def ainvoke(self, state, *, context):
                self.count += 1
                if self.count == 1:
                    await asyncio.sleep(10)
                return {'final_answer':''}
        with tempfile.TemporaryDirectory() as directory:
            result = await evaluation.run_questions([{'question':'q1'},{'question':'q2'}], Graph(),
                SimpleNamespace(model='test/model'), output=Path(directory)/'out.json',
                input_path=evaluation.DEFAULT_INPUT, timeout=.01)
        self.assertEqual(result['completed'], 2)
        self.assertEqual(result['errors'], 2)
        self.assertEqual(result['results'][0]['error']['type'], 'TimeoutError')
        self.assertEqual(result['results'][1]['error']['type'], 'ValueError')

    async def test_cancellation_preserves_previously_completed_answers(self):
        class Graph:
            count = 0
            async def ainvoke(self, state, *, context):
                self.count += 1
                if self.count == 2:
                    raise asyncio.CancelledError()
                return {'final_answer':'已完成的回答'}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'out.json'
            with self.assertRaises(asyncio.CancelledError):
                await evaluation.run_questions([{'question':'q1'},{'question':'q2'}], Graph(),
                    SimpleNamespace(model='test/model'), output=output, input_path=evaluation.DEFAULT_INPUT)
            saved = json.loads(output.read_text())
        self.assertEqual(saved['completed'], 1)
        self.assertEqual(saved['results'][0]['final_answer'], '已完成的回答')
        self.assertEqual(saved['run_status'], 'running')


if __name__ == '__main__':
    unittest.main()
