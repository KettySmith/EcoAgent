"""Check economic tool registration and real execution without external services."""

import ast
import importlib
import json
import os
import re
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Import NumPy before patch.dict snapshots sys.modules; its C extensions cannot be reloaded.
import numpy as np

from langchain_core.tools import BaseTool
from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

ROOT = Path(__file__).resolve().parents[2]
_package = types.ModuleType("eco_agent")
_package.__path__ = [str(ROOT / "src/eco_agent")]
with patch.dict(sys.modules, {"eco_agent": _package}):
    tools = importlib.import_module("eco_agent.tools")
    economy = importlib.import_module("eco_agent.tools.economy_tools")
    numerical = importlib.import_module("eco_agent.nodes.numerical_node")
    rt = importlib.import_module("eco_agent.numerical_runtime")
    _modules = {k: v for k, v in sys.modules.items() if k == "eco_agent" or k.startswith("eco_agent.")}


class EconomyToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.modules = patch.dict(sys.modules, _modules)
        self.modules.start()
        self.env = patch.dict(os.environ, {"ECO_AGENT_LOG_ENABLED": "false"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.modules.stop()

    def executor(self):
        budget = rt.InferenceBudget(rt.NumericalRetryPolicy(base_delay_seconds=0))
        return rt.ToolExecutor(numerical._allowed_tools(""), budget)

    def test_all_decorated_tools_registered_once_and_have_valid_schemas(self):
        source = ast.parse((ROOT / 'src/eco_agent/tools/economy_tools.py').read_text())
        declared = {n.name for n in source.body if isinstance(n, ast.FunctionDef) and
                    any(isinstance(d, ast.Name) and d.id == 'tool' for d in n.decorator_list)}
        registered = {t.name for t in tools.ECONOMY_TOOLS}
        self.assertEqual(registered, declared)
        self.assertEqual(len(tools.ECONOMY_TOOLS), 50)
        all_names = [t.name for t in tools.TOOLS]
        self.assertEqual(len(all_names), len(set(all_names)))
        self.assertTrue(registered <= set(all_names))
        for tool in tools.ECONOMY_TOOLS:
            self.assertIsInstance(tool, BaseTool)
            schema = convert_to_openai_tool(tool)
            self.assertEqual(schema['function']['name'], tool.name)
            self.assertNotIn('args', schema['function']['parameters']['properties'])

    def test_economy_tools_allowed_for_all_sources_without_widening_sql_access(self):
        names = {t.name for t in tools.ECONOMY_TOOLS}
        for source in ('', 'meilisearch', 'sql_table'):
            self.assertTrue(names <= numerical._allowed_tools(source).keys())
        self.assertNotIn('execute_sql', numerical._allowed_tools(''))
        self.assertNotIn('execute_sqlite', numerical._allowed_tools(''))
        self.assertNotIn('execute_sql', numerical._allowed_tools('meilisearch'))
        self.assertNotIn('execute_sqlite', numerical._allowed_tools('sql_table'))

    async def test_twenty_cases_execute_real_tools_and_match_reference_values(self):
        cases = json.loads((ROOT / 'tests/data/economy_tool_cases.json').read_text())['cases']
        self.assertEqual(len(cases), 20)
        for case in cases:
            with self.subTest(case=case['id']):
                call = case['expected_tool_calls'][0]
                executor = self.executor()
                outcome = await executor.run(call['name'], call['args'], step_id=case['id'], react_round=1)
                self.assertTrue(outcome['success'], outcome)
                self.assertEqual(executor.evidence[0]['tool'], call['name'])
                self.assertEqual(executor.budget.trace[-1]['success'], True)
                actual = [float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?', outcome['result'])]
                for metric in case['expected_metrics'].values():
                    self.assertTrue(any(abs(x - metric['value']) <= metric['absolute_tolerance'] + 1e-10
                                        for x in actual), (case['id'], metric, outcome))

    async def test_economy_errors_follow_existing_failure_and_repeat_blocking_protocol(self):
        executor = self.executor()
        args = {'gdp_current': 100, 'gdp_previous': 0}
        first = await executor.run('gdp_growth_calc', args, step_id='bad', react_round=1)
        self.assertFalse(first['success'])
        self.assertIn('retry_mode', first['error'])
        repeated = await executor.run('gdp_growth_calc', args, step_id='bad2', react_round=2)
        self.assertEqual(repeated['error']['code'], 'REPEATED_FAILED_CALL')
        fixed = await executor.run('gdp_growth_calc', {'gdp_current':108,'gdp_previous':100}, step_id='fixed', react_round=3)
        self.assertTrue(fixed['success'])

    async def test_legacy_error_strings_are_not_counted_as_successful_results(self):
        executor = self.executor()
        bad = [
            ('time_value_calculator', {'calculation_type':'bad','principal':100,'rate':.1,'periods':1}),
            ('bond_pricing', {'coupon':10,'face_value':100,'periods':3,'discount_rates':'0.05,0.06'}),
            ('gordon_growth_model', {'required_return':.05,'growth_rate':.1,'d1':1}),
        ]
        for name, args in bad:
            outcome = await executor.run(name, args, step_id=name, react_round=1)
            self.assertFalse(outcome['success'], outcome)
        self.assertEqual(executor.evidence, [])

    async def test_numerical_node_binds_executes_and_records_economic_tool(self):
        class Model:
            def __init__(self):
                self.names = []
                self.responses = iter([
                    AIMessage(content='', tool_calls=[{'name':'gdp_growth_calc',
                        'args':{'gdp_current':10800,'gdp_previous':10000}, 'id':'gdp'}]),
                    AIMessage(content='GDP增长率为8%。'),
                    AIMessage(content='{"passed":true,"issues":[]}'),
                ])
            def bind_tools(self, bound):
                self.names = [t.name for t in bound]
                return self
            async def ainvoke(self, messages):
                return next(self.responses)
        model = Model()
        runtime = SimpleNamespace(context=SimpleNamespace(model='test/model', numerical_retry_policy={'base_delay_seconds':0}))
        with patch.object(numerical, 'load_chat_model', return_value=model):
            result = await numerical.numerical_node({'question':'上年GDP10000亿元，本年10800亿元，增长率多少？'}, runtime)
        self.assertIn('gdp_growth_calc', model.names)
        self.assertEqual(result['numerical_status'], 'validated')
        self.assertEqual(result['numerical_evidence'][0]['tool'], 'gdp_growth_calc')
        self.assertIn('8.00%', result['numerical_evidence'][0]['result'])
        self.assertTrue(any(r.get('tool') == 'gdp_growth_calc' and r.get('success')
                            for r in result['tool_trace']))


if __name__ == '__main__':
    unittest.main()
