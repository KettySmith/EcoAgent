"""Bound numerical inference, normalize failures and audit every execution."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import random
import time
from contextvars import ContextVar
from dataclasses import dataclass, fields
from functools import wraps
from typing import Any
from uuid import uuid4

from eco_agent.inference_logging import invoke_logged_model, record_inference_event


def dumps(value: Any) -> str:
    """Serialize stable call signatures and tool messages."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def error_info(code: str, message: str, mode: str, action: str) -> dict:
    """Build the common error contract."""
    return {"code": code, "message": message, "retry_mode": mode, "repair_action": action}


def classify_error(error: Any) -> dict:
    """Prefer explicit error codes, with legacy text classification as fallback."""
    if isinstance(error, dict) and {"code", "message", "retry_mode"} <= error.keys():
        if error["retry_mode"] in {"transient", "repair", "stop"}:
            return {**error, "repair_action": error.get("repair_action", "change_plan")}
    text = str(error) or type(error).__name__
    lowered = f"{type(error).__name__}: {text}".lower()
    if isinstance(error, (TimeoutError, ConnectionError)) or getattr(error, "status_code", None) in {408, 429, 500, 502, 503, 504}:
        return error_info("TRANSIENT_ERROR", text, "transient", "wait")
    # Specific database errors must precede the generic SQL fallback.
    rules = [
        (("禁止", "forbidden", "not allowed"), "SQL_FORBIDDEN", "stop", "safe_query"),
        (("timeout", "timed out", "429", "rate limit", "connection reset", "connection refused", "connectionerror", "connection error", "can't connect", "lost connection", "server has gone away", "deadlock found", "temporarily unavailable", "database is locked", "连接失败", "服务暂时不可用"), "TRANSIENT_ERROR", "transient", "wait"),
        (("no such table", "unknown table", "doesn't exist", "表名", "不存在"), "TABLE_NOT_FOUND", "repair", "inspect_tables"),
        (("no such column", "unknown column", "列名"), "COLUMN_NOT_FOUND", "repair", "inspect_schema"),
        (("syntax", "sql", "语法"), "SQL_SYNTAX_ERROR", "repair", "regenerate_sql"),
        (("validation", "argument", "参数", "expression", "unsupported", "zero", "除数", "解析"), "INVALID_ARGUMENTS", "repair", "fix_arguments"),
    ]
    for words, code, mode, action in rules:
        if any(word in lowered for word in words):
            return error_info(code, text, mode, action)
    return error_info("TOOL_ERROR", text, "repair", "change_plan")


def failure(error: Any) -> dict:
    """Return a structured failure with legacy recovery hints."""
    info = classify_error(error)
    return {
        "success": False,
        "error": info,
        "error_type": info["code"],
        "retryable": info["retry_mode"] != "stop",
        "retry_strategy": info["repair_action"],
    }


def parse_result(result: Any) -> tuple[bool, Any, str]:
    """Accept JSON results and plain SQL strings without confusing false with failure."""
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except (ValueError, TypeError):
            return True, result, result
    else:
        parsed = result
    if isinstance(parsed, dict) and parsed.get("success") is False:
        parsed = {**parsed, **failure(parsed.get("error", "工具未提供错误信息"))}
        return False, parsed, dumps(parsed)
    return True, parsed, dumps(parsed)


def structured_result(function):
    """Normalize tool failures at the source while preserving LangChain schemas."""
    def normalize(value):
        success, _, content = parse_result(value)
        return value if success else content

    if inspect.iscoroutinefunction(function):
        @wraps(function)
        async def async_wrapped(*args, **kwargs):
            try:
                return normalize(await function(*args, **kwargs))
            except BudgetExceeded:
                raise
            except ModelInvocationFailed as error:
                return dumps(failure(error.info))
            except Exception as error:
                return dumps(failure(error))
        return async_wrapped

    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return normalize(function(*args, **kwargs))
        except Exception as error:
            return dumps(failure(error))
    return wrapped


@dataclass(frozen=True)
class NumericalRetryPolicy:
    """Configure limits per numerical invocation (nested SQL models included)."""

    max_react_rounds: int = 10
    max_model_attempts: int = 3
    max_transient_tool_attempts: int = 3
    max_repairs_per_step: int = 2
    max_validation_repairs: int = 2
    max_tool_failures: int = 3
    max_tool_executions: int = 20
    max_model_executions: int = 30
    max_elapsed_seconds: float = 120
    model_timeout_seconds: float = 45
    tool_timeout_seconds: float = 30
    base_delay_seconds: float = 0.5

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{field.name} 必须是数值")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} 必须是有限非负数")
            if field.name.startswith("max_") and field.name not in {"max_elapsed_seconds", "max_repairs_per_step", "max_validation_repairs"} and value < 1:
                raise ValueError(f"{field.name} 必须大于零")
            if field.type == "int" and not isinstance(value, int):
                raise ValueError(f"{field.name} 必须是整数")
            if "timeout" in field.name and value <= 0:
                raise ValueError(f"{field.name} 必须大于零")


class BudgetExceeded(RuntimeError):
    """Signal a terminal shared-budget limit, never an automatically retryable error."""


class ModelInvocationFailed(RuntimeError):
    """Prevent tool retries from multiplying an exhausted nested model retry loop."""

    def __init__(self, original: Exception):
        super().__init__(f"{type(original).__name__}: {original}")
        self.info = error_info("MODEL_CALL_FAILED", str(self), "stop", "change_plan")


ACTIVE_BUDGET: ContextVar[Any] = ContextVar("numerical_budget", default=None)


class InferenceBudget:
    """Share deadline, model limits, counters and audit records across nested calls."""

    def __init__(self, policy: NumericalRetryPolicy):
        self.policy = policy
        self.started = time.monotonic()
        self.trace: list[dict] = []
        self.counts = {"model_executions": 0, "model_retries": 0, "tool_executions": 0,
                       "tool_retries": 0, "tool_failures": 0, "sql_repairs": 0,
                       "validation_repairs": 0}

    def remaining(self) -> float:
        remaining = self.policy.max_elapsed_seconds - (time.monotonic() - self.started)
        if remaining <= 0:
            raise BudgetExceeded("数值推理总时间预算已耗尽")
        return remaining

    def consume(self, kind: str):
        self.remaining()
        key = f"{kind}_executions"
        if self.counts[key] >= getattr(self.policy, f"max_{key}"):
            raise BudgetExceeded(f"{kind} 总执行次数预算已耗尽")
        self.counts[key] += 1

    async def backoff(self, attempt: int, error: Any = None):
        delay = self.policy.base_delay_seconds * 2 ** (attempt - 1)
        delay *= random.uniform(0.8, 1.2)
        headers = getattr(getattr(error, "response", None), "headers", {}) or {}
        try:
            delay = max(delay, float(headers.get("retry-after", 0)))
        except (ValueError, TypeError):
            pass
        if delay >= self.remaining():
            raise BudgetExceeded("剩余时间不足以完成退避等待")
        await asyncio.sleep(delay)


async def invoke_model(model: Any, messages: Any, *, purpose: str = "reasoning") -> Any:
    """Apply the same timeout and transient retry policy to every model call."""
    budget = ACTIVE_BUDGET.get() or InferenceBudget(NumericalRetryPolicy())
    for attempt in range(1, budget.policy.max_model_attempts + 1):
        budget.consume("model")
        started = time.monotonic()
        error = None
        try:
            async with asyncio.timeout(min(budget.remaining(), budget.policy.model_timeout_seconds)):
                response = await invoke_logged_model(model, messages, purpose=purpose, attempt=attempt)
            budget.trace.append({"event": "model_attempt", "purpose": purpose, "attempt": attempt,
                                 "success": True, "duration_ms": round((time.monotonic() - started) * 1000, 3)})
            return response
        except BudgetExceeded:
            raise
        except Exception as exception:
            error = exception
            info = classify_error(error)
            budget.trace.append({"event": "model_attempt", "purpose": purpose, "attempt": attempt,
                                 "success": False, "error": info,
                                 "duration_ms": round((time.monotonic() - started) * 1000, 3)})
        if info["retry_mode"] != "transient" or attempt == budget.policy.max_model_attempts:
            raise ModelInvocationFailed(error) from error
        budget.counts["model_retries"] += 1
        await budget.backoff(attempt, error)


class ToolExecutor:
    """Enforce tool access, no-repeat rules and budgets outside model instructions."""

    def __init__(self, tools: dict, budget: InferenceBudget, question: str = ""):
        self.tools = tools
        self.budget = budget
        self.question = question
        self.blocked: set[str] = set()
        self.failures: dict[str, int] = {}
        self.evidence: list[dict] = []
        self.schema_revision = 0

    async def run(self, name: str, args: dict, *, step_id: str, react_round: int, phase: str = "tool") -> dict:
        common = {"execution_id": uuid4().hex, "tool": name, "args": args,
                  "step_id": step_id, "round": react_round, "phase": phase}
        signature = f"{name}:{dumps(args)}"
        if name == "execute_sqlite":
            # Building a missing table changes the prerequisites of identical SQL.
            signature += f":schema-{self.schema_revision}"
        blocked = None
        if name not in self.tools:
            blocked = error_info("TOOL_NOT_ALLOWED", f"当前数据源不允许工具 {name}", "stop", "choose_allowed_tool")
        elif signature in self.blocked:
            blocked = error_info("REPEATED_FAILED_CALL", "相同参数已失败，必须修改参数", "stop", "fix_arguments")
        elif self.failures.get(name, 0) >= self.budget.policy.max_tool_failures:
            blocked = error_info("TOOL_CIRCUIT_OPEN", "工具累计失败达到上限", "stop", "change_plan")
        if blocked:
            result = failure(blocked)
            self.budget.trace.append({"event": "tool_blocked", "tool": name, "args": args,
                                     "step_id": step_id, "round": react_round, "phase": phase, **result})
            record_inference_event("tool_call_blocked", **common, **result)
            return result

        for attempt in range(1, self.budget.policy.max_transient_tool_attempts + 1):
            self.budget.consume("tool")
            started = time.monotonic()
            record_inference_event("tool_call_start", **common, attempt=attempt)
            try:
                async with asyncio.timeout(min(self.budget.remaining(), self.budget.policy.tool_timeout_seconds)):
                    raw = await self.tools[name].ainvoke(args)
                success, parsed, _ = parse_result(raw)
                result = {"success": True, "result": parsed} if success else parsed
            except (BudgetExceeded, asyncio.CancelledError) as error:
                record_inference_event(
                    "tool_call_error", **common, attempt=attempt,
                    status="cancelled" if isinstance(error, asyncio.CancelledError) else "error",
                    error_type=type(error).__name__, error=str(error),
                    duration_ms=round((time.monotonic() - started) * 1000, 3),
                )
                raise
            except Exception as error:
                result = failure(error)
            self.budget.trace.append({"event": "tool_attempt", "tool": name, "args": args,
                                     "step_id": step_id, "round": react_round, "phase": phase,
                                     "attempt": attempt, **result,
                                     "duration_ms": round((time.monotonic() - started) * 1000, 3)})
            record_inference_event("tool_call_end", **common, attempt=attempt, **result,
                                   duration_ms=self.budget.trace[-1]["duration_ms"])
            if result["success"]:
                if name == "create_table_from_markdown":
                    self.schema_revision += 1
                self.evidence.append({"step_id": step_id, "tool": name, "args": args, "result": parsed})
                return result
            if result["error"]["retry_mode"] != "transient" or attempt == self.budget.policy.max_transient_tool_attempts:
                self.failures[name] = self.failures.get(name, 0) + 1
                self.budget.counts["tool_failures"] += 1
                self.blocked.add(signature)
                return result
            self.budget.counts["tool_retries"] += 1
            await self.budget.backoff(attempt)
        raise AssertionError("工具执行循环未返回结果")
