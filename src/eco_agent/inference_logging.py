"""Persist one complete inference per JSONL record, including all node events."""

import asyncio
import json
import logging
import os
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import wraps
from logging.handlers import RotatingFileHandler
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

_DEFAULT_LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
_LOG_TIMESTAMP = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
_LOGGERS: dict[Path, logging.Logger] = {}
_LOGGER_LOCK = threading.Lock()


_OUTPUT: ContextVar[list[str] | None] = ContextVar("inference_output", default=None)
_TERMINAL_SESSION: ContextVar[dict | None] = ContextVar("terminal_session", default=None)
_NODE_EVENTS: ContextVar[object | None] = ContextVar("inference_node_events", default=None)
_STREAM_LOCK = threading.Lock()
_STREAM_USERS = 0
_STDOUT_PROXY = None
_STDERR_PROXY = None


class _TeeStream:
    """Keep terminal output visible and capture only the current task's text."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        chunks = _OUTPUT.get()
        if chunks is not None:
            chunks.append(text)
        return self.stream.write(text)

    def flush(self):
        return self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextmanager
def _capture_output(chunks):
    """Share stream proxies while isolating concurrent async tasks via ContextVar."""
    global _STREAM_USERS, _STDOUT_PROXY, _STDERR_PROXY
    with _STREAM_LOCK:
        if _STREAM_USERS == 0:
            _STDOUT_PROXY = _TeeStream(sys.stdout)
            _STDERR_PROXY = _TeeStream(sys.stderr)
            sys.stdout = _STDOUT_PROXY
            sys.stderr = _STDERR_PROXY
        _STREAM_USERS += 1
    token = _OUTPUT.set(chunks)
    try:
        yield
    finally:
        _OUTPUT.reset(token)
        with _STREAM_LOCK:
            _STREAM_USERS -= 1
            if _STREAM_USERS == 0:
                if sys.stdout is _STDOUT_PROXY:
                    sys.stdout = _STDOUT_PROXY.stream
                if sys.stderr is _STDERR_PROXY:
                    sys.stderr = _STDERR_PROXY.stream


def capture_terminal_output(function):
    """Capture the CLI, including prints after the last streamed node update."""
    @wraps(function)
    async def wrapped(*args, **kwargs):
        session = {"chunks": [], "records": []}
        token = _TERMINAL_SESSION.set(session)
        try:
            with _capture_output(session["chunks"]):
                return await function(*args, **kwargs)
        finally:
            _TERMINAL_SESSION.reset(token)
            for payload in session["records"]:
                payload["terminal_output"] = "".join(session["chunks"])
                _write_payload(payload)

    return wrapped


def _serialize(value):
    """Serialize LangChain messages, including tool calls and response metadata."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return str(value)


def _snapshot(value):
    """Freeze log data at the time of the event without mutating live messages."""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=_serialize))
    except Exception as error:
        return {"serialization_error": type(error).__name__, "value_type": type(value).__name__}


def record_inference_event(event, **details):
    """Append a stage event to the active node; logging must never change inference."""
    sink = _NODE_EVENTS.get()
    if sink is None or os.environ.get("ECO_AGENT_LOG_ENABLED", "true").lower() in {"0", "false", "no", "off"}:
        return
    try:
        sink(event, **details)
    except Exception as error:
        logging.getLogger(__name__).warning("Cannot collect inference event: %s", error)


async def invoke_logged_model(model, messages, *, purpose, attempt=1):
    """Record each application-level model attempt, including rejected/raw replies."""
    # Preserve the original call path when no decorated node is collecting events.
    if _NODE_EVENTS.get() is None:
        return await model.ainvoke(messages)
    call_id = uuid4().hex
    started = time.perf_counter()
    common = {"call_id": call_id, "purpose": purpose, "attempt": attempt}
    record_inference_event("model_call_start", **common, input=messages)
    try:
        response = await model.ainvoke(messages)
    except (Exception, asyncio.CancelledError) as error:
        record_inference_event(
            "model_call_error", **common,
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            status="cancelled" if isinstance(error, asyncio.CancelledError) else "error",
            error_type=type(error).__name__, error=str(error),
        )
        raise
    record_inference_event(
        "model_call_end", **common,
        duration_ms=round((time.perf_counter() - started) * 1000, 3),
        response=response,
    )
    return response


def _run_summary(events):
    """Summarize only this run's events, never stale values from a checkpoint."""
    summary = {"node_sequence": [], "reasoning_source": None, "reasoning_status": None,
               "answer_status": None, "answer_origin": None,
               "model_calls": {"started": 0, "succeeded": 0, "failed": 0, "cancelled": 0, "by_purpose": {}},
               "tool_calls": {"started": 0, "succeeded": 0, "failed": 0, "cancelled": 0, "blocked": 0}}
    for entry in events:
        event = entry.get("event")
        if event == "node_start":
            summary["node_sequence"].append(entry["node"])
        if event in {"model_call_start", "model_call_end", "model_call_error"}:
            calls = summary["model_calls"]
            key = {"model_call_start": "started", "model_call_end": "succeeded"}.get(event)
            key = key or ("cancelled" if entry.get("status") == "cancelled" else "failed")
            calls[key] += 1
            if event == "model_call_start":
                purpose = entry.get("purpose", "unknown")
                calls["by_purpose"][purpose] = calls["by_purpose"].get(purpose, 0) + 1
        if event in {"tool_call_start", "tool_call_end", "tool_call_error", "tool_call_blocked"}:
            if event == "tool_call_end":
                key = "succeeded" if entry.get("success") is True else "failed"
            elif event == "tool_call_error":
                key = "cancelled" if entry.get("status") == "cancelled" else "failed"
            else:
                key = "started" if event == "tool_call_start" else "blocked"
            summary["tool_calls"][key] += 1
        if event != "node_end":
            continue
        output = entry.get("output", {})
        if not isinstance(output, dict):
            continue
        result = output.get("reasoning_result")
        if isinstance(result, dict):
            summary.update({"reasoning_result": result, "reasoning_source": result.get("source"),
                            "reasoning_status": result.get("status")})
        if "numerical_status" in output:
            summary["numerical"] = {
                "status": output["numerical_status"],
                "retry_stats": output.get("numerical_retry_stats", {}),
                "validation": output.get("numerical_validation", []),
                "evidence": output.get("numerical_evidence", []),
            }
        if "cot_validation" in output:
            summary["cot"] = {"validation": output["cot_validation"],
                              "retry_stats": output.get("cot_retry_stats", {})}
        for key in ("retrieval_rounds", "retrieval_history", "retrieval_stop_reason"):
            if key in output:
                summary[key] = output[key]
        for key in ("answer_status", "answer_origin", "answer_draft", "answer_basis", "answer_polish"):
            if key in output:
                summary[key] = output[key]
    return summary


def _get_logger() -> logging.Logger:
    """Create one handler per process and destination, without touching root logging."""
    log_dir = Path(os.environ.get("ECO_AGENT_LOG_DIR") or _DEFAULT_LOG_DIR).expanduser()
    path = log_dir.resolve() / f"inference-{_LOG_TIMESTAMP}.jsonl"
    with _LOGGER_LOCK:
        if path not in _LOGGERS:
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger = logging.Logger(f"eco_agent.inference.{path}", level=logging.INFO)
            logger.propagate = False
            logger.addHandler(handler)
            _LOGGERS[path] = logger
        return _LOGGERS[path]


def _write_payload(payload) -> None:
    """Write one JSON line without interrupting inference on logging failure."""
    try:
        _get_logger().info(json.dumps(payload, ensure_ascii=False, default=_serialize))
    except Exception as error:
        logging.getLogger(__name__).warning("Cannot write inference log: %s", error)


def _record(event: str, **fields) -> None:
    """Defer CLI records until all streamed updates have been printed."""
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "event": event,
        **fields,
    }
    session = _TERMINAL_SESSION.get()
    if session is not None and event == "inference_end":
        session["records"].append(payload)
    else:
        _write_payload(payload)


def log_inference(node=None, *, start=False, terminal=None):
    """Collect events; terminal=False keeps branch answers inside the current run."""
    if node is None:
        return lambda function: log_inference(function, start=start, terminal=terminal)

    @wraps(node)
    async def wrapped(state, runtime):
        if os.environ.get("ECO_AGENT_LOG_ENABLED", "true").lower() in {
            "0", "false", "no", "off"
        }:
            return await node(state, runtime)

        # A fresh entry node also resets history restored from a checkpoint.
        history = {} if start else (state.get("inference_log") or {})
        run_id = (
            state.get("inference_run_id") if history else None
        ) or uuid4().hex
        started_at = history.get("started_at") or datetime.now(UTC).isoformat()
        events = list(history.get("events", []))
        session = _TERMINAL_SESSION.get()
        chunks = session["chunks"] if session is not None else [history.get("terminal_output", "")]
        fields = {
            "run_id": run_id,
            "node": node.__name__,
            "question": state.get("question", ""),
            "model": getattr(runtime.context, "model", None),
        }

        def append_event(event, **details):
            events.append({
                "timestamp": datetime.now(UTC).isoformat(),
                "event": event,
                **fields,
                **{key: _snapshot(value) for key, value in details.items()},
            })

        def finish(status, **details):
            _record(
                "inference_end",
                schema_version=2,
                run_id=run_id,
                question=fields["question"],
                model=fields["model"],
                started_at=started_at,
                duration_ms=round(
                    (datetime.now(UTC) - datetime.fromisoformat(started_at)).total_seconds() * 1000,
                    3,
                ),
                status=status,
                **_run_summary(events),
                final_answer_node=node.__name__ if "final_answer" in details else None,
                events=events,
                terminal_output="".join(chunks),
                **details,
            )

        started = time.perf_counter()
        append_event("node_start")
        event_token = _NODE_EVENTS.set(append_event)
        try:
            with _capture_output(chunks):
                update = await node(state, runtime)
        except (Exception, asyncio.CancelledError) as error:
            details = {
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
            append_event(
                "node_error",
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                **details,
            )
            finish("cancelled" if isinstance(error, asyncio.CancelledError) else "error", **details)
            raise
        finally:
            _NODE_EVENTS.reset(event_token)
        append_event(
            "node_end",
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            output=update,
        )
        if "final_answer" in update and terminal is not False:
            finish("completed", final_answer=update["final_answer"])
            next_history = {}
        else:
            next_history = {
                "started_at": started_at,
                "events": events,
                "terminal_output": "".join(chunks),
            }
        return {
            **update,
            "inference_run_id": run_id,
            "inference_log": next_history,
        }

    return wrapped
