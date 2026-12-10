"""Run economic questions through the complete agent and save its final replies.

From the project root:
    python eval/economy_eval.py
    python eval/economy_eval.py --limit 2 --output eval/results/trial.json
"""

import argparse
import asyncio
import json
import math
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "tests/data/economy_tool_cases.json"


def load_cases(path: Path, limit: int = 0) -> list[dict]:
    """Read questions without passing reference tools or answers to the agent."""
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(cases, list) or not cases:
        raise ValueError("输入必须是非空问题列表，或包含 cases 列表的 JSON 对象")
    for index, case in enumerate(cases, 1):
        if not isinstance(case, dict) or not isinstance(case.get("question"), str) or not case["question"].strip():
            raise ValueError(f"第 {index} 条数据缺少非空 question")
    return cases[:limit] if limit else cases


def save_results(path: Path, payload: dict) -> None:
    """Replace the result file atomically after every completed question."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


async def run_questions(cases: list[dict], graph, context, *, output: Path,
                        input_path: Path, timeout: float = 300.0) -> dict:
    """Run each question independently; record errors and continue the batch."""
    from langchain_core.messages import HumanMessage

    payload = {"model": context.model, "input_file": str(input_path.resolve()),
               "started_at": datetime.now().astimezone().isoformat(),
               "total": len(cases), "completed": 0, "answered": 0, "errors": 0,
               "run_status": "running", "results": []}
    save_results(output, payload)
    for index, case in enumerate(cases, 1):
        question = case["question"]
        record = {"id": case.get("id", f"CASE-{index:03d}"), "topic": case.get("topic", ""),
                  "question": question, "final_answer": "", "answer_status": None,
                  "reasoning_source": None, "inference_run_id": None, "error": None}
        started = time.perf_counter()
        try:
            # Only the question enters the real graph. Gold tools, arguments and
            # metrics are deliberately excluded, as are fixture RAG contents.
            initial_state = {"question": question, "messages": [HumanMessage(content=question)]}
            async with asyncio.timeout(timeout):
                result = await graph.ainvoke(initial_state, context=context)
            record.update({"final_answer": result.get("final_answer", ""),
                           "answer_status": result.get("answer_status"),
                           "reasoning_source": (result.get("reasoning_result") or {}).get("source"),
                           "inference_run_id": result.get("inference_run_id")})
            if not isinstance(record["final_answer"], str) or not record["final_answer"].strip():
                record["final_answer"] = ""
                raise ValueError("智能体没有返回非空 final_answer")
            payload["answered"] += 1
        except Exception as error:
            record["error"] = {"type": type(error).__name__, "message": str(error)}
            payload["errors"] += 1
        record["duration_seconds"] = round(time.perf_counter() - started, 3)
        payload["results"].append(record)
        payload["completed"] = index
        save_results(output, payload)
        status = "已保存回答" if record["error"] is None else f"失败：{record['error']['type']}"
        print(f"[{index}/{len(cases)}] {record['id']} {status}", flush=True)
    payload["run_status"] = "finished"
    payload["finished_at"] = datetime.now().astimezone().isoformat()
    save_results(output, payload)
    return payload


async def main(argv=None):
    parser = argparse.ArgumentParser(description="运行完整经济智能体，批量保存问题和最终回答；不做自动评分")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="问题 JSON 文件")
    parser.add_argument("--output", type=Path, help="结果 JSON 文件，默认写入项目 eval/results 目录")
    parser.add_argument("--model", help="模型名或 provider/model；未指定时沿用项目配置")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条，0 表示全部")
    parser.add_argument("--timeout", type=float, default=300, help="每题异步超时秒数，默认300")
    args = parser.parse_args(argv)
    if args.limit < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("limit 必须非负，timeout 必须是有限正数")
    if args.model is not None:
        args.model = args.model.strip()
        if not args.model or ("/" in args.model and not all(args.model.split("/", 1))):
            parser.error("model 必须是非空模型名或 provider/model")
    try:
        cases = load_cases(args.input, args.limit)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / "src" / ".env")
    load_dotenv(PROJECT_ROOT / ".env")
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from eco_agent.context import Context
    from eco_agent.graph import graph

    context = Context()
    if args.model:
        context.model = args.model if "/" in args.model else "deepseek/" + args.model
    output = args.output or PROJECT_ROOT / "eval" / "results" / (
        "economy-answers-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".json")
    print(f"模型：{context.model}\n问题数量：{len(cases)}\n结果文件：{output.resolve()}", flush=True)
    payload = await run_questions(cases, graph, context, output=output,
                                  input_path=args.input, timeout=args.timeout)
    print(f"完成：{payload['completed']}；已保存回答：{payload['answered']}；错误：{payload['errors']}")
    print(f"结果文件：{output.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())
