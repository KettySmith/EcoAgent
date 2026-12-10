"""Repair failed SQL against inspected schema under the shared execution budget."""

import re

from eco_agent.numerical_runtime import ToolExecutor, dumps


def _referenced_table(sql: str) -> str:
    if not isinstance(sql, str):
        return ""
    match = re.search(r'\bFROM\s+(?:"([^"]+)"|`([^`]+)`|([\w]+))', sql, re.I)
    return next((part for part in match.groups() if part), "") if match else ""


async def repair_sql_failure(
    executor: ToolExecutor, *, name: str, args: dict, outcome: dict,
    step_id: str, react_round: int, repair_counts: dict,
) -> dict:
    """Inspect real schema, regenerate SQL with the full error, then execute it."""
    if outcome["success"] or outcome["error"]["code"] not in {
        "TABLE_NOT_FOUND", "COLUMN_NOT_FOUND", "SQL_SYNTAX_ERROR",
    }:
        return outcome
    sqlite = name == "execute_sqlite"
    inspector = "get_temp_table_info" if sqlite else "get_table_info"
    generator = "generate_sqlite_sql" if sqlite else "generate_sql"
    table_name = args.get("table_name") or _referenced_table(args.get("sql_query", ""))
    repair_key = f"{name}:{table_name}"
    current_args = dict(args)
    recovery = []
    while not outcome["success"] and outcome["error"]["retry_mode"] == "repair":
        count = repair_counts.get(repair_key, 0)
        if count >= executor.budget.policy.max_repairs_per_step:
            break
        repair_counts[repair_key] = count + 1
        executor.budget.counts["sql_repairs"] += 1
        listing = await executor.run(inspector, {}, step_id=step_id, react_round=react_round, phase="inspect_tables")
        if not listing["success"]:
            recovery.append({"stage": "inspect_tables", "output": listing})
            break
        available = listing["result"].get("tables", [])
        if table_name not in available:
            if len(available) == 1:
                table_name = available[0]
            else:
                # Do not guess a table or load several Markdown tables as one.
                # The main agent must select a real table or explicitly build one.
                recovery.append({"stage": "inspect_tables", "output": listing,
                                 "instruction": "选择准确表名；SQLite 无表时先按地点分别调用 create_table_from_markdown。"})
                break
        schema = await executor.run(inspector, {"table_name": table_name}, step_id=step_id,
                                    react_round=react_round, phase="inspect_schema")
        if not schema["success"]:
            recovery.append({"stage": "inspect_schema", "output": schema})
            break
        generated = await executor.run(generator, {
            "question": executor.question,
            "table_name": table_name,
            "table_info": dumps(schema["result"]),
            "sql_error": dumps({"failed_sql": current_args.get("sql_query"), "error": outcome["error"]}),
        }, step_id=step_id, react_round=react_round, phase="regenerate_sql")
        if not generated["success"]:
            recovery.append({"stage": "regenerate_sql", "output": generated})
            break
        sql = generated["result"]
        if not isinstance(sql, str) or not sql.strip():
            recovery.append({"stage": "regenerate_sql", "instruction": "SQL 生成工具未返回有效语句。"})
            break
        current_args = {"sql_query": sql}
        if sqlite:
            current_args["table_name"] = table_name
        outcome = await executor.run(name, current_args, step_id=step_id, react_round=react_round, phase="reexecute_sql")
        recovery.append({"stage": "reexecute_sql", "sql": sql, "success": outcome["success"]})
    return {**outcome, "recovery": recovery}
