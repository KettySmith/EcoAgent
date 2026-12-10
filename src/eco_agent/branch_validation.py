"""Shared semantic review contract; branch-specific checks remain local."""

import json

SEMANTIC_REVIEW_RULES = """
共同审查标准：是否回应原始问题、对象及范围；是否覆盖用户明确要求；关键事实是否
忠于检索材料，是否新增无依据的数字、引用、因果或确定性。总结/提取任务严格限定
在指定材料，不得借常识补写原文。开放分析允许基于证据的推断，但必须标明推断及
不确定性。按用户要求的篇幅检查完整性，不要求无关细节。
材料足够而回答偏题、遗漏或编造时 decision=repair；现有表格可通过筛选/SQL取得
数据时仍是 repair。只有完成任务必需的信息在现有证据中缺失才 needs_retrieval。
明确声明无法回答也不能代替证据充分性检查。工具故障不是证据缺失。
只输出 JSON：
{"passed": false, "decision": "repair", "issues": [
 {"code": "问题类型", "message": "具体问题", "repair_action": "具体修复动作"}],
 "retrieval_request": null}
通过时 passed=true, decision=passed, issues=[]。
needs_retrieval 时必须填写 retrieval_request：
{"missing_information": "必需的缺失信息", "reason": "为什么影响完成原始任务",
 "query": "针对缺口的具体检索查询，保留原问题的对象、时间和来源约束"}。
检索不得超出用户指定文档/数据源范围，不得将重复原查询当成缺口分析。
"""


def invalid_verdict():
    return {"passed": False, "decision": "repair", "issues": [{
        "code": "INVALID_VALIDATION_RESULT", "message": "审查器没有返回有效审查结果",
        "repair_action": "基于证据重新检查答案，不要宣称验证通过"}], "retrieval_request": None}


def parse_verdict(content):
    """Fail closed; accept legacy passed/issues reviews as local repairs."""
    try:
        text = content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        value = json.loads(text)
        if not isinstance(value, dict) or type(value.get("passed")) is not bool:
            raise ValueError()
        issues = value.get("issues")
        if not isinstance(issues, list) or any(
            not isinstance(i, dict) or any(not isinstance(i.get(k), str) or not i[k].strip()
            for k in ("code", "message", "repair_action")) for i in issues
        ) or value["passed"] != (not issues):
            raise ValueError()
        decision = value.get("decision", "passed" if value["passed"] else "repair")
        if decision not in {"passed", "repair", "needs_retrieval"} or (decision == "passed") != value["passed"]:
            raise ValueError()
        request = value.get("retrieval_request") if decision == "needs_retrieval" else None
        if decision == "needs_retrieval" and (not isinstance(request, dict) or any(
            not isinstance(request.get(k), str) or not request[k].strip()
            for k in ("missing_information", "reason", "query")
        )):
            raise ValueError()
        return {**value, "decision": decision, "retrieval_request": request}
    except (ValueError, TypeError, AttributeError, IndexError):
        return invalid_verdict()


def branch_result(source, status, answer, validations):
    """Publish a common routing decision without discarding legacy statuses."""
    last = validations[-1] if validations else {}
    decision = ("passed" if status == "validated" else
                "needs_retrieval" if status == "needs_retrieval" else
                "failed" if status == "error" else "incomplete")
    return {"source": source, "status": status, "answer": answer, "decision": decision,
            "issues": last.get("issues", []),
            "retrieval_request": last.get("retrieval_request") if decision == "needs_retrieval" else None}
