from typing import List, Dict

from langchain_core.documents import Document
from langgraph.runtime import Runtime

from eco_agent.context import Context
from eco_agent.inference_logging import log_inference
from eco_agent.nodes.supplemental_retrieval import evidence_items, evidence_state, _format_table_docs
from eco_agent.rag.pipeline import AdvancedRAGPipeline


# ============================================================
# 文本格式化工具函数
# ============================================================


def _format_text_docs(docs: List[Document]) -> str:
    """将 Chroma 向量库 Document 列表转为纯文本"""
    if not docs:
        return ""

    return "\n".join(
        doc.page_content for doc in docs if doc.page_content
    )


def _format_tavily_docs(docs: List[Dict]) -> str:
    """将 Tavily 联网搜索结果转为纯文本"""
    if not docs:
        return ""

    parts: list[str] = []
    for d in docs:
        title = d.get("title", "")
        content = d.get("content", "")
        # source = d.get("source", "")
        parts.append(f"{title}\n{content}")

    return "\n".join(parts)


# ============================================================
# RAG Node
# ============================================================

@log_inference(start=True)
async def rag_node(state, runtime: Runtime[Context]):

    question = state["question"]
    # 初始化 RAG pipeline
    rag_pipeline = AdvancedRAGPipeline(
        model_name=runtime.context.model,
        top_k=3
    )

    # 检索
    results = await rag_pipeline.retrieve(question)
    return {
        **evidence_state(evidence_items(results)),
        "retrieval_rounds": 0, "retrieval_history": [], "retrieval_stop_reason": "",
        "cot_validation": [], "cot_retry_stats": {}, "cot_elapsed_seconds": 0,
        "numerical_validation": [], "numerical_retry_stats": {}, "numerical_elapsed_seconds": 0,
        "tool_trace": [], "tool_retry_count": 0, "numerical_evidence": [],
    }
