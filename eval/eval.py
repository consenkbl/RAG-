"""
基于 Ragas 的 RAG 评估脚本。

本脚本只新增评估入口，不修改项目原有代码。执行流程：
1. 读取 eval/qa.csv 中的 question 与 ground_truth。
2. 调用项目现有 RAG 查询流程，得到最终 answer 与 rerank context。
3. 使用 Ragas 计算 faithfulness、answer_relevancy、context_precision、
   context_recall、answer_correctness。
4. 将评估明细保存到 eval/qa_result.csv。

运行示例：
    python eval/eval.py
    python eval/eval.py --limit 3
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from langchain_core.embeddings import Embeddings


# eval/eval.py 位于项目根目录下的 eval 子目录；这里把项目根目录加入 sys.path，
# 方便直接执行 `python eval/eval.py` 时也能正常导入 knowledge 包。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge.processor.query_process.main_graph import query_app
from knowledge.utils.bge_m3_embedding_util import get_beg_m3_embedding_model
from knowledge.utils.llm_client_util import get_llm_client

from ragas import EvaluationDataset, evaluate
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig


LOGGER = logging.getLogger(__name__)

INPUT_CSV = PROJECT_ROOT / "eval" / "qa.csv"
OUTPUT_CSV = PROJECT_ROOT / "eval" / "qa_result.csv"

OUTPUT_COLUMNS = [
    "question",
    "context",
    "Answer",
    "ground_truth",
    "faithfulness",
    "Answer Relevancy",
    "Context Precision",
    "Context Recall",
    "Answer Correctness",
]

METRIC_NAME_MAP = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "answer_correctness": "Answer Correctness",
}


class ProjectBgeM3Embeddings(Embeddings):
    """将项目现有 BGE-M3 embedding 工具适配为 Ragas 可使用的 LangChain Embeddings。

    Ragas 的 answer_relevancy 与 answer_correctness 会用到 embedding。
    这里不重新创建新的 embedding 方案，而是复用
    knowledge.utils.bge_m3_embedding_util.get_beg_m3_embedding_model() 返回的模型。
    """

    def __init__(self) -> None:
        """初始化项目 BGE-M3 embedding 模型。"""
        self.embedding_model = get_beg_m3_embedding_model()
        if self.embedding_model is None:
            raise RuntimeError("BGE-M3 embedding 模型初始化失败，请检查 BGE_M3_PATH/BGE_DEVICE 等配置。")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量生成文档向量。

        Args:
            texts: 待向量化的文本列表。

        Returns:
            每个文本对应的 dense embedding 向量。
        """
        safe_texts = [text if str(text).strip() else " " for text in texts]
        embedding_result = self.embedding_model.encode_documents(safe_texts)
        return [vector.tolist() for vector in embedding_result["dense"]]

    def embed_query(self, text: str) -> List[float]:
        """生成单条查询文本向量。

        Args:
            text: 待向量化的查询文本。

        Returns:
            查询文本对应的 dense embedding 向量。
        """
        return self.embed_documents([text])[0]


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Run Ragas evaluation for the project RAG pipeline.")
    parser.add_argument("--input", default=str(INPUT_CSV), help="输入 QA CSV 文件路径，默认 eval/qa.csv。")
    parser.add_argument("--output", default=str(OUTPUT_CSV), help="输出评估 CSV 文件路径，默认 eval/qa_result.csv。")
    parser.add_argument("--limit", type=int, default=None, help="仅评估前 N 条数据，便于调试。")
    parser.add_argument("--batch-size", type=int, default=5, help="Ragas 评估批大小，默认 5。")
    parser.add_argument("--timeout", type=int, default=180, help="Ragas 单项任务超时时间，单位秒，默认 180。")
    parser.add_argument("--max-workers", type=int, default=2, help="Ragas 最大并发数，默认 2。")
    return parser.parse_args()


def step_1_load_qa_csv(input_path: Path, limit: int | None = None) -> List[Dict[str, str]]:
    """step_1_load_qa_csv：读取待评估的问题与标准答案。

    Args:
        input_path: 包含 question 与 ground_truth 列的 CSV 文件路径。
        limit: 可选的最大读取条数，用于小样本调试。

    Returns:
        由 {"question": ..., "ground_truth": ...} 组成的列表。
    """
    if not input_path.exists():
        raise FileNotFoundError(f"评估输入文件不存在：{input_path}")

    rows: List[Dict[str, str]] = []
    with input_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"question", "ground_truth"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"输入 CSV 缺少必要列：{', '.join(sorted(missing_columns))}")

        for row in reader:
            question = (row.get("question") or "").strip()
            ground_truth = (row.get("ground_truth") or "").strip()
            if not question:
                LOGGER.warning("跳过空 question 行：%s", row)
                continue

            rows.append({"question": question, "ground_truth": ground_truth})
            if limit is not None and len(rows) >= limit:
                break

    if not rows:
        raise ValueError(f"未从 {input_path} 读取到有效评估数据。")

    LOGGER.info("读取评估数据 %s 条：%s", len(rows), input_path)
    return rows


def step_2_run_rag_pipeline(qa_rows: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
    """step_2_run_rag_pipeline：逐条调用项目 RAG 流程，收集 answer 与 context。

    Args:
        qa_rows: step_1_load_qa_csv 返回的问题与标准答案列表。

    Returns:
        包含 question、ground_truth、answer、contexts、context 的评估中间结果列表。
    """
    evaluated_rows: List[Dict[str, Any]] = []

    for index, row in enumerate(qa_rows, start=1):
        question = row["question"]
        LOGGER.info("RAG 生成中 [%s/%s]：%s", index, len(qa_rows), question)

        # 每个问题使用独立 session，避免历史对话影响评估结果。
        init_state = {
            "original_query": question,
            "session_id": f"eval_session_{uuid.uuid4().hex}",
            "task_id": f"eval_task_{uuid.uuid4().hex}",
            "is_stream": False,
        }

        try:
            final_state = query_app.invoke(init_state) or {}
        except Exception as exc:
            LOGGER.exception("RAG 流程执行失败，question=%s", question)
            final_state = {"answer": f"RAG 流程执行失败：{exc}", "error": str(exc)}

        contexts = extract_contexts_from_state(final_state)
        evaluated_rows.append(
            {
                "question": question,
                "ground_truth": row["ground_truth"],
                "answer": str(final_state.get("answer") or ""),
                "contexts": contexts,
                "context": format_context_for_csv(contexts),
            }
        )

    return evaluated_rows


def extract_contexts_from_state(state: Dict[str, Any]) -> List[str]:
    """从 RAG 流程 state 中提取 Ragas 需要的 retrieved_contexts。

    需求中写的是 rerank_result；当前项目实际字段为 reranked_docs。
    为了兼容两种命名，这里优先读取 rerank_result，若不存在则读取 reranked_docs。

    Args:
        state: 查询流程最终 state。

    Returns:
        context 文本列表，每个元素是一段检索/重排后的上下文。
    """
    raw_docs = state.get("rerank_result") or state.get("reranked_docs") or []
    contexts: List[str] = []

    if isinstance(raw_docs, str):
        return [raw_docs] if raw_docs.strip() else []

    if isinstance(raw_docs, dict):
        raw_docs = (
            raw_docs.get("docs")
            or raw_docs.get("documents")
            or raw_docs.get("contexts")
            or raw_docs.get("results")
            or [raw_docs]
        )

    if not isinstance(raw_docs, Iterable):
        return []

    for doc in raw_docs:
        if isinstance(doc, str):
            content = doc.strip()
        elif isinstance(doc, dict):
            content = (
                doc.get("content")
                or doc.get("text")
                or doc.get("snippet")
                or doc.get("page_content")
                or ""
            )
            content = str(content).strip()
        else:
            content = str(doc).strip()

        if content:
            contexts.append(content)

    return contexts


def format_context_for_csv(contexts: Sequence[str]) -> str:
    """将 context 列表格式化为便于人工查看的 CSV 单元格文本。

    Args:
        contexts: RAG 流程返回的上下文列表。

    Returns:
        带序号的多段 context 文本。
    """
    return "\n\n".join(f"[{index}] {context}" for index, context in enumerate(contexts, start=1))


def step_3_build_ragas_dataset(evaluated_rows: Sequence[Dict[str, Any]]) -> EvaluationDataset:
    """step_3_build_ragas_dataset：构建 Ragas 单轮评估数据集。

    Args:
        evaluated_rows: 已包含 question、answer、contexts、ground_truth 的中间结果。

    Returns:
        Ragas EvaluationDataset。
    """
    samples = []
    for row in evaluated_rows:
        samples.append(
            {
                "user_input": row["question"],
                "retrieved_contexts": row["contexts"],
                "response": row["answer"],
                "reference": row["ground_truth"],
            }
        )

    return EvaluationDataset.from_list(samples)


def step_4_run_ragas_evaluation(
    dataset: EvaluationDataset,
    batch_size: int,
    timeout: int,
    max_workers: int,
) -> List[Dict[str, Any]]:
    """step_4_run_ragas_evaluation：使用 Ragas 指标对 RAG 结果进行打分。

    Args:
        dataset: step_3_build_ragas_dataset 构建的评估数据集。
        batch_size: Ragas 评估批大小。
        timeout: 单个 Ragas 任务超时时间，单位秒。
        max_workers: Ragas 最大并发数。

    Returns:
        每条样本对应的 Ragas 指标分数字典。
    """
    llm = get_llm_client()
    if llm is None:
        raise RuntimeError("LLM 客户端初始化失败，请检查 OPENAI_API_KEY/OPENAI_API_BASE/ITEM_MODEL 等配置。")

    embeddings = ProjectBgeM3Embeddings()
    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        answer_correctness,
    ]
    run_config = RunConfig(timeout=timeout, max_workers=max_workers)

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False,
        show_progress=True,
        batch_size=batch_size,
    )

    return result.scores


def normalize_score(value: Any) -> Any:
    """将 Ragas 分数转换为适合写入 CSV 的值。

    Args:
        value: Ragas 返回的原始指标值，可能是 float、None 或 NaN。

    Returns:
        保留 6 位小数的分数；若为空或 NaN，则返回空字符串。
    """
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    return value


def step_5_save_result_csv(
    evaluated_rows: Sequence[Dict[str, Any]],
    ragas_scores: Sequence[Dict[str, Any]],
    output_path: Path,
) -> None:
    """step_5_save_result_csv：合并 RAG 明细与 Ragas 分数并写入 CSV。

    Args:
        evaluated_rows: RAG 流程生成的 answer/context 明细。
        ragas_scores: step_4_run_ragas_evaluation 返回的分数列表。
        output_path: 结果 CSV 保存路径。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        for row, score_row in zip(evaluated_rows, ragas_scores):
            output_row = {
                "question": row["question"],
                "context": row["context"],
                "Answer": row["answer"],
                "ground_truth": row["ground_truth"],
            }

            for ragas_metric_name, output_column in METRIC_NAME_MAP.items():
                output_row[output_column] = normalize_score(score_row.get(ragas_metric_name))

            writer.writerow(output_row)

    LOGGER.info("评估结果已保存：%s", output_path)


def main() -> None:
    """主入口：按 step_1 到 step_5 串联完成 RAG 评估。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )

    args = parse_args()
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    qa_rows = step_1_load_qa_csv(input_path=input_path, limit=args.limit)
    evaluated_rows = step_2_run_rag_pipeline(qa_rows)
    dataset = step_3_build_ragas_dataset(evaluated_rows)
    ragas_scores = step_4_run_ragas_evaluation(
        dataset=dataset,
        batch_size=args.batch_size,
        timeout=args.timeout,
        max_workers=args.max_workers,
    )
    step_5_save_result_csv(evaluated_rows, ragas_scores, output_path)


if __name__ == "__main__":
    main()
