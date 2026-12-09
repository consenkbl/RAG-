"""当前项目的 RAGAS 自动评估脚本。

脚本执行流程：
1. 从本目录下的 qa_2.csv 读取问题和参考答案；
2. 调用当前项目的 LangGraph 查询流程，为每个问题生成实际答案和检索上下文；
3. 将 question / answer / contexts / ground_truth 组装成 RAGAS 数据集；
4. 运行 RAGAS 指标评估；
5. 输出 eval_results.csv，并额外导出低分样本 bad_cases.csv。

注意：
- 这个文件原本从其他项目迁移而来，因此这里显式适配了当前项目的包名、
  状态结构、嵌入模型工具和 query_app 输出字段。
- 完整评估需要安装 ragas、datasets 等评估依赖；但 CSV 读取等基础函数不会
  因为缺少 ragas 而无法导入。
"""

import argparse
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings


# 当前文件所在目录：knowledge/eval
CURRENT_DIR = Path(__file__).resolve().parent

# 项目根目录：shopkeeper_brain
# eval.py 常见运行方式是直接执行：
#   python knowledge/eval/eval.py
# 直接执行子目录脚本时，Python 的模块搜索路径不一定包含项目根目录。
# 这里手动加入 PROJECT_ROOT，保证可以稳定 import knowledge.xxx。
PROJECT_ROOT = CURRENT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 当前项目的查询图入口。评估时不走 HTTP 接口，而是直接调用 query_app.invoke，
# 这样可以拿到最终 state 里的 answer、reranked_docs 等内部字段。
from knowledge.processor.query_process.main_graph import query_app
from knowledge.processor.query_process.state import create_default_state
from knowledge.utils.bge_m3_embedding_util import (
    generate_hybrid_embeddings,
    get_beg_m3_embedding_model,
)
from knowledge.utils.llm_client_util import get_llm_client


# 加载 .env 中的 OPENAI_API_KEY、OPENAI_API_BASE、BGE_M3_PATH 等配置。
load_dotenv()


def strip_image_suffix_for_eval(answer: Any) -> str:
    """清理答案中追加的图片说明，避免干扰文本评估。

    当前问答流程可能在答案末尾追加图片链接或图片说明。RAGAS 主要评估文本
    忠实度、相关性、正确性等指标，图片附加信息容易造成无关噪声，所以在评估
    前截掉常见图片标记之后的内容。
    """
    if answer is None:
        return ""

    answer_text = str(answer)
    for marker in ("【图片】", "[图片]", "图片："):
        if marker in answer_text:
            answer_text = answer_text.split(marker, 1)[0]
    return answer_text.rstrip()


class ProjectBGEEmbeddings(Embeddings):
    """把当前项目的 BGE-M3 嵌入工具适配成 LangChain Embeddings 接口。

    RAGAS 的 LangchainEmbeddingsWrapper 期望传入一个 LangChain 风格的
    Embeddings 对象，即至少实现：
    - embed_documents(texts): 批量文本向量化；
    - embed_query(text): 单条查询向量化。

    当前项目的 generate_hybrid_embeddings 会同时返回 dense 和 sparse 向量。
    RAGAS 这里使用 dense 向量即可，因此只取 result["dense"]。
    """

    def __init__(self) -> None:
        # get_beg_m3_embedding_model 内部带缓存，多次创建时不会重复加载模型。
        self.embedding_model = get_beg_m3_embedding_model()
        if self.embedding_model is None:
            raise RuntimeError("Failed to initialize BGE-M3 embedding model")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量生成文档向量，返回 List[List[float]]。"""
        if not texts:
            return []

        result = generate_hybrid_embeddings(self.embedding_model, texts)
        if not result:
            return []
        return result["dense"]

    def embed_query(self, text: str) -> List[float]:
        """生成单条查询向量。

        为了避免维护两套嵌入逻辑，这里复用 embed_documents([text])，再取第一条。
        """
        dense = self.embed_documents([text])
        return dense[0] if dense else []


def step_1_init_eval_components(openai_api_key: str | None = None):
    """初始化 RAGAS 评估所需的 LLM、Embedding 和指标列表。

    这里采用延迟导入 ragas：
    - 好处是缺少 ragas 时，仍然可以 import 本文件并测试 CSV 读取等函数；
    - 只有真正运行评估时，才要求安装 ragas / datasets。
    """
    try:
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        # 某些 ragas 版本从 ragas.metrics 直接导入会有弃用警告。
        # 这里从具体实现模块导入，保持与原脚本的评估指标一致。
        from ragas.metrics._answer_correctness import answer_correctness
        from ragas.metrics._answer_relevance import answer_relevancy
        from ragas.metrics._context_precision import context_precision
        from ragas.metrics._context_recall import context_recall
        from ragas.metrics._faithfulness import faithfulness
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing evaluation dependency. Install requirements first, for "
            "example: pip install -r knowledge/requirements.txt"
        ) from exc

    # 允许调用者临时传入 API Key；不传则使用 .env / 系统环境变量。
    if openai_api_key:
        os.environ["OPENAI_API_KEY"] = openai_api_key

    # 复用当前项目已有的 LLM 客户端配置，比如模型名、base_url、temperature 等。
    llm_client = get_llm_client()
    if llm_client is None:
        raise RuntimeError("Failed to initialize LLM client")

    # RAGAS 不直接消费项目里的 ChatOpenAI / Embeddings 对象，需要用 wrapper 包一层。
    llm = LangchainLLMWrapper(llm_client)
    embeddings = LangchainEmbeddingsWrapper(ProjectBGEEmbeddings())

    # 指标说明：
    # - faithfulness：答案是否忠实于检索上下文；
    # - answer_relevancy：答案是否切中用户问题；
    # - context_precision：排在前面的上下文是否更相关；
    # - context_recall：参考答案需要的信息是否被上下文召回；
    # - answer_correctness：模型答案与参考答案的整体正确性匹配程度。
    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        answer_correctness,
    ]
    return llm, embeddings, metrics


def _doc_to_context_text(doc: Any) -> str:
    """从当前项目可能出现的文档结构中提取文本内容。

    当前查询流程中，reranked_docs 主要是 dict，常见字段为 content。
    为了兼容网络搜索、LangChain Document 或后续结构变动，这里也尝试读取
    text、snippet、page_content。最终传给 RAGAS 的 contexts 必须是 list[str]。
    """
    if isinstance(doc, str):
        return doc.strip()
    if not isinstance(doc, dict):
        return ""

    for key in ("content", "text", "snippet", "page_content"):
        value = doc.get(key)
        if value:
            return str(value).strip()
    return ""


def step_3_run_pipeline(questions: List[str]) -> Dict[str, List[Any]]:
    """逐条调用当前 LangGraph 查询流程，收集实际答案和检索上下文。

    返回结构与 RAGAS 数据集字段对应：
    - answer：模型最终回答；
    - contexts：检索到并参与答案生成的上下文列表。
    """
    answers: List[str] = []
    contexts: List[List[str]] = []

    print(f"Start running query pipeline, total questions: {len(questions)}")

    for index, question in enumerate(questions, 1):
        # 使用 create_default_state 创建完整默认状态，再覆盖评估需要的字段。
        # 这样比手写 dict 更稳：后续 QueryGraphState 新增字段时，不容易遗漏默认值。
        input_state = create_default_state(
            original_query=question,
            # 每个问题使用独立 session/task，避免历史会话和任务缓存互相污染。
            session_id=f"eval_session_{uuid.uuid4().hex}",
            task_id=f"eval_task_{uuid.uuid4().hex}",
            # 评估阶段只需要最终答案，不需要 SSE 流式输出。
            is_stream=False,
            # RAGAS 通常评估单轮问答，所以这里显式清空历史。
            history=[],
            item_names=[],
        )

        try:
            print(f"[{index}/{len(questions)}] {question}")

            # 直接执行当前项目的查询图。返回值是最终 state。
            result_state = query_app.invoke(input_state) or {}

            # answer 是答案生成节点写入 state 的最终回答。
            answer = result_state.get("answer", "")
            answers.append(strip_image_suffix_for_eval(answer))

            # reranked_docs 是经过多路召回、RRF 融合、重排序后的上下文。
            # RAGAS 的 contexts 字段要求每个问题对应 list[str]。
            reranked_docs = result_state.get("reranked_docs", []) or []
            doc_texts = [
                text
                for text in (_doc_to_context_text(doc) for doc in reranked_docs)
                if text
            ]
            contexts.append(doc_texts)
        except Exception as exc:
            # 不中断整批评估：某个问题失败时，记录错误占位，继续评估后续问题。
            # 这样可以在 bad_cases.csv 中看到失败样本，而不是整次任务直接终止。
            print(f"Error processing question '{question}': {exc}")
            answers.append("Error generating response")
            contexts.append([])

    return {"answer": answers, "contexts": contexts}


def step_4_build_dataset(
    test_data: List[Dict[str, str]], pipeline_results: Dict[str, List[Any]]
) -> Any:
    """将测试样本和 Pipeline 结果组装成 RAGAS Dataset。

    RAGAS 需要的核心列：
    - question：用户问题；
    - answer：模型实际回答；
    - contexts：检索上下文，类型为 list[str]；
    - ground_truth：人工参考答案。
    """
    try:
        from datasets import Dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing evaluation dependency: datasets. Install requirements "
            "first, for example: pip install -r knowledge/requirements.txt"
        ) from exc

    questions = [item["question"] for item in test_data]
    ground_truths = [item["ground_truth"] for item in test_data]

    data_dict = {
        "question": questions,
        "answer": pipeline_results["answer"],
        "contexts": pipeline_results["contexts"],
        "ground_truth": ground_truths,
    }
    return Dataset.from_dict(data_dict)


def step_5_run_ragas_evaluation(dataset: Any, metrics, llm, embeddings):
    """执行 RAGAS 评估并返回评估结果对象。"""
    try:
        from ragas import evaluate
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing evaluation dependency: ragas. Install requirements first, "
            "for example: pip install -r knowledge/requirements.txt"
        ) from exc

    print("Start RAGAS evaluation...")
    return evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        # 单条数据或单个指标失败时不要抛出终止整批评估。
        # 失败项通常会以 NaN 形式出现在结果表中，便于后续排查。
        raise_exceptions=False,
    )


def step_6_export_results_and_bad_cases(
    results, metrics, bad_case_threshold: float = 0.5
):
    """导出完整评估结果，并按 answer_correctness 提取低分样本。

    输出文件：
    - eval_results.csv：完整逐条结果，末尾追加一行各指标平均值；
    - bad_cases.csv：answer_correctness 低于阈值或为 NaN 的样本。
    """
    print("\n========== Evaluation Results ==========")
    print(results)

    df = results.to_pandas()
    metric_names = [metric.name for metric in metrics]

    # 追加平均值行，方便直接打开 CSV 查看整体效果。
    # 非指标列保持空字符串，只在 question/user_input 列标记 average。
    avg_row = {col: "" for col in df.columns}
    if "question" in df.columns:
        avg_row["question"] = "average"
    elif "user_input" in df.columns:
        avg_row["user_input"] = "average"
    elif len(df.columns) > 0:
        avg_row[df.columns[0]] = "average"

    for metric in metric_names:
        if metric in df.columns:
            avg_row[metric] = pd.to_numeric(df[metric], errors="coerce").mean()

    df_to_export = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)
    output_file = CURRENT_DIR / "eval_results.csv"

    # utf-8-sig 方便 Windows Excel 直接打开中文不乱码。
    df_to_export.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"\nDetailed results saved to: {output_file}")

    bad_case_metric = "answer_correctness"
    if bad_case_metric not in df.columns:
        print(f"Skip bad case export: metric not found: {bad_case_metric}")
        return results

    print(
        f"\nExtracting bad cases where {bad_case_metric} < {bad_case_threshold}..."
    )

    # NaN 也算 bad case：通常表示评估过程失败、上下文为空或模型输出异常。
    scores = pd.to_numeric(df[bad_case_metric], errors="coerce")
    bad_cases_df = df[scores.lt(bad_case_threshold) | scores.isna()]

    if not bad_cases_df.empty:
        bad_cases_file = CURRENT_DIR / "bad_cases.csv"
        bad_cases_df.to_csv(bad_cases_file, index=False, encoding="utf-8-sig")
        print(f"Bad cases saved to: {bad_cases_file}")
    else:
        print(f"No bad cases found under threshold {bad_case_threshold}.")

    return results


def step_2_load_test_samples_from_csv(csv_path: str | Path) -> List[Dict[str, str]]:
    """从 qa_2.csv 加载评估样本。

    CSV 必须包含两列：
    - question：要提问给当前知识库系统的问题；
    - answer：人工参考答案，会映射为 RAGAS 的 ground_truth。
    """
    csv_path = Path(csv_path)
    test_samples: List[Dict[str, str]] = []

    if not csv_path.exists():
        print(f"Test data file not found: {csv_path}")
        return test_samples

    print(f"Loading test data from CSV: {csv_path}")
    try:
        # utf-8-sig 可兼容带 BOM 的 CSV，适合从 Excel 另存出来的文件。
        df_qa = pd.read_csv(csv_path, encoding="utf-8-sig")

        # 清理表头前后空格，避免出现 "question " 这种肉眼难发现的问题。
        df_qa.columns = [str(col).strip() for col in df_qa.columns]

        required_columns = {"question", "answer"}
        missing_columns = required_columns.difference(df_qa.columns)
        if missing_columns:
            raise ValueError(
                f"qa_2.csv missing required columns: {sorted(missing_columns)}"
            )

        for _, row in df_qa.iterrows():
            question = str(row["question"]).strip()
            answer = str(row["answer"]).strip()

            # 空问题没有评估意义，直接跳过。
            if not question or question.lower() == "nan":
                continue

            # RAGAS 中的参考答案字段叫 ground_truth。这里保留内部统一命名，
            # 后续 step_4_build_dataset 再写入 Dataset。
            test_samples.append(
                {
                    "question": question,
                    "ground_truth": "" if answer.lower() == "nan" else answer,
                }
            )

        print(f"Loaded {len(test_samples)} test samples.")
    except Exception as exc:
        print(f"Failed to read CSV: {exc}")

    return test_samples


def parse_args() -> argparse.Namespace:
    """解析命令行参数，方便临时指定 CSV 或 bad case 阈值。"""
    parser = argparse.ArgumentParser(description="Evaluate the knowledge query flow.")
    parser.add_argument(
        "--csv",
        default=str(CURRENT_DIR / "qa.csv"),
        help="Path to qa_2.csv. Defaults to knowledge/eval/qa.csv.",
    )
    parser.add_argument(
        "--bad-case-threshold",
        type=float,
        default=0.5,
        help="Threshold for exporting bad cases by answer_correctness.",
    )
    return parser.parse_args()


def main() -> None:
    """串联完整评估流程。"""
    args = parse_args()

    # step 1：初始化评估模型与指标。
    ragas_llm, ragas_embeddings, ragas_metrics = step_1_init_eval_components()

    # step 2：读取 qa_2.csv。默认路径就是 knowledge/eval/qa_2.csv。
    ragas_test_samples = step_2_load_test_samples_from_csv(args.csv)
    if not ragas_test_samples:
        raise SystemExit("No test samples loaded; evaluation aborted.")

    # step 3：逐条调用当前项目查询流程，拿到实际 answer 和 contexts。
    questions = [item["question"] for item in ragas_test_samples]
    pipeline_results = step_3_run_pipeline(questions)

    # step 4：组装成 RAGAS Dataset。
    ragas_dataset = step_4_build_dataset(ragas_test_samples, pipeline_results)

    # step 5：运行 RAGAS 指标。
    ragas_results = step_5_run_ragas_evaluation(
        dataset=ragas_dataset,
        metrics=ragas_metrics,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
    )

    # step 6：导出完整结果和低分样本。
    step_6_export_results_and_bad_cases(
        results=ragas_results,
        metrics=ragas_metrics,
        bad_case_threshold=args.bad_case_threshold,
    )


if __name__ == "__main__":
    main()
