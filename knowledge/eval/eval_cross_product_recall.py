"""第二层索引（item_name 过滤）跨产品误召回率评测脚本。

测试思路
--------
同一批带"正确商品"标注的问题，用完全相同的检索参数跑三组对照：

1. baseline（模拟没有第二层索引）：全库混合检索，不加 item_name 过滤；
2. filtered_gold（隔离过滤本身）：用人工标注的 gold 商品名加过滤；
3. filtered_pred（端到端）：用第二层索引自己识别出的商品名加过滤。

每条召回结果都带 Milvus 里的 `item_name` 标量字段，拿它和该问题的
gold 商品集合比对，就能自动判定这条 chunk 是不是"跨产品误召回"。

指标定义
--------
- 问题级跨产品误召回率（主指标）：
  至少召回 1 条非目标产品 chunk 的问题数 / 总问题数。
  这也是 260 条评测集里 6.8% -> 1.9% 最可能采用的口径
  （260 * 6.8% ≈ 18 条，260 * 1.9% ≈ 5 条）。
- chunk 级跨产品误召回率（辅助指标）：
  非目标产品 chunk 数 / 召回 chunk 总数。
- 商品名识别准确率：
  第二层确认出的商品名和 gold 完全一致 / 部分一致 / 认错 / 未确认的比例。

关键结论怎么读
--------------
- baseline 高、filtered_gold ≈ 0：说明第二层过滤本身有效；
- filtered_pred 的残余误召回 = 商品名识别错误带来的误召回；
- 所以 1.9% 的残余通常不是"过滤没生效"，而是"商品认错了"。

用法
----
    # 1) 先确认 Milvus 里真实的 item_name，避免 gold 名字写错
    python knowledge/eval/eval_cross_product_recall.py --list-items

    # 2) 跑完整评测（baseline + gold + 端到端）
    python knowledge/eval/eval_cross_product_recall.py \
        --qa knowledge/eval/cross_product_eval.csv \
        --topk 1,3,5,10 \
        --limit 20 \
        --mode all

    # 3) 只测检索过滤效果，不调 LLM
    python knowledge/eval/eval_cross_product_recall.py --mode both

    # 4) 没有 Milvus 时，先用内置假数据验证指标计算逻辑
    python knowledge/eval/eval_cross_product_recall.py --demo
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent

# eval.py 在 knowledge/eval 下，parents[1] 是 shopkeeper_brain 项目根目录。
# 直接执行子目录脚本时，手动把项目根加入 sys.path，保证可以 import knowledge.xxx。
PROJECT_ROOT = CURRENT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge.processor.query_process.config import get_config
from knowledge.utils.bge_m3_embedding_util import (
    generate_hybrid_embeddings,
    get_beg_m3_embedding_model,
)
from knowledge.utils.milvus_util import (
    create_hybrid_search_requests,
    execute_hybrid_search_query,
    get_milvus_client,
)

DEFAULT_QA = CURRENT_DIR / "cross_product_eval.csv"
DEFAULT_OUT_DIR = CURRENT_DIR / "cross_product_eval_result"

# 当 CSV 没写 target_item_names 时，用问题前缀兜底映射到本项目的真实 item_name。
# 注意：HAK180 有两本手册，它们属于同一个产品，不能互为"跨产品"。
PREFIX_TARGET_MAP: Dict[str, List[str]] = {
    # 当前库里同一份 RS-12 文档存在两个 item_name，都算同一商品。
    "数字万用表RS-12": ["RS PRO RS-12 型数字万用表", "数字万用表"],
    "HAK180烫金机": ["hak180使用说明书", "hak180产品安全手册"],
}


def normalize_name(value: Any) -> str:
    """归一化商品名：忽略大小写、空格、连字符，避免格式差异造成误判。"""
    text = str(value or "").strip().lower()
    return re.sub(r"[\s\-_—–]+", "", text)


def parse_targets(raw: str) -> List[str]:
    """target_item_names 支持用 | 或 ; 分隔多个同产品手册名。"""
    if not raw:
        return []
    return [part.strip() for part in re.split(r"[|;]", raw) if part.strip()]


def derive_targets_from_question(question: str) -> List[str]:
    """从 "数字万用表RS-12: xxxx" 这种前缀推导 gold 商品。"""
    match = re.match(r"^\s*([^:：]{1,60})[:：]", question)
    if not match:
        return []
    prefix = match.group(1).strip()
    return list(PREFIX_TARGET_MAP.get(prefix, []))


def load_qa(path: Path) -> List[Dict[str, Any]]:
    """读取评测集。必需 question；target_item_names 可选。"""
    if not path.exists():
        raise SystemExit(
            f"评测集不存在: {path}\n"
            f"请先准备 CSV，至少包含 question 列；推荐再加 target_item_names 列，"
            f"多个同产品手册用 | 分隔。"
        )

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "question" not in reader.fieldnames:
            raise SystemExit(f"CSV 缺少 question 列，实际列: {reader.fieldnames}")

        for index, row in enumerate(reader, 1):
            question = str(row.get("question") or "").strip()
            if not question:
                continue
            targets = parse_targets(str(row.get("target_item_names") or ""))
            if not targets:
                targets = derive_targets_from_question(question)
            rows.append(
                {
                    "qid": index,
                    "question": question,
                    "targets": targets,
                    "note": str(row.get("note") or "").strip(),
                }
            )
    return rows


def build_filter_expr(item_names: Sequence[str]) -> str:
    """构造 Milvus 精确匹配表达式，转义交给 json.dumps 处理。"""
    quoted = ", ".join(json.dumps(name, ensure_ascii=False) for name in item_names)
    return f"item_name in [{quoted}]"


def run_search(
    client,
    embedding_model,
    question: str,
    limit: int,
    item_names: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """对单个问题执行一次混合检索，返回统一结构的命中列表。"""
    embedding_result = generate_hybrid_embeddings(embedding_model, [question])
    if not embedding_result:
        return []

    expr = build_filter_expr(item_names) if item_names else None
    requests = create_hybrid_search_requests(
        dense_vector=embedding_result["dense"][0],
        sparse_vector=embedding_result["sparse"][0],
        expr=expr,
        limit=limit,
    )

    config = get_config()
    response = execute_hybrid_search_query(
        milvus_client=client,
        collection_name=config.chunks_collection,
        search_requests=requests,
        ranker_weights=(0.5, 0.5),
        norm_score=True,
        limit=limit,
        output_fields=["chunk_id", "content", "item_name"],
    )
    if not response or not response[0]:
        return []

    hits: List[Dict[str, Any]] = []
    for rank, hit in enumerate(response[0], 1):
        # pymilvus 2.6 的 Hit 对象用属性访问 id/distance/entity；
        # 旧版本/字典结构则用 key 访问。两种都兼容。
        if isinstance(hit, dict):
            chunk_id = hit.get("id")
            score = hit.get("distance")
            entity = hit.get("entity") or {}
        else:
            chunk_id = getattr(hit, "id", None)
            score = getattr(hit, "distance", None)
            entity = getattr(hit, "entity", {}) or {}

        hits.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "score": float(score) if score is not None else 0.0,
                "item_name": str(entity.get("item_name") or "").strip(),
                "content": str(entity.get("content") or "").strip(),
            }
        )
    return hits


def judge_hit(item_name: str, targets: Sequence[str], match_mode: str = "exact") -> Optional[int]:
    """返回 1=跨产品，0=同产品，None=无法判定（item_name 为空）。"""
    if not item_name:
        return None

    normalized_hit = normalize_name(item_name)
    normalized_targets = {normalize_name(target) for target in targets if target}

    if match_mode == "contains":
        same = any(
            target and (target in normalized_hit or normalized_hit in target)
            for target in normalized_targets
        )
    else:
        same = normalized_hit in normalized_targets
    return 0 if same else 1


def predict_item_names(
    qa_rows: Sequence[Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    """跑第二层索引自己的商品识别（LLM 抽取 + 向量对齐），不依赖 Mongo 历史。

    返回 qid -> {llm_item_names, confirmed, options}。
    """
    from knowledge.processor.query_process.nodes.item_name_confirm_node import (
        ItemNameAligner,
        ItemNameExtractor,
    )

    extractor = ItemNameExtractor()
    aligner = ItemNameAligner()
    predictions: Dict[int, Dict[str, Any]] = {}

    print("\n开始跑第二层索引的商品名识别（LLM + 向量对齐）...")
    for index, item in enumerate(qa_rows, 1):
        question = item["question"]
        try:
            extracted = extractor.extract_item_name(question, "")
            llm_item_names = extracted.get("item_names") or []
            if llm_item_names:
                confirmed, options = aligner.match_align_filter(llm_item_names)
            else:
                confirmed, options = [], []
            predictions[item["qid"]] = {
                "llm_item_names": llm_item_names,
                "confirmed": confirmed,
                "options": options,
            }
            print(
                f"[{index}/{len(qa_rows)}] llm={llm_item_names} "
                f"confirmed={confirmed} options={options}"
            )
        except Exception as exc:
            predictions[item["qid"]] = {
                "llm_item_names": [],
                "confirmed": [],
                "options": [],
                "error": str(exc),
            }
            print(f"[{index}/{len(qa_rows)}] 识别失败: {exc}")

    return predictions


def judge_item_confirm(
    confirmed: Sequence[str],
    targets: Sequence[str],
    options: Optional[Sequence[str]] = None,
) -> str:
    """判定第二层商品识别结果：exact / overlap / wrong / clarify / rejected。"""
    if not confirmed:
        return "clarify" if options else "rejected"
    normalized_confirmed = {normalize_name(name) for name in confirmed if name}
    normalized_targets = {normalize_name(name) for name in targets if name}
    if normalized_confirmed == normalized_targets:
        return "exact"
    if normalized_confirmed & normalized_targets:
        return "overlap"
    return "wrong"


def collect_records(
    qa_rows: Iterable[Dict[str, Any]],
    client,
    embedding_model,
    modes: Sequence[str],
    limit: int,
    match_mode: str,
    predictions: Optional[Dict[int, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """逐问题、逐模式跑检索，产出逐条命中明细。

    modes:
    - baseline: 不加 item_name 过滤（模拟没有第二层索引）
    - filtered_gold: 用人工标注的 gold 商品名过滤（隔离过滤本身的效果）
    - filtered_pred: 用第二层索引预测出的商品名过滤（端到端效果）
    """
    records: List[Dict[str, Any]] = []
    qa_rows = list(qa_rows)
    predictions = predictions or {}

    for index, item in enumerate(qa_rows, 1):
        question = item["question"]
        targets = item["targets"]
        prediction = predictions.get(item["qid"], {})
        print(f"[{index}/{len(qa_rows)}] {question[:60]}")

        for mode in modes:
            if mode == "baseline":
                item_names = None
            elif mode == "filtered_gold":
                item_names = targets
            elif mode == "filtered_pred":
                item_names = prediction.get("confirmed") or []
            else:
                raise ValueError(f"未知模式: {mode}")

            if mode in {"filtered_gold", "filtered_pred"} and not item_names:
                # 没有确认出商品名时，线上流程会走澄清/拒答，不发生检索。
                print(f"    跳过 {mode}：没有可用的商品名（线上会先澄清）")
                continue

            hits = run_search(
                client=client,
                embedding_model=embedding_model,
                question=question,
                limit=limit,
                item_names=item_names,
            )
            if mode == "filtered_gold" and not hits:
                print("    [警告] filtered_gold 0 命中：gold 商品名可能和 Milvus 的 item_name 不一致")

            for hit in hits:
                records.append(
                    {
                        "mode": mode,
                        "qid": item["qid"],
                        "question": question,
                        "targets": "|".join(targets),
                        "predicted": "|".join(item_names or []),
                        "rank": hit["rank"],
                        "chunk_id": hit["chunk_id"],
                        "item_name": hit["item_name"],
                        "is_cross_product": judge_hit(hit["item_name"], targets, match_mode),
                        "score": hit["score"],
                        "content": hit["content"][:120].replace("\n", " "),
                    }
                )
    return records


def compute_summary(
    records: Sequence[Dict[str, Any]],
    ks: Sequence[int],
    all_qids: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    """按 mode + top-k 汇总问题级和 chunk 级误召回率。

    all_qids 必须包含所有参与评测的问题（包括被澄清/拒答、没有命中记录的
    问题），否则端到端模式会漏掉"零命中"的问题，导致误召回率被高估。
    """
    summary: List[Dict[str, Any]] = []

    modes = sorted({record["mode"] for record in records})
    for mode in modes:
        mode_records = [record for record in records if record["mode"] == mode]
        qids = sorted(set(all_qids)) if all_qids is not None else sorted(
            {record["qid"] for record in mode_records}
        )

        for k in ks:
            total_hits = 0
            cross_hits = 0
            unknown_hits = 0
            queries_with_hits = 0
            contaminated_queries = 0

            for qid in qids:
                hits = sorted(
                    (record for record in mode_records if record["qid"] == qid),
                    key=lambda record: record["rank"],
                )[:k]
                if not hits:
                    continue

                queries_with_hits += 1
                total_hits += len(hits)
                cross_hits += sum(1 for hit in hits if hit["is_cross_product"] == 1)
                unknown_hits += sum(1 for hit in hits if hit["is_cross_product"] is None)
                if any(hit["is_cross_product"] == 1 for hit in hits):
                    contaminated_queries += 1

            summary.append(
                {
                    "mode": mode,
                    "k": k,
                    "queries": len(qids),
                    "queries_with_hits": queries_with_hits,
                    "total_hits": total_hits,
                    "cross_chunks": cross_hits,
                    "cross_chunk_rate": round(cross_hits / total_hits, 4) if total_hits else 0.0,
                    "cross_queries": contaminated_queries,
                    "cross_query_rate": round(contaminated_queries / len(qids), 4) if qids else 0.0,
                    "unknown_hits": unknown_hits,
                }
            )
    return summary


def write_outputs(
    records: Sequence[Dict[str, Any]],
    summary: Sequence[Dict[str, Any]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "cross_product_details.csv"
    summary_path = out_dir / "cross_product_summary.csv"

    detail_fields = [
        "mode", "qid", "question", "targets", "predicted", "rank", "chunk_id",
        "item_name", "is_cross_product", "score", "content",
    ]
    with details_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(records)

    summary_fields = [
        "mode", "k", "queries", "queries_with_hits", "total_hits",
        "cross_chunks", "cross_chunk_rate", "cross_queries",
        "cross_query_rate", "unknown_hits",
    ]
    with summary_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)

    return details_path, summary_path


def print_summary(summary: Sequence[Dict[str, Any]]) -> None:
    print("\n" + "=" * 96)
    print("跨产品误召回率汇总（cross_query_rate 为主指标）")
    print("=" * 96)
    header = (
        f"{'mode':<10}{'top-k':>6}{'问题数':>8}{'有命中':>8}"
        f"{'chunk总数':>11}{'跨产品chunk':>13}{'chunk级':>10}"
        f"{'跨产品问题':>12}{'问题级':>10}"
    )
    print(header)
    print("-" * 96)
    for row in summary:
        print(
            f"{row['mode']:<10}{row['k']:>6}{row['queries']:>8}{row['queries_with_hits']:>8}"
            f"{row['total_hits']:>11}{row['cross_chunks']:>13}"
            f"{row['cross_chunk_rate'] * 100:>9.2f}%"
            f"{row['cross_queries']:>12}{row['cross_query_rate'] * 100:>9.2f}%"
        )
    print("=" * 96)


def print_item_confirm_summary(
    qa_rows: Sequence[Dict[str, Any]],
    predictions: Dict[int, Dict[str, Any]],
    out_dir: Path,
) -> None:
    """打印第二层商品名识别的准确率，以及识别错误的问题明细。"""
    if not predictions:
        return

    counts = {"exact": 0, "overlap": 0, "wrong": 0, "clarify": 0, "rejected": 0}
    errors = sum(1 for prediction in predictions.values() if prediction.get("error"))
    rows: List[Dict[str, Any]] = []
    for item in qa_rows:
        prediction = predictions.get(item["qid"], {})
        confirmed = prediction.get("confirmed") or []
        options = prediction.get("options") or []
        verdict = judge_item_confirm(confirmed, item["targets"], options)
        counts[verdict] += 1
        rows.append(
            {
                "qid": item["qid"],
                "question": item["question"],
                "targets": "|".join(item["targets"]),
                "llm_item_names": "|".join(prediction.get("llm_item_names") or []),
                "confirmed": "|".join(confirmed),
                "options": "|".join(options),
                "verdict": verdict,
                "error": prediction.get("error", ""),
            }
        )

    total = len(qa_rows)
    print("\n" + "=" * 96)
    print("第二层索引商品名识别结果（相对人工 gold 标注）")
    print("=" * 96)
    if errors:
        print(f"[警告] {errors}/{total} 条商品名识别调用失败（LLM/API 或 Milvus 异常），结果不可信")
    print(f"总问题数: {total}")
    print(f"  完全正确 exact  : {counts['exact']:>3} ({counts['exact'] / total * 100:.1f}%)")
    print(f"  部分正确 overlap: {counts['overlap']:>3} ({counts['overlap'] / total * 100:.1f}%)")
    print(f"  认错   wrong    : {counts['wrong']:>3} ({counts['wrong'] / total * 100:.1f}%)")
    print(f"  触发澄清 clarify: {counts['clarify']:>3} ({counts['clarify'] / total * 100:.1f}%)")
    print(f"  识别失败 rejected: {counts['rejected']:>2} ({counts['rejected'] / total * 100:.1f}%)")

    bad_rows = [row for row in rows if row["verdict"] in {"wrong", "overlap"}]
    if bad_rows:
        print("\n识别错误/部分正确的问题：")
        for row in bad_rows:
            print(
                f"  q{row['qid']} [{row['verdict']}] gold={row['targets']} "
                f"confirmed={row['confirmed'] or '(空)'} llm={row['llm_item_names'] or '(空)'}"
            )

    output_path = out_dir / "item_confirm_details.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "qid", "question", "targets", "llm_item_names",
                "confirmed", "options", "verdict", "error",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n商品名识别明细: {output_path}")
    print("=" * 96)


def list_item_names() -> None:
    """从商品名集合里打印真实 item_name，作为评测集 gold 的对照。"""
    config = get_config()
    client = get_milvus_client()
    if client is None:
        raise SystemExit("Milvus 客户端创建失败，请检查 MILVUS_URL 和服务状态")

    collection = config.item_name_collection
    if not collection:
        raise SystemExit("未配置 ITEM_NAME_COLLECTION")

    rows = None
    last_error: Optional[Exception] = None
    for filter_expr in ("", "pk != ''"):
        try:
            rows = client.query(
                collection_name=collection,
                filter=filter_expr,
                output_fields=["item_name"],
                limit=2000,
            )
            break
        except Exception as exc:  # 不同 Milvus 版本对空 filter 的支持不一致
            last_error = exc
    if rows is None:
        raise SystemExit(f"查询 {collection} 失败: {last_error}")

    names = sorted({str(row.get("item_name") or "").strip() for row in rows if row.get("item_name")})
    print(f"集合 {collection} 共 {len(names)} 个 item_name：")
    for name in names:
        print("  ", name)


def run_demo() -> None:
    """不依赖 Milvus/GPU，用假数据验证指标计算和导出逻辑。"""
    demo_records: List[Dict[str, Any]] = []
    demo_rows = [
        {"qid": 1, "question": "RS-12 数字万用表怎么测电压？", "targets": ["RS-12 数字万用表"]},
        {"qid": 2, "question": "HAK180 烫金机怎么清洁？", "targets": ["hak180使用说明书", "hak180产品安全手册"]},
    ]
    fake_hits = {
        ("baseline", 1): [
            ("RS-12 数字万用表", 0.91),
            ("HUAWEI MateStation B515 用户手册", 0.62),
            ("hak180使用说明书", 0.58),
        ],
        ("filtered", 1): [
            ("RS-12 数字万用表", 0.91),
            ("RS-12 数字万用表", 0.88),
        ],
        ("baseline", 2): [
            ("hak180产品安全手册", 0.83),
            ("HUAWEI MateStation S 12代酷睿版 用户指南", 0.55),
        ],
        ("filtered", 2): [
            ("hak180产品安全手册", 0.83),
            ("hak180使用说明书", 0.79),
        ],
    }

    for row in demo_rows:
        for mode in ("baseline", "filtered"):
            for rank, (item_name, score) in enumerate(fake_hits[(mode, row["qid"])], 1):
                demo_records.append(
                    {
                        "mode": mode,
                        "qid": row["qid"],
                        "question": row["question"],
                        "targets": "|".join(row["targets"]),
                        "rank": rank,
                        "chunk_id": f"demo-{mode}-{row['qid']}-{rank}",
                        "item_name": item_name,
                        "is_cross_product": judge_hit(item_name, row["targets"]),
                        "score": score,
                        "content": "demo content",
                    }
                )

    summary = compute_summary(demo_records, ks=[1, 3], all_qids=[1, 2])
    print_summary(summary)
    details_path, summary_path = write_outputs(demo_records, summary, DEFAULT_OUT_DIR / "demo")
    print(f"\n明细: {details_path}")
    print(f"汇总: {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="评测第二层索引（item_name 过滤）的跨产品误召回率"
    )
    parser.add_argument("--qa", default=str(DEFAULT_QA), help="评测集 CSV 路径")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="结果输出目录")
    parser.add_argument("--limit", type=int, default=20, help="每路检索候选数，默认 20")
    parser.add_argument(
        "--topk",
        default="1,3,5,10",
        help="要统计的 top-k 列表，逗号分隔，默认 1,3,5,10",
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "gold", "pred", "both", "all"],
        default="all",
        help=(
            "baseline=不加过滤；gold=用 gold 商品名过滤；"
            "pred=用第二层预测的商品名过滤（端到端）；"
            "both=baseline+gold；all=三种都跑（默认）"
        ),
    )
    parser.add_argument(
        "--match-mode",
        choices=["exact", "contains"],
        default="exact",
        help="商品名匹配方式，默认 exact（归一化后完全相等）",
    )
    parser.add_argument(
        "--list-items",
        action="store_true",
        help="只打印 Milvus 商品名集合里的 item_name，不跑评测",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="用内置假数据跑一遍，验证指标计算逻辑",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.demo:
        run_demo()
        return

    if args.list_items:
        list_item_names()
        return

    qa_rows = load_qa(Path(args.qa))
    if not qa_rows:
        raise SystemExit("评测集为空")

    missing_targets = [row["qid"] for row in qa_rows if not row["targets"]]
    if missing_targets:
        print(f"[警告] 以下问题没有 gold 商品名，将只能跑 baseline: {missing_targets}")

    client = get_milvus_client()
    if client is None:
        raise SystemExit("Milvus 客户端创建失败，请检查 MILVUS_URL 和服务状态")

    config = get_config()
    if not client.has_collection(config.chunks_collection):
        raise SystemExit(f"Milvus 集合不存在: {config.chunks_collection}")

    embedding_model = get_beg_m3_embedding_model()
    if embedding_model is None:
        raise SystemExit("BGE-M3 嵌入模型加载失败，请检查 BGE_M3_PATH / BGE_DEVICE")

    ks = sorted({int(k) for k in args.topk.split(",") if k.strip()})
    if not ks:
        raise SystemExit("--topk 不能为空")
    limit = max(args.limit, max(ks))

    mode_map = {
        "baseline": ["baseline"],
        "gold": ["filtered_gold"],
        "pred": ["filtered_pred"],
        "both": ["baseline", "filtered_gold"],
        "all": ["baseline", "filtered_gold", "filtered_pred"],
    }
    modes = mode_map[args.mode]

    predictions: Dict[int, Dict[str, Any]] = {}
    if "filtered_pred" in modes:
        predictions = predict_item_names(qa_rows)
        print_item_confirm_summary(qa_rows, predictions, Path(args.out_dir))

    records = collect_records(
        qa_rows, client, embedding_model, modes, limit, args.match_mode, predictions
    )
    summary = compute_summary(records, ks, [row["qid"] for row in qa_rows])

    print_summary(summary)
    details_path, summary_path = write_outputs(records, summary, Path(args.out_dir))
    print(f"\n逐条明细: {details_path}")
    print(f"汇总结果: {summary_path}")


if __name__ == "__main__":
    main()
