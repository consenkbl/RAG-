"""分阶段检索评测：dense only → hybrid → +HyDE → +KG → RRF → Rerank。

用法示例：
    # 先用少量题冒烟
    python knowledge/eval/eval_stage_retrieval.py --qids 1-3 --stages dense,hybrid,rrf,rerank

    # 全量六阶段、两种过滤模式
    python knowledge/eval/eval_stage_retrieval.py --stages dense,hybrid,hyde,kg,rrf,rerank \
        --filter-modes none,gold --topk 5,10 --limit 30

产物：
    knowledge/eval/stage_result/stage_details.csv
    knowledge/eval/stage_result/stage_summary.csv
    knowledge/eval/stage_result/cache/*.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import HumanMessage, SystemMessage

from knowledge.processor.query_process.config import get_config
from knowledge.prompts.query.query_prompt import USER_HYDE_PROMPT_TEMPLATE
from knowledge.utils.bge_m3_embedding_util import (
    generate_hybrid_embeddings,
    get_beg_m3_embedding_model,
)
from knowledge.utils.bge_rerank_util import get_reranker_model
from knowledge.utils.llm_client_util import get_llm_client
from knowledge.utils.milvus_util import (
    create_hybrid_search_requests,
    execute_hybrid_search_query,
    get_milvus_client,
)

DEFAULT_QA = CURRENT_DIR / "cross_product_eval_260_draft.csv"
DEFAULT_OUT = CURRENT_DIR / "stage_result"
RS12_ITEM = "RS PRO RS-12 型数字万用表"
FLUKE_ITEM = "Fluke 15B+/17B+/18B+ 数字万用表"


def norm(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", str(text or ""))
    return re.sub(r"\s+", "", text).lower()


def split_items(value: str) -> List[str]:
    return [x.strip() for x in re.split(r"[|;]", str(value or "")) if x.strip()]


def parse_hits(raw_hits: Any, limit: int) -> List[Dict[str, Any]]:
    """把 pymilvus Hit 列表统一成 dict。"""
    if not raw_hits:
        return []
    hits: List[Dict[str, Any]] = []
    for rank, hit in enumerate(raw_hits, 1):
        if isinstance(hit, dict):
            chunk_id = hit.get("id") or hit.get("chunk_id")
            score = hit.get("distance")
            entity = hit.get("entity") or {}
        else:
            chunk_id = getattr(hit, "id", None)
            score = getattr(hit, "distance", None)
            entity = getattr(hit, "entity", {}) or {}
        content = str(entity.get("content") or "").strip()
        if not content:
            continue
        hits.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "score": float(score) if score is not None else None,
                "item_name": str(entity.get("item_name") or "").strip(),
                "title": str(entity.get("title") or "").strip(),
                "content": content,
            }
        )
        if len(hits) >= limit:
            break
    return hits


def expr_for(items: Sequence[str]) -> Optional[str]:
    if not items:
        return None
    quoted = ", ".join(json.dumps(x, ensure_ascii=False) for x in items)
    return f"item_name in [{quoted}]"


def dense_search(client, model, query: str, items: Sequence[str], limit: int) -> List[Dict[str, Any]]:
    emb = generate_hybrid_embeddings(model, [query])
    if not emb:
        return []
    config = get_config()
    res = client.search(
        collection_name=config.chunks_collection,
        data=[emb["dense"][0]],
        anns_field="dense_vector",
        search_params={"metric_type": "COSINE"},
        limit=limit,
        filter=expr_for(items) or "",
        output_fields=["chunk_id", "content", "item_name", "title"],
    )
    return parse_hits(res[0] if res else [], limit)


def hybrid_search(
    client, model, query: str, items: Sequence[str], limit: int
) -> List[Dict[str, Any]]:
    emb = generate_hybrid_embeddings(model, [query])
    if not emb:
        return []
    config = get_config()
    reqs = create_hybrid_search_requests(
        dense_vector=emb["dense"][0],
        sparse_vector=emb["sparse"][0],
        expr=expr_for(items),
        limit=limit,
    )
    res = execute_hybrid_search_query(
        milvus_client=client,
        collection_name=config.chunks_collection,
        search_requests=reqs,
        ranker_weights=(0.5, 0.5),
        norm_score=True,
        limit=limit,
        output_fields=["chunk_id", "content", "item_name", "title"],
    )
    return parse_hits(res[0] if res else [], limit)


def hyde_search(
    client, model, query: str, items: Sequence[str], limit: int, filter_mode: str
) -> List[Dict[str, Any]]:
    llm = get_llm_client()
    if llm is None:
        return []
    hint = items if filter_mode == "gold" else ["数字万用表"]
    system_prompt = f"您是一位{hint}的技术文档领域专家，主要擅长编写技术文档、操作手册、文档规格说明"
    user_prompt = USER_HYDE_PROMPT_TEMPLATE.format(item_hint=hint, rewritten_query=query)
    try:
        response = llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        hy_doc = str(getattr(response, "content", "") or "").strip()
    except Exception:
        return []
    if not hy_doc:
        return []
    return hybrid_search(client, model, f"{query}\n{hy_doc}", items, limit)


def kg_search(query: str, items: Sequence[str]) -> List[Dict[str, Any]]:
    """调用现有 KG 节点；失败时返回空，避免整批评测中断。"""
    try:
        from knowledge.processor.query_process.nodes.kg_search_node import (
            KnowledgeGraphSearchNode,
        )

        node = KnowledgeGraphSearchNode()
        result = node.process({"rewritten_query": query, "item_names": list(items)}) or {}
        kg_chunks = result.get("kg_chunks") or []
        hits: List[Dict[str, Any]] = []
        for rank, item in enumerate(kg_chunks, 1):
            entity = item.get("entity") if isinstance(item, dict) else None
            if not entity:
                continue
            hits.append(
                {
                    "rank": rank,
                    "chunk_id": entity.get("chunk_id"),
                    "score": None,
                    "item_name": str(entity.get("item_name") or "").strip(),
                    "title": str(entity.get("title") or "").strip(),
                    "content": str(entity.get("content") or "").strip(),
                }
            )
        return hits
    except Exception as exc:
        print(f"    [warn] KG failed: {exc}")
        return []


def dedupe_hits(route: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for hit in route:
        cid = str(hit.get("chunk_id"))
        if cid in seen:
            continue
        seen.add(cid)
        out.append(hit)
    return out


def rrf_merge(routes: Sequence[Tuple[List[Dict[str, Any]], float]], k: int = 60, limit: int = 30) -> List[Dict[str, Any]]:
    scores: Dict[str, float] = defaultdict(float)
    data: Dict[str, Dict[str, Any]] = {}
    for route, weight in routes:
        for rank, hit in enumerate(route, 1):
            cid = str(hit.get("chunk_id"))
            if not cid:
                continue
            scores[cid] += weight / (k + rank)
            data.setdefault(cid, hit)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    out = []
    for rank, (cid, score) in enumerate(ordered, 1):
        item = dict(data[cid])
        item["rank"] = rank
        item["score"] = score
        out.append(item)
    return out


def rerank(query: str, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not hits:
        return []
    model = get_reranker_model()
    if model is None:
        return hits
    try:
        scores = model.compute_score([(query, hit["content"]) for hit in hits])
        ranked = sorted(
            [{**hit, "score": float(score)} for hit, score in zip(hits, scores)],
            key=lambda x: x["score"],
            reverse=True,
        )
    except Exception as exc:
        print(f"    [warn] rerank failed: {exc}")
        return hits

    config = get_config()
    upper = min(config.rerank_max_top_k, len(ranked))
    lower = min(config.rerank_min_top_k, upper)
    cutoff = upper
    for i in range(lower - 1, upper - 1):
        if i + 1 >= len(ranked):
            break
        current, nxt = ranked[i].get("score"), ranked[i + 1].get("score")
        if current is None or nxt is None:
            continue
        abs_gap = current - nxt
        rel_gap = abs_gap / (abs(current) + 1e-6)
        if abs_gap >= config.rerank_gap_abs or rel_gap >= config.rerank_gap_ratio:
            cutoff = i + 1
            break
    return ranked[:cutoff]


def is_gold(hit: Dict[str, Any], row: Dict[str, str]) -> bool:
    gold_id = str(row.get("gold_chunk_id") or "").strip()
    if gold_id and str(hit.get("chunk_id")) == gold_id:
        return True
    quote = norm(row.get("gold_evidence_quote", ""))
    if quote and quote in norm(hit.get("content", "")):
        return True
    title = norm(row.get("gold_evidence_title", ""))
    if title and title in norm(hit.get("title", "")):
        return True
    return False


def is_cross(hit: Dict[str, Any], target_items: Sequence[str]) -> bool:
    item = norm(hit.get("item_name", ""))
    if not item:
        return False
    targets = {norm(x) for x in target_items}
    return item not in targets


def run_one(
    row: Dict[str, str],
    client,
    model,
    stages: Sequence[str],
    filter_mode: str,
    limit: int,
) -> Dict[str, List[Dict[str, Any]]]:
    query = row["question"]
    targets = split_items(row.get("target_item_names", ""))
    if filter_mode == "gold" and not targets:
        return {stage: [] for stage in stages}
    items = targets if filter_mode == "gold" else []
    kg_items = targets if filter_mode == "gold" else [RS12_ITEM, FLUKE_ITEM]

    results: Dict[str, List[Dict[str, Any]]] = {}
    hybrid_hits: List[Dict[str, Any]] = []
    hyde_hits: List[Dict[str, Any]] = []
    kg_hits: List[Dict[str, Any]] = []

    if "dense" in stages:
        results["dense"] = dense_search(client, model, query, items, limit)
    if "hybrid" in stages or "rrf" in stages or "rerank" in stages:
        hybrid_hits = hybrid_search(client, model, query, items, limit)
        results["hybrid"] = hybrid_hits
    if "hyde" in stages or "rrf" in stages or "rerank" in stages:
        hyde_hits = hyde_search(client, model, query, items, limit, filter_mode)
        results["hyde"] = hyde_hits
    if "kg" in stages or "rrf" in stages or "rerank" in stages:
        kg_hits = kg_search(query, kg_items)
        results["kg"] = kg_hits

    # 累计阶段：+HyDE = hybrid ∪ hyde；+KG = 上一步 ∪ kg
    merged_hyde = dedupe_hits(hybrid_hits + hyde_hits)
    merged_kg = dedupe_hits(merged_hyde + kg_hits)
    if "hyde" in stages:
        results["hyde"] = merged_hyde
    if "kg" in stages:
        results["kg"] = merged_kg

    if "rrf" in stages or "rerank" in stages:
        rrf_hits = rrf_merge(
            [(hybrid_hits, 1.0), (hyde_hits, 1.0), (kg_hits, 0.7)], k=60, limit=limit
        )
        results["rrf"] = rrf_hits
        if "rerank" in stages:
            results["rerank"] = rerank(query, rrf_hits)

    return results


def summarize(rows: List[Dict[str, str]], details: List[Dict[str, Any]], ks: Sequence[int]) -> List[Dict[str, Any]]:
    summary = []
    keys = sorted({(d["stage"], d["filter_mode"]) for d in details})
    qids_all = [str(r["qid"]) for r in rows]
    answerable_qids = {str(r["qid"]) for r in rows if str(r.get("answerable")) == "1"}
    for stage, mode in keys:
        stage_details = [d for d in details if d["stage"] == stage and d["filter_mode"] == mode]
        for k in ks:
            total_hits = cross_hits = 0
            queries_with_hits = 0
            cross_queries = 0
            answerable = 0
            recall_hits = 0
            for qid in qids_all:
                q_details = sorted(
                    [d for d in stage_details if d["qid"] == qid], key=lambda x: x["rank"]
                )[:k]
                if not q_details:
                    if qid in answerable_qids:
                        answerable += 1
                    continue
                queries_with_hits += 1
                total_hits += len(q_details)
                cross = sum(1 for d in q_details if d["is_cross"] == 1)
                cross_hits += cross
                if cross:
                    cross_queries += 1
                if qid in answerable_qids:
                    answerable += 1
                    if any(d["is_gold"] == 1 for d in q_details):
                        recall_hits += 1

            summary.append(
                {
                    "stage": stage,
                    "filter_mode": mode,
                    "k": k,
                    "queries": len(qids_all),
                    "queries_with_hits": queries_with_hits,
                    "answerable_queries": answerable,
                    "evidence_recall": round(recall_hits / answerable, 4) if answerable else 0.0,
                    "total_hits": total_hits,
                    "cross_chunks": cross_hits,
                    "cross_chunk_rate": round(cross_hits / total_hits, 4) if total_hits else 0.0,
                    "cross_queries": cross_queries,
                    "cross_query_rate": round(cross_queries / len(qids_all), 4)
                    if qids_all
                    else 0.0,
                }
            )
    return summary


def parse_qids(value: str) -> Optional[set]:
    if not value:
        return None
    out = set()
    for part in value.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="分阶段检索评测")
    parser.add_argument("--qa", default=str(DEFAULT_QA))
    parser.add_argument("--stages", default="dense,hybrid,rrf,rerank")
    parser.add_argument("--filter-modes", default="none,gold")
    parser.add_argument("--topk", default="5,10")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--qids", default="")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    qa_path = Path(args.qa)
    with qa_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("QA CSV 为空")

    selected_qids = parse_qids(args.qids)
    if selected_qids:
        rows = [r for r in rows if int(r["qid"]) in selected_qids]

    stages = [x.strip() for x in args.stages.split(",") if x.strip()]
    filter_modes = [x.strip() for x in args.filter_modes.split(",") if x.strip()]
    ks = sorted({int(x) for x in args.topk.split(",") if x.strip()})

    client = get_milvus_client()
    model = get_beg_m3_embedding_model()
    if client is None or model is None:
        raise SystemExit("Milvus 或 BGE-M3 初始化失败")

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    details: List[Dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        qid = str(row["qid"])
        print(f"[{index}/{len(rows)}] q{qid} {row['question'][:60]}")
        targets = split_items(row.get("target_item_names", ""))
        for mode in filter_modes:
            cache_file = cache_dir / f"q{qid}_{mode}.json"
            if cache_file.exists() and not args.no_cache:
                stage_results = json.loads(cache_file.read_text(encoding="utf-8"))
            else:
                stage_results = run_one(row, client, model, stages, mode, args.limit)
                cache_file.write_text(
                    json.dumps(stage_results, ensure_ascii=False), encoding="utf-8"
                )
            for stage, hits in stage_results.items():
                if stage.endswith("_union"):
                    continue
                for rank, hit in enumerate(hits, 1):
                    details.append(
                        {
                            "qid": qid,
                            "stage": stage,
                            "filter_mode": mode,
                            "rank": rank,
                            "chunk_id": hit.get("chunk_id"),
                            "item_name": hit.get("item_name", ""),
                            "title": hit.get("title", ""),
                            "score": hit.get("score"),
                            "is_gold": 1 if is_gold(hit, row) else 0,
                            "is_cross": 1 if is_cross(hit, targets) else 0,
                            "content": str(hit.get("content", ""))[:160].replace("\n", " "),
                        }
                    )

    details_path = out_dir / "stage_details.csv"
    with details_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(details[0].keys()))
        writer.writeheader()
        writer.writerows(details)

    summary = summarize(rows, details, ks)
    summary_path = out_dir / "stage_summary.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("\n=== stage summary ===")
    for item in summary:
        print(
            f"{item['stage']:<10} {item['filter_mode']:<5} k={item['k']:<3} "
            f"recall={item['evidence_recall']:.2%} "
            f"cross_q={item['cross_query_rate']:.2%} "
            f"cross_chunk={item['cross_chunk_rate']:.2%}"
        )
    print(f"\n明细: {details_path}")
    print(f"汇总: {summary_path}")


if __name__ == "__main__":
    main()
