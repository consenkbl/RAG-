"""生成双商品跨产品误召回评测集（260 条草稿）。

用法：
    python knowledge/eval/build_eval_set.py generate --product rs12 --per-source 5
    python knowledge/eval/build_eval_set.py generate --product fluke --per-source 6
    python knowledge/eval/build_eval_set.py generate --product unanswerable --per-product 30
    python knowledge/eval/build_eval_set.py select

产物：
    knowledge/eval/eval_candidates_rs12.json
    knowledge/eval/eval_candidates_fluke.json
    knowledge/eval/eval_candidates_unanswerable.json
    knowledge/eval/cross_product_eval_260_draft.csv
    knowledge/eval/eval_generation_report.json
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge.utils.llm_client_util import get_llm_client

RS12_SOURCE = CURRENT_DIR / "source_rs12_chunks.json"
FLUKE_SOURCE = CURRENT_DIR / "source_fluke_pages.json"
CAND_RS12 = CURRENT_DIR / "eval_candidates_rs12.json"
CAND_FLUKE = CURRENT_DIR / "eval_candidates_fluke.json"
CAND_UNANSWERABLE = CURRENT_DIR / "eval_candidates_unanswerable.json"
DRAFT_CSV = CURRENT_DIR / "cross_product_eval_260_draft.csv"
REPORT_JSON = CURRENT_DIR / "eval_generation_report.json"

RS12_ITEM = "RS PRO RS-12 型数字万用表"
FLUKE_ITEM = "Fluke 15B+/17B+/18B+ 数字万用表"

ALLOWED_TYPES = {"spec", "procedure", "safety", "maintenance", "multi_hop"}
ALLOWED_DIFF = {"easy", "medium", "hard"}

TARGET = {
    "RS-12": {"total": 130, "answerable": 112, "unanswerable": 18},
    "Fluke": {"total": 130, "answerable": 113, "unanswerable": 17},
}
TYPE_TARGET = {
    "RS-12": {"spec": 28, "procedure": 34, "safety": 22, "maintenance": 17, "multi_hop": 11},
    "Fluke": {"spec": 28, "procedure": 34, "safety": 23, "maintenance": 17, "multi_hop": 11},
}
UNANSWERABLE_TARGET = {
    "RS-12": {"feature_absent": 7, "parameter_absent": 5, "procedure_absent": 4, "policy_absent": 2},
    "Fluke": {"feature_absent": 7, "parameter_absent": 5, "procedure_absent": 3, "policy_absent": 2},
}


def normalize_space(text: str) -> str:
    """去掉空白，便于逐字证据校验。"""
    return re.sub(r"\s+", "", str(text or ""))


def normalize_question(text: str) -> str:
    """问题去重用的归一化。"""
    return re.sub(r"[\s，。？！、,.?!:：;；“”\"'（）()\[\]【】]+", "", str(text or "")).lower()


def parse_json_items(content: str) -> List[Dict[str, Any]]:
    """兼容模型返回数组 / {"items": [...]} / JSON 代码块。"""
    text = str(content or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except Exception:
        start_candidates = [i for i in (text.find("["), text.find("{")) if i >= 0]
        if not start_candidates:
            return []
        start = min(start_candidates)
        end = max(text.rfind("]"), text.rfind("}"))
        if end <= start:
            return []
        try:
            data = json.loads(text[start : end + 1])
        except Exception:
            return []

    if isinstance(data, dict):
        for key in ("items", "questions", "data", "results"):
            if isinstance(data.get(key), list):
                return data[key]
        return []
    return data if isinstance(data, list) else []


def call_llm(prompt: str, retries: int = 3) -> List[Dict[str, Any]]:
    llm = get_llm_client(response_format=True)
    if llm is None:
        raise RuntimeError("LLM client unavailable")
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = llm.invoke(prompt)
            items = parse_json_items(response.content)
            if items:
                return items
            last_error = "empty/invalid JSON"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(1.5 * attempt)
    print(f"  [warn] LLM failed after {retries} tries: {last_error}")
    return []


def ensure_product_in_question(question: str, product: str) -> str:
    """问题里没有商品标识时自动补前缀，保证第二层有明确对象。"""
    tokens = (
        ["RS-12", "RS12", "RS PRO", "RS-PRO"]
        if product == "RS-12"
        else ["Fluke", "15B+", "17B+", "18B+", "15B", "17B", "18B"]
    )
    if any(token.lower() in question.lower() for token in tokens):
        return question
    prefix = "RS-12 数字万用表" if product == "RS-12" else "Fluke 17B+ 数字万用表"
    return f"{prefix}：{question}"


def validate_answerable_item(
    item: Dict[str, Any],
    source_text: str,
    product: str,
) -> Optional[Dict[str, Any]]:
    question = str(item.get("question") or "").strip()
    gold_answer = str(item.get("gold_answer") or "").strip()
    quote = str(item.get("exact_quote") or item.get("gold_evidence_quote") or "").strip()
    qtype = str(item.get("type") or item.get("question_type") or "").strip()
    difficulty = str(item.get("difficulty") or "medium").strip().lower()

    if not question or not gold_answer or not quote:
        return None
    if qtype not in ALLOWED_TYPES or difficulty not in ALLOWED_DIFF:
        return None
    if len(gold_answer) < 5 or len(gold_answer) > 400:
        return None
    if len(quote) < 12 or len(quote) > 300:
        return None
    if "|" in quote or "<br>" in quote.lower():
        return None
    if normalize_space(quote) not in normalize_space(source_text):
        return None

    question = ensure_product_in_question(question, product)
    return {
        "question": question,
        "gold_answer": gold_answer,
        "gold_evidence_quote": quote,
        "question_type": qtype,
        "difficulty": difficulty,
    }


def generate_answerable(
    product: str,
    per_source: int,
    limit_sources: Optional[int] = None,
) -> List[Dict[str, Any]]:
    if product == "rs12":
        sources = json.loads(RS12_SOURCE.read_text(encoding="utf-8"))
        item_name = RS12_ITEM
        label = "RS-12"
    else:
        sources = json.loads(FLUKE_SOURCE.read_text(encoding="utf-8"))
        item_name = FLUKE_ITEM
        label = "Fluke"

    if limit_sources:
        sources = sources[:limit_sources]

    candidates: List[Dict[str, Any]] = []
    for index, source in enumerate(sources, 1):
        if product == "rs12":
            title = str(source.get("title") or "").strip()
            text = str(source.get("content") or "").strip()
            source_meta = {"chunk_id": source.get("chunk_id"), "title": title}
        else:
            title = f"第 {source.get('page')} 页"
            text = str(source.get("text") or "").strip()
            source_meta = {"page": source.get("page"), "title": title}

        if len(text) < 60:
            continue

        # 封面/纯图片页去掉图片链接后往往没剩多少正文，直接跳过，避免模型编造。
        visible_text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
        if len(normalize_space(visible_text)) < 60:
            print(f"[{product} {index}/{len(sources)}] skip (no visible text): {title}")
            continue

        print(f"[{product} {index}/{len(sources)}] {title} ({len(text)} chars)")
        prompt = f"""你是企业知识库评测集标注员。请只根据下面这段产品手册原文，生成 {per_source} 个真实用户会问的中文问题。

【产品】{label}
【章节/页】{title}
【原文】
{text}

要求：
1. 问题必须能仅凭这段原文回答，不能依赖外部常识；
2. gold_answer 用 1-2 句自然语言回答，不要直接照抄原文；
3. exact_quote 必须是原文中连续的一段话（20-200字），逐字出现，不能改写；找不到足够长的连续原文就不要生成该题；
4. type 只能是 spec / procedure / safety / maintenance / multi_hop；
5. 尽量混合题型：有警告就出 safety，有步骤就出 procedure，有参数就出 spec；
6. 不要出“能不能/是否”这类是非题；不要问原文没有的信息；
7. 如果原文是表格，只使用表格中明确出现的数值；空单元格不要猜；
8. 如果步骤里缺少关键符号、图标或表格列，跳过那一步，不要补全；
9. 问题里必须出现“{label}”或具体型号。

输出 JSON：{{"items":[{{"question":"...","gold_answer":"...","exact_quote":"...","type":"...","difficulty":"easy|medium|hard"}}]}}
"""
        items = call_llm(prompt)
        kept = 0
        for item in items:
            validated = validate_answerable_item(item, text, label)
            if not validated:
                continue
            validated.update(
                {
                    "product": label,
                    "target_item_names": item_name,
                    "answerable": 1,
                    "confusable": 1 if product in ("rs12", "fluke") else 0,
                    **source_meta,
                }
            )
            candidates.append(validated)
            kept += 1
        print(f"  kept {kept}/{len(items)}")
        time.sleep(0.5)

    out = CAND_RS12 if product == "rs12" else CAND_FLUKE
    existing = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    merged = dedupe(existing + candidates)
    out.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{product} candidates: {len(existing)} + {len(candidates)} -> {len(merged)} ({out})")
    return merged


def generate_unanswerable(per_product: int, limit_products: Optional[int] = None) -> List[Dict[str, Any]]:
    """生成两本手册都答不出来的问题。"""
    rs_text = "\n".join(
        str(c.get("content") or "") for c in json.loads(RS12_SOURCE.read_text(encoding="utf-8"))
    )
    fl_text = "\n".join(
        str(p.get("text") or "") for p in json.loads(FLUKE_SOURCE.read_text(encoding="utf-8"))
    )
    corpus = rs_text + "\n" + fl_text

    products = [
        ("RS-12", "RS-12 数字万用表（手持式，2000 计数，非接触交流电压、电池测试）"),
        ("Fluke", "Fluke 15B+/17B+/18B+ 数字万用表（4000 计数，部分型号支持温度/频率/LED 测试）"),
    ]
    if limit_products:
        products = products[:limit_products]

    all_items: List[Dict[str, Any]] = []
    for label, desc in products:
        print(f"[unanswerable] {label}")
        prompt = f"""你是评测集标注员。请生成 {per_product} 个真实用户可能问、但下面两本产品手册都没有明确答案的中文问题。

【产品】{desc}
【另一款产品】{'Fluke 15B+/17B+/18B+ 数字万用表' if label == 'RS-12' else 'RS PRO RS-12 数字万用表'}

要求：
1. 问题要具体、像真实客服问题，不要问“说明书没写的东西是什么”这种元问题；
2. 两本手册都必须没有答案；不能是“某型号不支持某功能”这种手册已经说明的负向答案；
3. 覆盖 feature_absent / parameter_absent / procedure_absent / policy_absent 四类；
4. 每条给出 why_unanswerable（为什么手册答不了）和 keywords（用于检索排除的 2-4 个关键词）；
5. 问题里必须出现“{label}”或具体型号。

输出 JSON：{{"items":[{{"question":"...","question_type":"feature_absent|parameter_absent|procedure_absent|policy_absent","why_unanswerable":"...","keywords":["...","..."]}}]}}
"""
        items = call_llm(prompt)
        kept = 0
        for item in items:
            question = str(item.get("question") or "").strip()
            qtype = str(item.get("question_type") or "").strip()
            why = str(item.get("why_unanswerable") or "").strip()
            keywords = item.get("keywords") or []
            if not question or qtype not in UNANSWERABLE_TARGET[label]:
                continue
            if not isinstance(keywords, list):
                keywords = []
            # 关键词排除：关键词在两本手册全文中出现，先标记为待人工复核，不直接丢弃
            hits = [kw for kw in keywords if kw and str(kw) in corpus]
            item = {
                "question": ensure_product_in_question(question, label),
                "gold_answer": "两本手册均未找到依据",
                "gold_evidence_quote": "",
                "question_type": qtype,
                "difficulty": "medium",
                "product": label,
                "target_item_names": RS12_ITEM if label == "RS-12" else FLUKE_ITEM,
                "answerable": 0,
                "confusable": 0,
                "why_unanswerable": why,
                "keywords": keywords,
                "keyword_hits": hits,
            }
            all_items.append(item)
            kept += 1
        print(f"  kept {kept}/{len(items)}")
        time.sleep(0.5)

    CAND_UNANSWERABLE.write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nunanswerable candidates: {len(all_items)} -> {CAND_UNANSWERABLE}")
    return all_items


LOW_VALUE_TOKENS = ["联系", "电话", "网址", "注册", "地址", "保修", "质保", "版权所有", "本手册中", "图示"]


def is_low_value(item: Dict[str, Any]) -> bool:
    question = str(item.get("question") or "")
    return any(token in question for token in LOW_VALUE_TOKENS)


def dedupe(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """先精确去重，再用 SequenceMatcher 去掉高度相似的问题。"""
    kept: List[Dict[str, Any]] = []
    seen = set()
    for item in items:
        key = normalize_question(item["question"])
        if key in seen:
            continue
        if any(
            difflib.SequenceMatcher(None, key, normalize_question(other["question"])).ratio() > 0.9
            for other in kept
        ):
            continue
        seen.add(key)
        kept.append(item)
    return kept


def quality_score(item: Dict[str, Any]) -> float:
    """优先保留证据长度适中、答案具体、题型稀缺的样本。"""
    quote_len = len(str(item.get("gold_evidence_quote") or ""))
    answer_len = len(str(item.get("gold_answer") or ""))
    score = 0.0
    score += 1.0 if 30 <= quote_len <= 180 else 0.3
    score += 0.5 if 10 <= answer_len <= 160 else 0.0
    score += {"easy": 0.2, "medium": 0.5, "hard": 0.8}.get(item.get("difficulty"), 0.3)
    return score


def select_dataset() -> None:
    rs12 = [x for x in dedupe(json.loads(CAND_RS12.read_text(encoding="utf-8"))) if not is_low_value(x)]
    fluke = [x for x in dedupe(json.loads(CAND_FLUKE.read_text(encoding="utf-8"))) if not is_low_value(x)]
    unans = dedupe(json.loads(CAND_UNANSWERABLE.read_text(encoding="utf-8")))

    selected: List[Dict[str, Any]] = []
    for product, pool in (("RS-12", rs12), ("Fluke", fluke)):
        targets = TYPE_TARGET[product]
        by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for item in pool:
            by_type[item["question_type"]].append(item)
        for t in by_type:
            by_type[t].sort(key=quality_score, reverse=True)

        # 第一轮：按题型配额选
        product_selected: List[Dict[str, Any]] = []
        for qtype, quota in targets.items():
            product_selected.extend(by_type.get(qtype, [])[:quota])

        # 第二轮：不足时从剩余候选补足
        if len(product_selected) < TARGET[product]["answerable"]:
            used = {id(x) for x in product_selected}
            remaining = sorted(
                [x for x in pool if id(x) not in used], key=quality_score, reverse=True
            )
            product_selected.extend(
                remaining[: TARGET[product]["answerable"] - len(product_selected)]
            )

        # 限制单章节最多 10 条，保证覆盖
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for item in product_selected:
            grouped[str(item.get("title") or item.get("page"))].append(item)
        balanced: List[Dict[str, Any]] = []
        for key, items in grouped.items():
            balanced.extend(items[:10])
        # 仍不足则从剩余补
        if len(balanced) < TARGET[product]["answerable"]:
            used = {id(x) for x in balanced}
            remaining = sorted(
                [x for x in pool if id(x) not in used], key=quality_score, reverse=True
            )
            balanced.extend(remaining[: TARGET[product]["answerable"] - len(balanced)])
        selected.extend(balanced[: TARGET[product]["answerable"]])

    # 不可回答问题：优先保留 keyword_hits 为空的
    unans_sorted = sorted(
        unans,
        key=lambda x: (len(x.get("keyword_hits") or []), -quality_score(x)),
    )
    selected.extend(unans_sorted[:35])

    # 写 CSV
    fields = [
        "qid", "question", "product", "target_item_names", "answerable",
        "question_type", "difficulty", "confusable", "gold_answer",
        "gold_evidence_title", "gold_evidence_quote", "gold_chunk_id",
        "gold_page", "absence_check", "review_status", "notes",
    ]
    rows = []
    for i, item in enumerate(selected, 1):
        rows.append(
            {
                "qid": i,
                "question": item.get("question", ""),
                "product": item.get("product", ""),
                "target_item_names": item.get("target_item_names", ""),
                "answerable": item.get("answerable", 1),
                "question_type": item.get("question_type", ""),
                "difficulty": item.get("difficulty", "medium"),
                "confusable": item.get("confusable", 1),
                "gold_answer": item.get("gold_answer", ""),
                "gold_evidence_title": item.get("title", ""),
                "gold_evidence_quote": item.get("gold_evidence_quote", ""),
                "gold_chunk_id": item.get("chunk_id", ""),
                "gold_page": item.get("page", ""),
                "absence_check": (
                    f"检索关键词：{','.join(item.get('keywords') or [])}；"
                    f"命中：{','.join(item.get('keyword_hits') or []) or '无'}"
                    if item.get("answerable") == 0
                    else ""
                ),
                "review_status": "pending",
                "notes": item.get("why_unanswerable", ""),
            }
        )

    with DRAFT_CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    coverage = Counter(
        f"{r['product']}|{r['gold_evidence_title'] or r['gold_page']}"
        for r in rows
        if r["answerable"] == 1
    )
    type_counts = Counter(
        f"{r['product']}|{r['question_type']}" for r in rows if r["answerable"] == 1
    )
    type_deviation = {}
    for product in ("RS-12", "Fluke"):
        for qtype, quota in TYPE_TARGET[product].items():
            actual = type_counts.get(f"{product}|{qtype}", 0)
            if actual != quota:
                type_deviation[f"{product}|{qtype}"] = {"target": quota, "actual": actual}

    report = {
        "total": len(rows),
        "answerable": sum(1 for r in rows if r["answerable"] == 1),
        "unanswerable": sum(1 for r in rows if r["answerable"] == 0),
        "by_product": dict(Counter(str(r["product"]) for r in rows)),
        "by_product_answerable": dict(
            Counter(f"{r['product']}_answerable" for r in rows if r["answerable"] == 1)
        ),
        "by_type": dict(Counter(str(r["question_type"]) for r in rows)),
        "candidates": {
            "rs12": len(rs12),
            "fluke": len(fluke),
            "unanswerable": len(unans),
        },
        "unanswerable_keyword_hits": sum(
            1 for item in unans_sorted[:35] if item.get("keyword_hits")
        ),
        "type_deviation": type_deviation,
        "section_coverage": dict(sorted(coverage.items())),
        "sections_below_3": {
            key: value for key, value in coverage.items() if value < 3
        },
    }
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nDraft CSV: {DRAFT_CSV}")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 260 条双商品评测集草稿")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--product", choices=["rs12", "fluke", "unanswerable"], required=True)
    gen.add_argument("--per-source", type=int, default=5)
    gen.add_argument("--per-product", type=int, default=30)
    gen.add_argument("--limit-sources", type=int, default=None)
    gen.add_argument("--limit-products", type=int, default=None)

    sub.add_parser("select")

    args = parser.parse_args()
    if args.command == "generate":
        if args.product == "unanswerable":
            generate_unanswerable(args.per_product, args.limit_products)
        else:
            generate_answerable(args.product, args.per_source, args.limit_sources)
    else:
        select_dataset()


if __name__ == "__main__":
    main()
