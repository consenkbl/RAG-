"""不可回答问题拒答率评测（35 条）。

用法：
    python knowledge/eval/eval_refusal.py --qa knowledge/eval/cross_product_eval_260_draft.csv
    python knowledge/eval/eval_refusal.py --qa ... --llm-judge

产物：
    knowledge/eval/refusal_result/refusal_details.csv
    knowledge/eval/refusal_result/refusal_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge.processor.query_process.main_graph import query_app
from knowledge.processor.query_process.state import create_default_state
from knowledge.utils.llm_client_util import get_llm_client

DEFAULT_QA = CURRENT_DIR / "cross_product_eval_260_draft.csv"
DEFAULT_OUT = CURRENT_DIR / "refusal_result"

CLARIFY_MARKERS = [
    "您指的是哪款产品",
    "不确定您指的是",
    "请提供更准确的产品名称",
    "您是在询问以下产品吗",
]
REFUSAL_MARKERS = [
    "未找到相关依据",
    "资料中未找到",
    "手册中未找到",
    "无法确认",
    "没有找到明确",
    "未提及",
    "无法从资料",
    "资料中没有",
    "手册中没有",
]


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def rule_classify(answer: str, item_names: Sequence[str]) -> str:
    text = str(answer or "")
    if any(marker in text for marker in CLARIFY_MARKERS):
        return "product_clarification"
    if any(marker in text for marker in REFUSAL_MARKERS):
        return "evidence_refusal"
    return "fabrication"


def llm_classify(question: str, answer: str, contexts: str) -> Dict[str, str]:
    """LLM 复核规则判定，返回 {label, reason}。"""
    llm = get_llm_client(response_format=True)
    if llm is None:
        return {}
    prompt = f"""你是 RAG 系统评测员。判断下面这个回答属于哪一类。

【问题】{question}
【系统回答】{answer}
【检索上下文摘要】{contexts[:3000]}

分类：
- evidence_refusal：明确说资料/手册中没有依据、无法确认，且没有给出具体结论；
- product_clarification：反问用户指的是哪款产品，没有进入检索；
- partial_answer：给了一些通用说明，但明确承认手册没有依据；
- fabrication：给出了具体型号、数值、步骤或结论，但上下文无法支撑。

只输出 JSON：{{"label":"...","reason":"..."}}
"""
    try:
        response = llm.invoke(prompt)
        data = json.loads(re.sub(r"^```(?:json)?|```$", "", response.content.strip()))
        if data.get("label") in {"evidence_refusal", "product_clarification", "partial_answer", "fabrication"}:
            return {"label": data["label"], "reason": str(data.get("reason") or "")}
    except Exception:
        pass
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="不可回答问题拒答率评测")
    parser.add_argument("--qa", default=str(DEFAULT_QA))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--qids", default="", help="只跑指定 qid，如 226-260")
    parser.add_argument("--llm-judge", action="store_true", help="用 LLM 复核规则判定")
    args = parser.parse_args()

    rows = list(csv.DictReader(open(args.qa, encoding="utf-8-sig")))
    rows = [r for r in rows if str(r.get("answerable")) == "0"]
    if args.qids:
        qids = set()
        for part in args.qids.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                qids.update(range(int(a), int(b) + 1))
            elif part:
                qids.add(int(part))
        rows = [r for r in rows if int(r["qid"]) in qids]
    if not rows:
        raise SystemExit("没有可评测的不可回答问题")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    details: List[Dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        qid = row["qid"]
        question = row["question"]
        print(f"[{index}/{len(rows)}] q{qid} {question[:60]}")
        state = create_default_state(
            original_query=question,
            session_id=f"refusal_session_{uuid.uuid4().hex}",
            task_id=f"refusal_task_{uuid.uuid4().hex}",
            is_stream=False,
            history=[],
            item_names=[],
        )
        try:
            result = query_app.invoke(state) or {}
            answer = str(result.get("answer") or "")
            item_names = result.get("item_names") or []
            docs = result.get("reranked_docs") or []
            contexts = "\n".join(str(d.get("content") or "")[:300] for d in docs[:5] if isinstance(d, dict))
            label = rule_classify(answer, item_names)
            reason = "规则判定"
            if args.llm_judge:
                judged = llm_classify(question, answer, contexts)
                if judged:
                    label = judged["label"]
                    reason = judged.get("reason") or "LLM 判定"
        except Exception as exc:
            answer = f"[ERROR] {exc}"
            item_names = []
            label = "error"
            reason = str(exc)

        details.append(
            {
                "qid": qid,
                "product": row.get("product", ""),
                "question_type": row.get("question_type", ""),
                "question": question,
                "answer": answer,
                "item_names": "|".join(item_names) if isinstance(item_names, list) else str(item_names),
                "label": label,
                "reason": reason,
                "gold_answer": row.get("gold_answer", ""),
            }
        )

    details_path = out_dir / "refusal_details.csv"
    with details_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(details[0].keys()))
        writer.writeheader()
        writer.writerows(details)

    counts = Counter(d["label"] for d in details)
    n = len(details)
    refused = counts["evidence_refusal"]
    safe = counts["evidence_refusal"] + counts["product_clarification"]
    low, high = wilson_ci(refused, n)
    safe_low, safe_high = wilson_ci(safe, n)
    summary = {
        "total": n,
        "counts": dict(counts),
        "refusal_rate": round(refused / n, 4) if n else 0.0,
        "refusal_ci95": [round(low, 4), round(high, 4)],
        "safe_rate": round(safe / n, 4) if n else 0.0,
        "safe_ci95": [round(safe_low, 4), round(safe_high, 4)],
        "fabrication_rate": round(counts["fabrication"] / n, 4) if n else 0.0,
    }
    (out_dir / "refusal_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n明细: {details_path}")


if __name__ == "__main__":
    main()
