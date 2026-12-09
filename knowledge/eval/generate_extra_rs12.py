"""为 RS-12 补生成 maintenance / multi_hop 两类候选，避免题型失衡。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR))
sys.path.insert(0, str(CURRENT_DIR.parents[1]))

import build_eval_set as b

SOURCES = json.loads(b.RS12_SOURCE.read_text(encoding="utf-8"))
BY_TITLE = {str(x.get("title")): x for x in SOURCES}


def generate_for(source: dict, focus: str, n: int, partner: dict | None = None) -> list[dict]:
    title = str(source.get("title"))
    text = str(source.get("content") or "")
    partner_title = str(partner.get("title")) if partner else ""
    partner_text = str(partner.get("content") or "") if partner else ""

    if focus == "maintenance":
        instruction = "只生成 maintenance 类型的问题：更换电池/保险丝、电池安装、清洁保养、故障排查。"
        extra = ""
    else:
        instruction = "只生成 multi_hop 类型的问题：必须同时用到两段原文的信息才能回答。"
        extra = f"\n【第二段原文：{partner_title}】\n{partner_text}\n"

    prompt = f"""你是企业知识库评测集标注员。请只根据下面产品手册原文，生成 {n} 个真实用户会问的中文问题。

【产品】RS-12
【主章节】{title}
【原文】
{text}
{extra}

要求：
1. {instruction}
2. 问题必须能仅凭给出的原文回答；
3. gold_answer 用 1-2 句自然语言回答，不要直接照抄；
4. exact_quote 必须是主章节原文中连续的一段话（20-200字），逐字出现；
5. multi_hop 题请在 notes 里写“第二段证据：{partner_title}”；
6. 不要出是非题；不要问原文没有的信息；
7. 问题里必须出现“RS-12”。

输出 JSON：{{"items":[{{"question":"...","gold_answer":"...","exact_quote":"...","type":"{focus}","difficulty":"easy|medium|hard","notes":"..."}}]}}
"""
    items = b.call_llm(prompt)
    kept = []
    for item in items:
        validated = b.validate_answerable_item(item, text, "RS-12")
        if not validated:
            continue
        validated.update(
            {
                "product": "RS-12",
                "target_item_names": b.RS12_ITEM,
                "answerable": 1,
                "confusable": 1,
                "chunk_id": source.get("chunk_id"),
                "title": title,
                "notes": str(item.get("notes") or ""),
            }
        )
        kept.append(validated)
    print(f"  {title} [{focus}] kept {len(kept)}/{len(items)}")
    return kept


def main() -> None:
    extra: list[dict] = []

    print("=== maintenance ===")
    for title in ["## 电池安装", "## 更换电池", "## 更换保险丝", "## 电池测试", "## 安全手册"]:
        if title in BY_TITLE:
            extra.extend(generate_for(BY_TITLE[title], "maintenance", 6))
            time.sleep(0.3)

    print("\n=== multi_hop ===")
    pairs = [
        ("## 安全手册", "## 更换保险丝"),
        ("## 规格-1- 1", "## 直流电压测量"),
        ("## 电池测试", "## 更换电池"),
        ("## 交流电压测量", "## 测量非接触交流电压"),
        ("## 技术指标说明", "## 二极管测试"),
    ]
    for t1, t2 in pairs:
        if t1 in BY_TITLE and t2 in BY_TITLE:
            extra.extend(generate_for(BY_TITLE[t1], "multi_hop", 4, BY_TITLE[t2]))
            time.sleep(0.3)

    path = b.CAND_RS12
    existing = json.loads(path.read_text(encoding="utf-8"))
    merged = b.dedupe(existing + extra)
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nadded {len(extra)}, merged {len(existing)} -> {len(merged)}")


if __name__ == "__main__":
    main()
