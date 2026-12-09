"""为 Fluke 补生成 safety / maintenance / multi_hop 候选，并清理联系方式类噪声。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR))
sys.path.insert(0, str(CURRENT_DIR.parents[1]))

import build_eval_set as b

PAGES = {int(x["page"]): x for x in json.loads(b.FLUKE_SOURCE.read_text(encoding="utf-8"))}


def generate_for(page: int, focus: str, n: int, partner_page: int | None = None) -> list[dict]:
    source = PAGES.get(page)
    if not source:
        return []
    text = str(source.get("text") or "")
    partner = PAGES.get(partner_page) if partner_page else None
    partner_text = str(partner.get("text") or "") if partner else ""
    partner_title = f"第 {partner_page} 页" if partner_page else ""

    if focus == "maintenance":
        instruction = "只生成 maintenance 类型的问题：更换电池/保险丝、测试保险丝、清洁保养、故障排查。"
    elif focus == "safety":
        instruction = "只生成 safety 类型的问题：警告、禁止事项、为什么不能这样做。"
    else:
        instruction = "只生成 multi_hop 类型的问题：必须同时用到两段原文的信息才能回答。"

    extra = f"\n【第二段原文：{partner_title}】\n{partner_text}\n" if partner_text else ""
    prompt = f"""你是企业知识库评测集标注员。请只根据下面产品手册原文，生成 {n} 个真实用户会问的中文问题。

【产品】Fluke 15B+/17B+/18B+
【主章节】第 {page} 页
【原文】
{text}
{extra}

要求：
1. {instruction}
2. 问题必须能仅凭给出的原文回答；
3. gold_answer 用 1-2 句自然语言回答，不要直接照抄；
4. exact_quote 必须是主章节原文中连续的一段话（20-200字），逐字出现；
5. 不要问联系电话、注册网址、公司地址、保修政策这类非产品知识；
6. 不要出是非题；不要问原文没有的信息；
7. 问题里必须出现“Fluke”或具体型号（15B+/17B+/18B+）。

输出 JSON：{{"items":[{{"question":"...","gold_answer":"...","exact_quote":"...","type":"{focus}","difficulty":"easy|medium|hard","notes":"..."}}]}}
"""
    items = b.call_llm(prompt)
    kept = []
    for item in items:
        validated = b.validate_answerable_item(item, text, "Fluke")
        if not validated:
            continue
        q = validated["question"]
        if any(x in q for x in ["联系", "电话", "网址", "注册", "地址", "保修", "质保"]):
            continue
        validated.update(
            {
                "product": "Fluke",
                "target_item_names": b.FLUKE_ITEM,
                "answerable": 1,
                "confusable": 1,
                "page": page,
                "title": f"第 {page} 页",
                "notes": str(item.get("notes") or ""),
            }
        )
        kept.append(validated)
    print(f"  page {page} [{focus}] kept {len(kept)}/{len(items)}")
    return kept


def main() -> None:
    extra: list[dict] = []
    print("=== safety ===")
    for page in (6, 7):
        extra.extend(generate_for(page, "safety", 8))
        time.sleep(0.3)

    print("\n=== maintenance ===")
    for page in (18, 19, 20, 21):
        extra.extend(generate_for(page, "maintenance", 7))
        time.sleep(0.3)

    print("\n=== multi_hop ===")
    for p1, p2 in [(7, 19), (22, 13), (20, 18), (23, 13)]:
        extra.extend(generate_for(p1, "multi_hop", 4, p2))
        time.sleep(0.3)

    path = b.CAND_FLUKE
    existing = json.loads(path.read_text(encoding="utf-8"))
    # 清掉首批里的联系方式/注册类噪声
    cleaned = [
        x for x in existing
        if not any(k in x.get("question", "") for k in ["联系", "电话", "网址", "注册", "地址", "保修", "质保"])
    ]
    merged = b.dedupe(cleaned + extra)
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nexisting {len(existing)} -> cleaned {len(cleaned)}; added {len(extra)}; merged {len(merged)}")


if __name__ == "__main__":
    main()
