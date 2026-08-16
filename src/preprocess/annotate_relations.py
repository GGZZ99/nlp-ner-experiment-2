"""基于词典与触发词的远监督关系标注。

三类关系与任务文档表2.1一致：
- 同类关系：产品（或同类矿产）并列
- 生产销售关系：机构 + 主营/生产/销售等 + 产品
- 从属关系：机构 + 拥有/控股/子公司等 + 机构
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.utils import read_lines, resolve_path

ENTITY_FILE_MAP = {
    "PROD": "prod.txt",
    "ORG": "org.txt",
    "MINE": "mine.txt",
    "LOC": "loc.txt",
}

# 前缀不含「拥有/主营」等，避免把两个公司名粘成一个
COMPANY_RE = re.compile(
    r"[\u4e00-\u9fff]{2,12}(?:股份有限公司|有限责任公司|有限公司)|[\u4e00-\u9fff]{2,8}集团"
)

PRODUCE_SELL_TRIGGERS = (
    "主营", "生产", "销售", "冶炼", "加工", "开采", "产销", "供应", "出品",
    "经营", "制造", "产出", "产量", "出口", "进口", "采购", "深加工", "原料",
)
AFFILIATE_TRIGGERS = (
    "拥有", "控股", "子公司", "下属", "全资", "持股", "旗下", "附属",
    "合资", "参股", "母公司", "分公司", "收购", "并购", "投资设立", "控股股东",
)
SAME_MARK_RE = re.compile(r"[、，,和及与以及]")
BETWEEN_OK_RE = re.compile(r"^[、，,；;和及以及与与或等的主要有包括有\s]+$")

COMPANY_BLACKLIST = {
    "有限公司",
    "股份有限公司",
    "有限责任公司",
    "本公司",
    "该公司",
    "集团公司",
}


def load_entity_dict(dict_dir: str | Path) -> list[tuple[str, str]]:
    dict_dir = resolve_path(dict_dir)
    items: list[tuple[str, str]] = []
    for etype, fname in ENTITY_FILE_MAP.items():
        for w in read_lines(dict_dir / fname):
            items.append((w, etype))
    items.sort(key=lambda x: len(x[0]), reverse=True)
    return items


SPLIT_RE = re.compile(r"拥有|旗下|下属|主营")


def harvest_company_names(sentences: list[str]) -> list[str]:
    found: set[str] = set()
    for sent in sentences:
        for part in SPLIT_RE.split(sent):
            for m in COMPANY_RE.findall(part):
                if m not in COMPANY_BLACKLIST and len(m) >= 4 and not m.startswith(("拥有", "主营", "旗下")):
                    found.add(m)
    return sorted(found, key=len, reverse=True)


def _match_mentions(sentence: str, gazetteer: list[tuple[str, str]], min_entity_len: int) -> list[dict[str, Any]]:
    n = len(sentence)
    covered = [False] * n
    mentions: list[dict[str, Any]] = []
    for name, etype in gazetteer:
        if len(name) < min_entity_len:
            continue
        start = 0
        while True:
            idx = sentence.find(name, start)
            if idx < 0:
                break
            end = idx + len(name)
            if not any(covered[idx:end]):
                mentions.append({"name": name, "start": idx, "end": end, "type": etype})
                for j in range(idx, end):
                    covered[j] = True
            start = idx + 1
    mentions.sort(key=lambda x: x["start"])
    return mentions


def _between(sentence: str, a: dict, b: dict) -> str:
    left, right = (a, b) if a["start"] <= b["start"] else (b, a)
    return sentence[left["end"] : right["start"]]


def _has_trigger(text: str, triggers: tuple[str, ...]) -> bool:
    return any(t in text for t in triggers)


def _pair_key(a: dict, b: dict) -> tuple[int, int]:
    return (a["start"], b["start"]) if a["start"] <= b["start"] else (b["start"], a["start"])


def extract_relations_from_sentence(
    sentence: str,
    mentions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """从已识别实体中按规则抽出三类关系实例。"""
    if len(mentions) < 2:
        return []

    records: list[dict[str, Any]] = []
    used_pairs: set[tuple[int, int]] = set()

    def add(head: dict, tail: dict, relation: str) -> None:
        key = _pair_key(head, tail)
        if key in used_pairs or head["name"] == tail["name"]:
            return
        used_pairs.add(key)
        records.append(
            {
                "text": sentence,
                "head": dict(head),
                "tail": dict(tail),
                "relation": relation,
            }
        )

    orgs = [m for m in mentions if m["type"] == "ORG"]
    prods = [m for m in mentions if m["type"] == "PROD"]

    # 从属关系：机构—机构
    if len(orgs) >= 2 and _has_trigger(sentence, AFFILIATE_TRIGGERS):
        reverse = bool(re.search(r"的(?:控股|全资)?子公司", sentence))
        trig_pos = min((sentence.find(t) for t in AFFILIATE_TRIGGERS if t in sentence), default=-1)
        if reverse:
            # 「A是B的子公司」：A 为子公司，B 为母公司
            for i, child in enumerate(orgs):
                for parent in orgs:
                    if parent is child:
                        continue
                    if parent["start"] > child["end"] and "子公司" in sentence[child["end"] : parent["start"] + len(parent["name"]) + 8]:
                        add(parent, child, "从属关系")
        if trig_pos >= 0:
            parents = [o for o in orgs if o["end"] <= trig_pos]
            children = [o for o in orgs if o["start"] >= trig_pos]
            if not parents and orgs:
                parents = [orgs[0]]
                children = [o for o in orgs[1:] if o["start"] >= trig_pos]
            for p in parents:
                for c in children:
                    add(p, c, "从属关系")
        if not any(r["relation"] == "从属关系" for r in records):
            # 句中有触发词但切分失败时，按出现顺序：左为母公司、右为子公司
            for i, p in enumerate(orgs):
                for c in orgs[i + 1 :]:
                    add(p, c, "从属关系")

    # 生产销售关系：机构—产品
    if orgs and prods and _has_trigger(sentence, PRODUCE_SELL_TRIGGERS):
        for org in orgs:
            for prod in prods:
                add(org, prod, "生产销售关系")

    # 同类关系：产品并列；文档实例为矿产地名并列，故 LOC / MINE 一并纳入
    locs = [m for m in mentions if m["type"] == "LOC"]
    mines = [m for m in mentions if m["type"] == "MINE"]
    same_groups = [prods, locs, mines]
    sent_has_list_mark = bool(SAME_MARK_RE.search(sentence))
    for group in same_groups:
        if len(group) < 2:
            continue
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                mid = _between(sentence, a, b)
                close = len(mid) <= 40 and (SAME_MARK_RE.search(mid) or BETWEEN_OK_RE.match(mid) or not mid)
                listed = sent_has_list_mark and len(mid) <= 80
                if close or listed:
                    add(a, b, "同类关系")

    return records


def annotate_relations(
    sentences: list[str],
    dict_dir: str | Path,
    min_len: int = 8,
    max_len: int = 200,
    min_entity_len: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = load_entity_dict(dict_dir)
    harvested = harvest_company_names(sentences)
    existing = {w for w, _ in base}
    extra_orgs = [(w, "ORG") for w in harvested if w not in existing]
    gazetteer = extra_orgs + base
    gazetteer.sort(key=lambda x: len(x[0]), reverse=True)

    samples: list[dict[str, Any]] = []
    for sent in sentences:
        sent = sent.strip().replace(" ", "")
        if not (min_len <= len(sent) <= max_len):
            continue
        mentions = _match_mentions(sent, gazetteer, min_entity_len)
        samples.extend(extract_relations_from_sentence(sent, mentions))

    counts: dict[str, int] = defaultdict(int)
    for s in samples:
        counts[s["relation"]] += 1
    stats = {
        "num_relation_instances": len(samples),
        "by_relation": dict(counts),
        "harvested_orgs": len(harvested),
        "gazetteer_size": len(gazetteer),
    }
    return samples, stats
