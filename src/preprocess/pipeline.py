"""关系数据流水线：整理语料 -> 远监督标注 -> 划分."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from src.preprocess.annotate_relations import annotate_relations, harvest_company_names
from src.utils import resolve_path, save_json, write_lines


def _split_by_sentence(
    samples: list[dict],
    train_ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """按句子划分为训练集和测试集，避免同一句的实体对同时进入两边。"""
    by_sent: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_sent[s["text"]].append(s)
    sentences = list(by_sent.keys())
    rng = random.Random(seed)
    rng.shuffle(sentences)
    n_train = int(len(sentences) * train_ratio)
    train_s = set(sentences[:n_train])
    test_s = set(sentences[n_train:])

    def collect(keys: set[str]) -> list[dict]:
        out: list[dict] = []
        for k in keys:
            out.extend(by_sent[k])
        rng.shuffle(out)
        return out

    return collect(train_s), collect(test_s)


def _fit_to_target(
    samples: list[dict],
    target_size: int,
    max_per_class: int,
    seed: int,
) -> list[dict]:
    """尽量收到约 target_size 条，并限制单类数量。"""
    by_rel: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_rel[s["relation"]].append(s)
    rng = random.Random(seed)
    for items in by_rel.values():
        rng.shuffle(items)

    n_class = max(len(by_rel), 1)
    base_quota = min(max_per_class, max(target_size // n_class, 1))
    kept: list[dict] = []
    leftover: dict[str, list[dict]] = {}
    for rel, items in by_rel.items():
        take = min(len(items), base_quota)
        kept.extend(items[:take])
        leftover[rel] = items[take:max_per_class]

    while len(kept) < target_size:
        progressed = False
        for rel, rest in leftover.items():
            if not rest:
                continue
            kept.append(rest.pop(0))
            progressed = True
            if len(kept) >= target_size:
                break
        if not progressed:
            break
    rng.shuffle(kept)
    return kept


def _save_jsonl(samples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    path = resolve_path(path)
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_dataset(cfg: dict) -> dict:
    raw_path = resolve_path(Path(cfg["paths"]["raw_dir"]) / "corpus.txt")
    if not raw_path.exists():
        raise FileNotFoundError(f"未找到语料文件: {raw_path}")

    with open(raw_path, "r", encoding="utf-8") as f:
        sentences = [ln.strip() for ln in f if ln.strip()]

    ds_cfg = cfg["dataset"]
    samples, ann_stats = annotate_relations(
        sentences,
        cfg["paths"]["dict_dir"],
        min_len=ds_cfg["min_sentence_len"],
        max_len=ds_cfg["max_sentence_len"],
        min_entity_len=ds_cfg.get("min_entity_len", 2),
    )
    if len(samples) < 30:
        raise RuntimeError(f"有效关系样本过少({len(samples)})，请检查词典与语料。")

    before = len(samples)
    target_size = int(ds_cfg.get("target_size", 1000))
    max_per_class = int(ds_cfg.get("max_per_class", 450))
    if target_size <= 0:
        rng = random.Random(cfg["project"]["seed"])
        rng.shuffle(samples)
    else:
        samples = _fit_to_target(
            samples,
            target_size=target_size,
            max_per_class=max_per_class if max_per_class > 0 else target_size,
            seed=cfg["project"]["seed"],
        )
    train, test = _split_by_sentence(
        samples,
        train_ratio=ds_cfg["train_ratio"],
        seed=cfg["project"]["seed"],
    )

    out_dir = resolve_path(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_jsonl(train, out_dir / "train.jsonl")
    _save_jsonl(test, out_dir / "test.jsonl")
    dev_path = out_dir / "dev.jsonl"
    if dev_path.exists():
        dev_path.unlink()

    harvested = harvest_company_names(sentences)
    write_lines(harvested, out_dir / "harvested_org.txt")

    def count_rel(data: list[dict]) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for s in data:
            c[s["relation"]] += 1
        return dict(c)

    stats = {
        "num_sentences_raw": len(sentences),
        **ann_stats,
        "after_fit": len(samples),
        "fit_removed": before - len(samples),
        "train": len(train),
        "test": len(test),
        "relation_counts_all": count_rel(samples),
        "relation_counts_train": count_rel(train),
        "relation_counts_test": count_rel(test),
    }
    save_json(stats, out_dir / "dataset_stats.json")
    print("[dataset] 构建完成:", stats)
    return stats
