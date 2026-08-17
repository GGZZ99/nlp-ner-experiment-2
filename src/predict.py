"""单句实体关系抽取推理。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from gensim.models import Word2Vec

from src.model.dataset import RelationDataset, build_label_maps
from src.model.fcnn_re import FCNN_RE
from src.preprocess.annotate_relations import (
    harvest_company_names,
    load_entity_dict,
    match_mentions,
)
from src.utils import get_device, load_config, read_lines, resolve_path

TYPE_CN = {
    "PROD": "有色金属产品",
    "ORG": "有色金属组织机构",
    "MINE": "有色金属矿产",
    "LOC": "有色金属矿产地名",
}

SAME_TYPES = {"PROD", "MINE", "LOC"}


def _load_gazetteer(cfg: dict) -> list[tuple[str, str]]:
    base = load_entity_dict(cfg["paths"]["dict_dir"])
    existing = {w for w, _ in base}
    harvested: list[str] = []
    harvested_path = resolve_path(Path(cfg["paths"]["processed_dir"]) / "harvested_org.txt")
    if harvested_path.exists():
        harvested = read_lines(harvested_path)
    else:
        raw = resolve_path(Path(cfg["paths"]["raw_dir"]) / "corpus.txt")
        if raw.exists():
            with open(raw, "r", encoding="utf-8") as f:
                harvested = harvest_company_names([ln.strip() for ln in f if ln.strip()])
    extra = [(w, "ORG") for w in harvested if w not in existing]
    gazetteer = extra + base
    gazetteer.sort(key=lambda x: len(x[0]), reverse=True)
    return gazetteer


def _candidate_pairs(mentions: list[dict[str, Any]]) -> list[tuple[dict, dict]]:
    """按三类关系的实体类型组合生成待分类实体对。"""
    pairs: list[tuple[dict, dict]] = []
    n = len(mentions)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = mentions[i], mentions[j]
            if a["name"] == b["name"]:
                continue
            ta, tb = a["type"], b["type"]
            if ta == "ORG" and tb == "ORG" and a["start"] < b["start"]:
                pairs.append((a, b))
            elif ta == "ORG" and tb == "PROD":
                pairs.append((a, b))
            elif ta == tb and ta in SAME_TYPES and a["start"] < b["start"]:
                pairs.append((a, b))
    return pairs


def predict_sentence(
    text: str,
    model_path: str | Path,
    *,
    cfg: dict | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    device = get_device()
    text = text.strip().replace(" ", "")
    ckpt = torch.load(resolve_path(model_path), map_location=device, weights_only=False)
    mcfg = ckpt["config"]
    labels = mcfg.get("labels") or cfg["relation_types"]
    label2id, id2label = build_label_maps(labels)

    w2v = Word2Vec.load(str(resolve_path(Path(cfg["paths"]["embedding_dir"]) / "word2vec_char.model")))
    gazetteer = _load_gazetteer(cfg)
    min_len = int(cfg.get("dataset", {}).get("min_entity_len", 1))
    mentions = match_mentions(text, gazetteer, min_len)
    pairs = _candidate_pairs(mentions)

    relations: list[dict[str, Any]] = []
    if pairs:
        dummy = labels[0]
        samples = [
            {"text": text, "head": h, "tail": t, "relation": dummy}
            for h, t in pairs
        ]
        ds = RelationDataset(samples, w2v, label2id, window_size=mcfg["window_size"])
        model = FCNN_RE(
            input_dim=mcfg["input_dim"],
            num_labels=mcfg["num_labels"],
            hidden_units=mcfg["hidden_units"],
            num_hidden_layers=mcfg["num_hidden_layers"],
            dropout=0.0,
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.no_grad():
            for idx, (head, tail) in enumerate(pairs):
                x, _ = ds[idx]
                logits = model(x.unsqueeze(0).to(device))
                prob = torch.softmax(logits, dim=-1)[0]
                pid = int(prob.argmax().item())
                relations.append(
                    {
                        "head": head["name"],
                        "head_type": head["type"],
                        "tail": tail["name"],
                        "tail_type": tail["type"],
                        "relation": id2label[pid],
                        "score": round(float(prob[pid].item()), 4),
                    }
                )

    return {
        "text": text,
        "entities": mentions,
        "relations": relations,
        "model": str(model_path),
    }


def format_prediction(result: dict[str, Any]) -> str:
    lines = [f"句子: {result['text']}", "识别实体:"]
    if not result["entities"]:
        lines.append("  （未匹配到词典中的实体）")
    else:
        for e in result["entities"]:
            tcn = TYPE_CN.get(e["type"], e["type"])
            lines.append(f"  [{tcn}/{e['type']}] {e['name']}  span=[{e['start']},{e['end']})")
    lines.append("抽取关系:")
    if not result["relations"]:
        lines.append("  （无）需要句中至少出现两个可组成关系的实体。")
    else:
        for r in result["relations"]:
            lines.append(
                f"  {r['head']} --[{r['relation']}]--> {r['tail']}  "
                f"({r['head_type']}-{r['tail_type']}, p={r['score']:.4f})"
            )
    return "\n".join(lines)
