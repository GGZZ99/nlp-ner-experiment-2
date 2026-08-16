"""在语料上训练字粒度 Word2Vec，供关系实例向量化使用。"""

from __future__ import annotations

from pathlib import Path

from gensim.models import Word2Vec

from src.preprocess.pipeline import load_jsonl
from src.utils import resolve_path


def _load_sentences(processed_dir: Path, raw_dir: Path) -> list[str]:
    texts: list[str] = []
    seen: set[str] = set()
    for name in ("train.jsonl", "test.jsonl"):
        path = processed_dir / name
        if not path.exists():
            continue
        for sample in load_jsonl(path):
            t = sample["text"]
            if t not in seen:
                seen.add(t)
                texts.append(t)
    raw = raw_dir / "corpus.txt"
    if raw.exists():
        with open(raw, "r", encoding="utf-8") as f:
            for line in f:
                t = line.strip()
                if t and t not in seen:
                    seen.add(t)
                    texts.append(t)
    return texts


def train_word2vec(cfg: dict) -> Path:
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    emb_dir = resolve_path(cfg["paths"]["embedding_dir"])
    emb_dir.mkdir(parents=True, exist_ok=True)

    sentences = _load_sentences(processed_dir, raw_dir)
    if not sentences:
        raise FileNotFoundError("未找到语料，请先构建关系数据集。")

    w2v_cfg = cfg["word2vec"]
    char_corpus = [list(s) for s in sentences]
    model = Word2Vec(
        sentences=char_corpus,
        vector_size=w2v_cfg["vector_size"],
        window=w2v_cfg["window"],
        min_count=w2v_cfg["min_count"],
        sg=w2v_cfg["sg"],
        workers=w2v_cfg["workers"],
        epochs=w2v_cfg["epochs"],
        seed=cfg["project"]["seed"],
    )
    path = emb_dir / "word2vec_char.model"
    model.save(str(path))
    print(f"[word2vec] 字表大小: {len(model.wv)}")
    print(f"[word2vec] 已保存: {path}")
    return path
