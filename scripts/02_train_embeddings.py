"""步骤2：在语料上训练字粒度 Word2Vec。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.embedding.word2vec import train_word2vec
from src.utils import ensure_dirs, load_config


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    train_word2vec(cfg)


if __name__ == "__main__":
    main()
