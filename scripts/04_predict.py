"""用训练好的权重对单句话做实体关系抽取。

示例:
  python scripts/04_predict.py --text "云南铝业股份有限公司拥有云南涌鑫金属加工有限公司三个控股子公司"
  python scripts/04_predict.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import format_prediction, predict_sentence
from src.utils import load_config, resolve_path


def _run_one(text: str, model_path: Path, cfg: dict) -> None:
    result = predict_sentence(text, model_path, cfg=cfg)
    print(format_prediction(result))


def main() -> None:
    parser = argparse.ArgumentParser(description="单句实体关系抽取")
    parser.add_argument("--text", default="", help="待抽取的中文句子；省略则进入交互输入")
    parser.add_argument(
        "--model",
        default="outputs/models/fcnn_re.pt",
        help="权重文件路径",
    )
    args = parser.parse_args()

    cfg = load_config()
    model_path = resolve_path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"未找到模型: {model_path}\n请先运行 scripts/03_train.py 生成权重。"
        )
    emb = resolve_path(Path(cfg["paths"]["embedding_dir"]) / "word2vec_char.model")
    if not emb.exists():
        raise FileNotFoundError(f"未找到词向量: {emb}\n请先运行 scripts/02_train_embeddings.py。")

    if args.text.strip():
        _run_one(args.text, model_path, cfg)
        return

    print("输入句子后回车（直接回车退出）：")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        _run_one(text, model_path, cfg)
        print()


if __name__ == "__main__":
    main()
