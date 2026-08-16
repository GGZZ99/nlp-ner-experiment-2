"""步骤3：训练全连接关系分类器并评测三类关系。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.train.trainer import train_and_evaluate
from src.utils import ensure_dirs, load_config, resolve_path, save_json


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    result = train_and_evaluate(cfg, run_name="fcnn_re", verbose=True)

    result_dir = resolve_path(cfg["paths"]["result_dir"])
    save_json(result, result_dir / "relation_results.json")

    rows = []
    for rel, scores in result["test"]["by_type"].items():
        rows.append({"关系类别": rel, **scores})
    rows.append({"关系类别": "总体", **{k: v for k, v in result["test"]["overall"].items() if k != "accuracy"}, "support": result["test"]["overall"].get("support", 0)})
    df = pd.DataFrame(rows)
    df.to_csv(result_dir / "relation_results.csv", index=False, encoding="utf-8-sig")
    print("[result] 已写入", result_dir / "relation_results.csv")


if __name__ == "__main__":
    main()
