"""全连接关系分类器的训练与评估。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from gensim.models import Word2Vec
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluate.metrics import evaluate_relations
from src.model.dataset import RelationDataset, build_label_maps
from src.model.fcnn_re import FCNN_RE
from src.preprocess.pipeline import load_jsonl
from src.utils import get_device, resolve_path, set_seed


def _predict(
    model: nn.Module,
    loader: DataLoader,
    id2label: dict[int, str],
    device: torch.device,
) -> list[str]:
    model.eval()
    pred_ids: list[int] = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            logits = model(x)
            pred_ids.extend(logits.argmax(dim=-1).cpu().tolist())
    return [id2label[i] for i in pred_ids]


def _class_weights(targets: list[int], num_labels: int, device: torch.device) -> torch.Tensor:
    counts = Counter(targets)
    total = max(sum(counts.values()), 1)
    weights = []
    for i in range(num_labels):
        c = counts.get(i, 0)
        weights.append(total / (num_labels * max(c, 1)))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_and_evaluate(cfg: dict[str, Any], run_name: str = "fcnn_re", verbose: bool = True) -> dict[str, Any]:
    set_seed(cfg["project"]["seed"])
    device = get_device()
    labels = cfg["relation_types"]
    label2id, id2label = build_label_maps(labels)
    model_cfg = cfg["model"]

    processed = resolve_path(cfg["paths"]["processed_dir"])
    train_samples = load_jsonl(processed / "train.jsonl")
    test_samples = load_jsonl(processed / "test.jsonl")
    if not train_samples:
        raise FileNotFoundError("未找到训练集，请先运行 scripts/01_build_dataset.py")

    w2v = Word2Vec.load(str(resolve_path(Path(cfg["paths"]["embedding_dir"]) / "word2vec_char.model")))
    window_size = model_cfg["window_size"]

    train_ds = RelationDataset(train_samples, w2v, label2id, window_size)
    test_ds = RelationDataset(test_samples, w2v, label2id, window_size)
    train_loader = DataLoader(train_ds, batch_size=model_cfg["batch_size"], shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    input_dim = 5 * w2v.vector_size
    model = FCNN_RE(
        input_dim=input_dim,
        num_labels=len(labels),
        hidden_units=model_cfg["hidden_units"],
        num_hidden_layers=model_cfg["num_hidden_layers"],
        dropout=model_cfg["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=_class_weights(train_ds.targets, len(labels), device))
    optimizer = torch.optim.Adam(model.parameters(), lr=model_cfg["learning_rate"])

    best_loss = float("inf")
    best_state = None
    wait = 0
    history = []
    patience = int(model_cfg.get("early_stop_patience", 5))

    for epoch in range(1, model_cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        iterator = tqdm(train_loader, desc=f"{run_name} epoch {epoch}", disable=not verbose)
        for x, y in iterator:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        avg_loss = total_loss / max(len(train_ds), 1)

        eval_loader = DataLoader(train_ds, batch_size=256, shuffle=False)
        y_true = [s["relation"] for s in train_samples]
        y_pred = _predict(model, eval_loader, id2label, device)
        train_metrics = evaluate_relations(y_true, y_pred, labels)
        history.append(
            {
                "epoch": epoch,
                "loss": round(avg_loss, 4),
                "train_f1": train_metrics["overall"]["f1"],
                "train_accuracy": train_metrics["overall"]["accuracy"],
            }
        )
        if verbose:
            print(
                f"[{run_name}] epoch={epoch} loss={avg_loss:.4f} "
                f"train_f1={train_metrics['overall']['f1']:.4f} acc={train_metrics['overall']['accuracy']:.4f}"
            )

        if avg_loss < best_loss - 1e-4:
            best_loss = avg_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"[{run_name}] early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    y_true = [s["relation"] for s in test_samples]
    y_pred = _predict(model, test_loader, id2label, device)
    test_metrics = evaluate_relations(y_true, y_pred, labels)

    model_dir = resolve_path(cfg["paths"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "num_hidden_layers": model_cfg["num_hidden_layers"],
                "hidden_units": model_cfg["hidden_units"],
                "window_size": window_size,
                "input_dim": input_dim,
                "num_labels": len(labels),
                "labels": labels,
            },
        },
        model_dir / f"{run_name}.pt",
    )

    result = {
        "run_name": run_name,
        "best_train_loss": None if best_loss == float("inf") else round(best_loss, 4),
        "test": test_metrics,
        "history": history,
    }
    if verbose:
        print(f"[{run_name}] test metrics:", test_metrics)
    return result
