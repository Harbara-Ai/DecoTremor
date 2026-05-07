from __future__ import annotations

import argparse
import copy
import csv
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from decotremor import ChannelScaler, DecoTremorConfig, DecoTremorDataset, DecoTremorNet, MobileDecoTremorConfig, MobileDecoTremorNet, load_records


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(variant: str, num_classes: int) -> nn.Module:
    if variant == "mobile":
        cfg = MobileDecoTremorConfig(num_classes=num_classes)
        return MobileDecoTremorNet(cfg)
    cfg = DecoTremorConfig(num_classes=num_classes)
    return DecoTremorNet(cfg)


def split_train_val(records: Sequence, seed: int) -> Tuple[List, List]:
    records = list(records)
    if len(records) < 8:
        return records, records
    labels = [r.label for r in records]
    counts = Counter(labels)
    stratify = labels if len(counts) > 1 and min(counts.values()) >= 2 else None
    train_idx, val_idx = train_test_split(
        list(range(len(records))),
        test_size=max(1, int(round(len(records) * 0.2))),
        random_state=seed,
        stratify=stratify,
    )
    return [records[i] for i in train_idx], [records[i] for i in val_idx]


def make_loader(records, label_to_idx, scaler, batch_size, augment, seed, shuffle):
    ds = DecoTremorDataset(records, label_to_idx, scaler, augment=augment, seed=seed)
    return DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=shuffle)


def forward_batch(model: nn.Module, batch: Dict) -> torch.Tensor:
    return model(
        batch["resting"].to(DEVICE),
        batch["postural"].to(DEVICE),
        batch["finger_to_nose"].to(DEVICE),
    )["logits"]


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    losses, preds, trues, probs = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            y = batch["label"].to(DEVICE)
            logits = forward_batch(model, batch)
            losses.append(float(criterion(logits, y).item()))
            p = torch.softmax(logits, dim=1)
            preds.extend(torch.argmax(p, dim=1).cpu().numpy())
            trues.extend(y.cpu().numpy())
            probs.extend(p.cpu().numpy())
    return float(np.mean(losses)) if losses else 0.0, np.asarray(preds), np.asarray(trues), np.asarray(probs)


def train_one_fold(train_records, test_records, labels, args, fold_seed: int) -> Dict:
    set_seed(fold_seed)
    label_to_idx = {label: i for i, label in enumerate(labels)}
    fit_records, val_records = split_train_val(train_records, fold_seed)
    scaler = ChannelScaler.fit([r.signals for r in fit_records])

    train_loader = make_loader(fit_records, label_to_idx, scaler, args.batch_size, True, fold_seed, True)
    val_loader = make_loader(val_records, label_to_idx, scaler, args.batch_size, False, fold_seed, False)
    test_loader = make_loader(test_records, label_to_idx, scaler, args.batch_size, False, fold_seed, False)

    model = make_model(args.variant, len(labels)).to(DEVICE)
    counts = Counter(r.label for r in fit_records)
    weights = torch.tensor(
        [len(fit_records) / (len(labels) * max(1, counts[label])) for label in labels],
        dtype=torch.float32,
        device=DEVICE,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_metric = -1.0
    stale = 0
    for _ in range(args.epochs):
        model.train()
        for batch in train_loader:
            y = batch["label"].to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(forward_batch(model, batch), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        _, val_preds, val_trues, _ = evaluate(model, val_loader, criterion)
        val_metric = accuracy_score(val_trues, val_preds) if len(np.unique(val_trues)) < 2 else balanced_accuracy_score(val_trues, val_preds)
        if val_metric > best_metric:
            best_metric = float(val_metric)
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    _, preds, trues, probs = evaluate(model, test_loader, criterion)
    return {"preds": preds, "trues": trues, "probs": probs}


def run_loso(records, labels, args) -> Dict:
    subject_ids = [r.subject_id for r in records]
    idx_to_label = {i: label for i, label in enumerate(labels)}
    rows = []
    all_pred, all_true = [], []

    for fold, subject_id in enumerate(subject_ids, start=1):
        train_records = [r for r in records if r.subject_id != subject_id]
        test_records = [r for r in records if r.subject_id == subject_id]
        result = train_one_fold(train_records, test_records, labels, args, args.seed + fold)
        pred = int(result["preds"][0])
        true = int(result["trues"][0])
        all_pred.append(pred)
        all_true.append(true)
        row = {
            "subject_id": subject_id,
            "true_label": idx_to_label[true],
            "pred_label": idx_to_label[pred],
            "correct": int(pred == true),
        }
        for i, label in idx_to_label.items():
            row[f"prob_{label}"] = float(result["probs"][0, i])
        rows.append(row)
        print(f"[{fold:03d}/{len(subject_ids)}] {subject_id} true={row['true_label']} pred={row['pred_label']} {'OK' if pred == true else 'ERR'}")

    all_true = np.asarray(all_true)
    all_pred = np.asarray(all_pred)
    return {
        "rows": rows,
        "accuracy": float(accuracy_score(all_true, all_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(all_true, all_pred)),
        "macro_f1": float(f1_score(all_true, all_pred, average="macro")),
        "report": classification_report(all_true, all_pred, target_names=labels, zero_division=0),
        "confusion_matrix": confusion_matrix(all_true, all_pred).tolist(),
    }


def save_rows(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train DecoTremor paper-workflow model with six-channel IMU input")
    p.add_argument("--data-root", type=Path, required=True, help="Root with label/subject/task files")
    p.add_argument("--labels", nargs="+", default=["ET", "PD"], help="Labels to include, e.g. ET PD or ET PD Other")
    p.add_argument("--variant", choices=["full", "mobile"], default="mobile")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-csv", type=Path, default=PROJECT_ROOT / "outputs" / "loso_predictions.csv")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    set_seed(args.seed)
    cfg = MobileDecoTremorConfig().signal if args.variant == "mobile" else DecoTremorConfig().signal
    records = load_records(args.data_root, args.labels, cfg)
    print(f"[INFO] loaded {len(records)} subjects | labels={dict(Counter(r.label for r in records))} | device={DEVICE}")
    results = run_loso(records, args.labels, args)
    save_rows(results["rows"], args.output_csv)
    print("\n=== DecoTremor LOSO Summary ===")
    print(f"Accuracy:          {results['accuracy']:.4f}")
    print(f"Balanced Accuracy: {results['balanced_accuracy']:.4f}")
    print(f"Macro F1:          {results['macro_f1']:.4f}")
    print("Confusion matrix:", results["confusion_matrix"])
    print(results["report"])
    print(f"[OK] predictions saved -> {args.output_csv}")


if __name__ == "__main__":
    main()
