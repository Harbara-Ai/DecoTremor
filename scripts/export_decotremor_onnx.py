from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from decotremor import ChannelScaler, DecoTremorDataset, MobileDecoTremorConfig, MobileDecoTremorNet, count_parameters, load_records


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def forward_batch(model, batch):
    return model(batch["resting"].to(DEVICE), batch["postural"].to(DEVICE), batch["finger_to_nose"].to(DEVICE))["logits"]


def train_final(records, labels, args):
    label_to_idx = {label: i for i, label in enumerate(labels)}
    idx = list(range(len(records)))
    train_idx, val_idx = train_test_split(idx, test_size=max(1, int(round(len(idx) * 0.2))), random_state=args.seed)
    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]
    scaler = ChannelScaler.fit([r.signals for r in train_records])

    train_ds = DecoTremorDataset(train_records, label_to_idx, scaler, augment=True, seed=args.seed)
    val_ds = DecoTremorDataset(val_records, label_to_idx, scaler, augment=False, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False)

    cfg = MobileDecoTremorConfig(num_classes=len(labels))
    model = MobileDecoTremorNet(cfg).to(DEVICE)
    counts = Counter(r.label for r in train_records)
    weights = torch.tensor(
        [len(train_records) / (len(labels) * max(1, counts[label])) for label in labels],
        dtype=torch.float32,
        device=DEVICE,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_loss = float("inf")
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            y = batch["label"].to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(forward_batch(model, batch), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                y = batch["label"].to(DEVICE)
                val_losses.append(float(criterion(forward_batch(model, batch), y).item()))
        val_loss = float(np.mean(val_losses))
        print(f"[VAL] epoch={epoch:03d} loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.cpu().eval(), scaler, cfg


def export_assets(model, scaler, cfg, labels, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "decotremor_mobile.pt"
    onnx_path = output_dir / "decotremor_mobile.onnx"
    scaler_path = output_dir / "decotremor_scaler.json"
    meta_path = output_dir / "decotremor_export_meta.json"

    torch.save(model.state_dict(), state_path)
    scaler.to_json(scaler_path)
    example_input = torch.randn(1, cfg.signal.sequence_length, cfg.signal.raw_channels)
    torch.onnx.export(
        model,
        (example_input, example_input, example_input),
        onnx_path,
        input_names=["resting", "postural", "finger_to_nose"],
        output_names=["outputs"],
        opset_version=17,
        do_constant_folding=True,
    )
    meta_path.write_text(
        json.dumps(
            {
                "labels": labels,
                "sample_rate": cfg.signal.sample_rate,
                "duration_seconds": cfg.signal.duration_seconds,
                "input_shape_per_task": [cfg.signal.sequence_length, cfg.signal.raw_channels],
                "channels": ["a_x", "a_y", "a_z", "g_x", "g_y", "g_z"],
                "parameter_count": count_parameters(model),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[OK] state  -> {state_path}")
    print(f"[OK] onnx   -> {onnx_path}")
    print(f"[OK] scaler -> {scaler_path}")
    print(f"[OK] meta   -> {meta_path}")


def build_argparser():
    p = argparse.ArgumentParser(description="Train and export mobile DecoTremor ONNX assets")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--labels", nargs="+", default=["ET", "PD"])
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "exported")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    set_seed(args.seed)
    cfg = MobileDecoTremorConfig().signal
    records = load_records(args.data_root, args.labels, cfg)
    print(f"[INFO] loaded {len(records)} subjects | device={DEVICE}")
    model, scaler, model_cfg = train_final(records, args.labels, args)
    export_assets(model, scaler, model_cfg, args.labels, args.output_dir)


if __name__ == "__main__":
    main()
