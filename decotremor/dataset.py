from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import SignalConfig
from .preprocessing import ChannelScaler, TaskAugmentor, load_subject_signals


class SubjectRecord:
    def __init__(self, subject_id: str, label: str, signals: Dict[str, np.ndarray]):
        self.subject_id = subject_id
        self.label = label
        self.signals = signals


def load_records(data_root: Path, labels: Sequence[str], cfg: SignalConfig) -> List[SubjectRecord]:
    records: List[SubjectRecord] = []
    for label in labels:
        label_dir = data_root / label
        if not label_dir.exists():
            continue
        for subject_dir in sorted(p for p in label_dir.iterdir() if p.is_dir()):
            signals = load_subject_signals(subject_dir, cfg)
            records.append(SubjectRecord(f"{label}_{subject_dir.name}", label, signals))
    if not records:
        raise RuntimeError(f"No valid six-channel subject records found under {data_root}")
    return records


class DecoTremorDataset(Dataset):
    def __init__(
        self,
        records: Sequence[SubjectRecord],
        label_to_idx: Dict[str, int],
        scaler: ChannelScaler,
        augment: bool = False,
        seed: int = 42,
    ):
        self.records = list(records)
        self.label_to_idx = label_to_idx
        self.scaler = scaler
        self.augment = augment
        self.augmentor = TaskAugmentor(seed=seed)

    def __len__(self) -> int:
        return len(self.records)

    def _prepare(self, signal: np.ndarray, task_name: str) -> np.ndarray:
        x = signal
        if self.augment:
            x = self.augmentor.apply(x, task_name)
        return self.scaler.transform(x)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        return {
            "resting": torch.tensor(self._prepare(rec.signals["resting"], "resting"), dtype=torch.float32),
            "postural": torch.tensor(self._prepare(rec.signals["postural"], "postural"), dtype=torch.float32),
            "finger_to_nose": torch.tensor(
                self._prepare(rec.signals["finger_to_nose"], "finger_to_nose"),
                dtype=torch.float32,
            ),
            "label": torch.tensor(self.label_to_idx[rec.label], dtype=torch.long),
            "subject_id": rec.subject_id,
        }
