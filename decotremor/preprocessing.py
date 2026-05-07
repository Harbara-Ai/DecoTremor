from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .config import SignalConfig


TASK_FILE_ALIASES = {
    "resting": ("resting", "rest", "static"),
    "postural": ("postural", "posture", "posture1"),
    "finger_to_nose": ("finger_to_nose", "finger-to-nose", "finger", "motion", "kinetic"),
}

CANONICAL_CHANNELS = ("a_x", "a_y", "a_z", "g_x", "g_y", "g_z")


def _norm(text: object) -> str:
    return str(text).strip().lower().replace("_", " ").replace("-", " ")


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xls", ".xlsx"}:
        try:
            return pd.read_excel(path, sheet_name="Raw Data")
        except ValueError:
            return pd.read_excel(path)
    return pd.read_csv(path, sep=None, engine="python")


def _find_time_column(columns: Iterable[str]) -> Optional[str]:
    normalized = {_norm(col): col for col in columns}
    for key in ("time (s)", "time", "timestamp", "\u65f6\u95f4"):
        if key in normalized:
            return normalized[key]
    return next(iter(columns), None)


def _find_axis_column(columns: Iterable[str], modality: str, axis: str) -> Optional[str]:
    cols = list(columns)
    ncols = [(_norm(c), c) for c in cols]
    canonical = f"{modality} {axis}"
    for n, c in ncols:
        if n == canonical:
            return c

    if modality == "a":
        acc_tokens = ("linear acceleration", "acceleration", "accelerometer", "acc", "\u52a0\u901f\u5ea6")
    else:
        acc_tokens = ("gyroscope", "gyro", "angular velocity", "angular vel", "\u89d2\u901f\u5ea6", "\u9640\u87ba")

    axis_tokens = {
        "x": (" x", "x ", "x\u8f74", "\u8f74x"),
        "y": (" y", "y ", "y\u8f74", "\u8f74y"),
        "z": (" z", "z ", "z\u8f74", "\u8f74z"),
    }[axis]

    for n, c in ncols:
        if any(tok in n for tok in acc_tokens) and any(tok in n for tok in axis_tokens):
            return c
    return None


def extract_time_and_six_channels(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = read_table(path)
    time_col = _find_time_column(df.columns)
    if time_col is None:
        raise ValueError(f"Cannot find time column in {path}")

    raw_time = df[time_col]
    if np.issubdtype(raw_time.dtype, np.number):
        t = pd.to_numeric(raw_time, errors="coerce").to_numpy(dtype=np.float64)
    else:
        parsed = pd.to_datetime(raw_time.astype(str).str.strip(), errors="coerce")
        if parsed.notna().sum() > len(parsed) * 0.5:
            t = ((parsed - parsed.iloc[0]).dt.total_seconds()).to_numpy(dtype=np.float64)
        else:
            t = pd.to_numeric(raw_time, errors="coerce").to_numpy(dtype=np.float64)

    channel_cols: List[str] = []
    missing: List[str] = []
    for modality in ("a", "g"):
        for axis in ("x", "y", "z"):
            col = _find_axis_column(df.columns, modality, axis)
            if col is None:
                missing.append(f"{modality}_{axis}")
            else:
                channel_cols.append(col)

    if missing:
        available = ", ".join(map(str, df.columns))
        raise ValueError(
            f"{path} is missing six-channel IMU columns: {missing}. "
            f"Expected a_x,a_y,a_z,g_x,g_y,g_z or recognizable acc/gyro column names. "
            f"Available columns: {available}"
        )

    x = df[channel_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    mask = np.isfinite(t) & np.all(np.isfinite(x), axis=1)
    t = t[mask].astype(np.float32)
    x = x[mask].astype(np.float32)
    if len(t) < 10:
        raise ValueError(f"Too few valid samples in {path}")
    order = np.argsort(t)
    t = t[order]
    x = x[order]
    t = t - t[0]
    return t, x


def linear_resample(timestamps: np.ndarray, values: np.ndarray, cfg: SignalConfig) -> np.ndarray:
    target_t = np.arange(0, cfg.duration_seconds, 1.0 / cfg.sample_rate, dtype=np.float32)
    out = np.stack(
        [np.interp(target_t, timestamps, values[:, i]) for i in range(values.shape[1])],
        axis=-1,
    )
    return out.astype(np.float32)


def load_task_signal(path: Path, cfg: SignalConfig) -> np.ndarray:
    t, x = extract_time_and_six_channels(path)
    return linear_resample(t, x, cfg)


def resolve_task_file(subject_dir: Path, task_name: str) -> Path:
    aliases = TASK_FILE_ALIASES[task_name]
    suffixes = (".xls", ".xlsx", ".csv")
    for alias in aliases:
        for suffix in suffixes:
            candidate = subject_dir / f"{alias}{suffix}"
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Missing {task_name} file in {subject_dir}; tried aliases={aliases}")


def load_subject_signals(subject_dir: Path, cfg: SignalConfig) -> Dict[str, np.ndarray]:
    return {
        task_name: load_task_signal(resolve_task_file(subject_dir, task_name), cfg)
        for task_name in TASK_FILE_ALIASES
    }


@dataclass
class ChannelScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, subjects: List[Dict[str, np.ndarray]]) -> "ChannelScaler":
        stacked = np.concatenate([task for subj in subjects for task in subj.values()], axis=0)
        mean = stacked.mean(axis=0, keepdims=True)
        std = stacked.std(axis=0, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean.astype(np.float32), std.astype(np.float32))

    def transform(self, signal: np.ndarray) -> np.ndarray:
        return ((signal - self.mean) / self.std).astype(np.float32)

    def to_json(self, path: Path) -> None:
        payload = {
            "channels": list(CANONICAL_CHANNELS),
            "mean": self.mean.reshape(-1).tolist(),
            "std": self.std.reshape(-1).tolist(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class TaskAugmentor:
    def __init__(self, noise_std: float = 0.01, drift_scale: float = 0.02, seed: int = 42):
        self.noise_std = noise_std
        self.drift_scale = drift_scale
        self.rng = np.random.default_rng(seed)

    def _noise(self, x: np.ndarray, scale: float) -> np.ndarray:
        return x + self.rng.normal(0.0, scale, size=x.shape).astype(np.float32)

    def _drift(self, x: np.ndarray, strength: float) -> np.ndarray:
        t = np.linspace(0.0, 1.0, x.shape[0], dtype=np.float32)[:, None]
        return x + (strength * np.sin(2.0 * np.pi * t)).astype(np.float32)

    def _amp(self, x: np.ndarray, low: float, high: float) -> np.ndarray:
        return x * np.float32(self.rng.uniform(low, high))

    def _small_rotation_xy(self, x: np.ndarray, angle_deg: float) -> np.ndarray:
        angle = np.deg2rad(self.rng.uniform(-angle_deg, angle_deg))
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
        out = x.copy()
        for start in (0, 3):
            out[:, start : start + 2] = out[:, start : start + 2] @ rot.T
        return out

    def apply(self, x: np.ndarray, task_name: str) -> np.ndarray:
        if task_name == "resting":
            x = self._small_rotation_xy(x, 5.0)
            x = self._noise(x, self.noise_std)
            x = self._drift(x, self.drift_scale)
        elif task_name == "postural":
            x = self._amp(x, 0.95, 1.05)
            x = self._drift(x, self.drift_scale * 1.5)
            x = self._noise(x, self.noise_std * 0.8)
        elif task_name == "finger_to_nose":
            x = self._amp(x, 0.97, 1.03)
            x = self._small_rotation_xy(x, 3.0)
            x = self._noise(x, self.noise_std * 0.6)
        return x.astype(np.float32)


def window_signal_tensor(signal: torch.Tensor, cfg: SignalConfig) -> torch.Tensor:
    if signal.dim() == 4:
        return signal
    if signal.dim() == 2:
        signal = signal.unsqueeze(0)
    if signal.dim() != 3:
        raise ValueError("signal must have shape [B,T,C] or [B,N,T,C]")
    signal = signal.transpose(1, 2)
    windows = signal.unfold(dimension=2, size=cfg.window_size, step=cfg.window_step)
    return windows.permute(0, 2, 3, 1).contiguous()
