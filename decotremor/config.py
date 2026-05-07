from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class SignalConfig:
    sample_rate: int = 100
    duration_seconds: int = 30
    raw_channels: int = 6
    fused_channels: int = 10
    window_seconds: float = 2.0
    overlap: float = 0.5
    tremor_band_hz: Tuple[float, float] = (3.0, 12.0)

    @property
    def sequence_length(self) -> int:
        return self.sample_rate * self.duration_seconds

    @property
    def window_size(self) -> int:
        return int(self.sample_rate * self.window_seconds)

    @property
    def window_step(self) -> int:
        return int(self.window_size * (1.0 - self.overlap))

    @property
    def num_windows(self) -> int:
        return 1 + (self.sequence_length - self.window_size) // self.window_step


@dataclass
class DecoTremorConfig:
    signal: SignalConfig = field(default_factory=SignalConfig)
    task_names: Tuple[str, ...] = ("resting", "postural", "finger_to_nose")
    num_classes: int = 2
    task_embedding_dim: int = 8
    cif_eps: float = 1e-4

    window_encoder_channels: Tuple[int, int, int] = (32, 64, 128)
    window_feature_dim: int = 128
    lstm_hidden_dim: int = 128
    attention_hidden_dim: int = 64
    frequency_trend_dim: int = 5
    classifier_hidden_dim: int = 128
    classifier_dropout: float = 0.4

    @property
    def sequence_feature_dim(self) -> int:
        return self.lstm_hidden_dim * 2

    @property
    def task_feature_dim(self) -> int:
        return self.sequence_feature_dim + self.frequency_trend_dim

    @property
    def aggregate_feature_dim(self) -> int:
        return self.task_feature_dim * 6


@dataclass
class MobileDecoTremorConfig(DecoTremorConfig):
    window_encoder_channels: Tuple[int, int, int] = (16, 32, 64)
    window_feature_dim: int = 64
    lstm_hidden_dim: int = 64
    attention_hidden_dim: int = 64
    classifier_hidden_dim: int = 64
    classifier_dropout: float = 0.2
