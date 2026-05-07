from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DecoTremorConfig, MobileDecoTremorConfig
from .preprocessing import window_signal_tensor


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class ChannelImposedFusion(nn.Module):
    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.zeros(2))
        self.beta = nn.Parameter(torch.zeros(2))
        self.gamma = nn.Parameter(torch.zeros(2))
        self.delta = nn.Parameter(torch.zeros(2))

    def _positive_pair(self, params: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        coeffs = F.softplus(params) + self.eps
        return coeffs[0], coeffs[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.size(-1) != 6:
            raise ValueError("CIF expects [B,N,T,6]")
        ax, ay, az, gx, gy, gz = torch.unbind(x, dim=-1)
        a1, a2 = self._positive_pair(self.alpha)
        b1, b2 = self._positive_pair(self.beta)
        g1, g2 = self._positive_pair(self.gamma)
        d1, d2 = self._positive_pair(self.delta)
        f_a_plus = a1 * ax + a2 * ay
        f_a_minus = b1 * ay - b2 * az
        f_g_plus = g1 * gx + g2 * gy
        f_g_minus = d1 * gy - d2 * gz
        return torch.stack(
            [ax, ay, az, gx, gy, gz, f_a_plus, f_a_minus, f_g_plus, f_g_minus],
            dim=-1,
        )


class ChannelWiseLearnedGating(nn.Module):
    def __init__(self, channels: int = 10, hidden: int = 32):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(channels * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, windows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if windows.dim() != 4:
            raise ValueError("CLG expects [B,N,T,C]")
        mean = windows.mean(dim=2)
        std = windows.std(dim=2, unbiased=False)
        weights = self.gate(torch.cat([mean, std], dim=-1))
        gated = windows * weights.unsqueeze(2)
        return gated, weights


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class WindowEncoder(nn.Module):
    def __init__(self, in_channels: int, out_dim: int, channels: Tuple[int, int, int]):
        super().__init__()
        c1, c2, c3 = channels
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, c1, 7, padding=3, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            ResidualBlock1D(c1, c1),
            ResidualBlock1D(c1, c1),
            ResidualBlock1D(c1, c2, stride=2),
            ResidualBlock1D(c2, c2),
            ResidualBlock1D(c2, c3, stride=2),
            ResidualBlock1D(c3, c3),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(c3, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x.transpose(1, 2)).squeeze(-1)
        return self.fc(x)


class FrequencyTrendExtractor(nn.Module):
    def __init__(self, sample_rate: int, low_hz: float, high_hz: float):
        super().__init__()
        self.sample_rate = sample_rate
        self.low_hz = low_hz
        self.high_hz = high_hz

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        signal = windows - windows.mean(dim=2, keepdim=True)
        power = torch.fft.rfft(signal, dim=2).abs().pow(2.0).mean(dim=-1)
        freqs = torch.fft.rfftfreq(windows.size(2), d=1.0 / self.sample_rate).to(windows.device)
        band_mask = (freqs >= self.low_hz) & (freqs <= self.high_hz)
        band_freqs = freqs[band_mask]
        band_power = power[:, :, band_mask]
        dom_freq = band_freqs[torch.argmax(band_power, dim=-1)]

        mean = dom_freq.mean(dim=1, keepdim=True)
        std = dom_freq.std(dim=1, keepdim=True, unbiased=False)
        delta = dom_freq[:, -1:] - dom_freq[:, :1]
        pos = torch.arange(dom_freq.size(1), device=windows.device, dtype=windows.dtype)
        pos = pos - pos.mean()
        slope = (dom_freq * pos.unsqueeze(0)).sum(dim=1, keepdim=True) / pos.pow(2).sum().clamp_min(1e-6)
        freq_range = dom_freq.max(dim=1).values.unsqueeze(1) - dom_freq.min(dim=1).values.unsqueeze(1)
        return torch.cat([mean, std, delta, slope, freq_range], dim=1)


class TaskConditionedAttention(nn.Module):
    def __init__(self, feat_dim: int, task_dim: int, hidden_dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(feat_dim + task_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor, task_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        task_expand = task_emb.unsqueeze(1).expand(h.size(0), h.size(1), task_emb.size(-1))
        logits = self.score(torch.cat([h, task_expand], dim=-1)).squeeze(-1)
        alpha = torch.softmax(logits, dim=1)
        return torch.sum(h * alpha.unsqueeze(-1), dim=1), alpha


class IntraTaskEncoder(nn.Module):
    def __init__(self, config: DecoTremorConfig):
        super().__init__()
        self.config = config
        self.cif = ChannelImposedFusion(config.cif_eps)
        self.clg = ChannelWiseLearnedGating(channels=config.signal.fused_channels)
        self.window_encoder = WindowEncoder(
            config.signal.fused_channels,
            config.window_feature_dim,
            config.window_encoder_channels,
        )
        self.sequence_encoder = nn.LSTM(
            input_size=config.window_feature_dim,
            hidden_size=config.lstm_hidden_dim,
            bidirectional=True,
            batch_first=True,
        )
        self.task_embedding = nn.Embedding(len(config.task_names), config.task_embedding_dim)
        self.attention = TaskConditionedAttention(
            config.sequence_feature_dim,
            config.task_embedding_dim,
            config.attention_hidden_dim,
        )
        self.freq_trend = FrequencyTrendExtractor(
            config.signal.sample_rate,
            config.signal.tremor_band_hz[0],
            config.signal.tremor_band_hz[1],
        )

    def forward(self, x: torch.Tensor, task_id: torch.Tensor) -> Dict[str, torch.Tensor]:
        windows = window_signal_tensor(x, self.config.signal)
        fused_windows = self.cif(windows)
        gated_windows, channel_gates = self.clg(fused_windows)

        b, n, t, c = gated_windows.shape
        win_feat = self.window_encoder(gated_windows.reshape(b * n, t, c)).reshape(b, n, -1)
        seq_feat, _ = self.sequence_encoder(win_feat)
        task_emb = self.task_embedding(task_id)
        pooled, alpha = self.attention(seq_feat, task_emb)
        freq_trend = self.freq_trend(gated_windows)
        task_feature = torch.cat([pooled, freq_trend], dim=-1)
        return {
            "windows": windows,
            "fused_windows": fused_windows,
            "gated_windows": gated_windows,
            "channel_gates": channel_gates,
            "window_features": win_feat,
            "sequence_features": seq_feat,
            "attention_weights": alpha,
            "frequency_trend": freq_trend,
            "task_feature": task_feature,
        }


class InterTaskAggregation(nn.Module):
    def __init__(self, task_feature_dim: int, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(task_feature_dim * 6, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, z_rest: torch.Tensor, z_postural: torch.Tensor, z_finger: torch.Tensor) -> Dict[str, torch.Tensor]:
        d_rp = z_rest - z_postural
        d_rf = z_rest - z_finger
        d_motion = (z_postural + z_finger) / 2.0 - z_rest
        z_agg = torch.cat([z_rest, z_postural, z_finger, d_rp, d_rf, d_motion], dim=-1)
        return {
            "logits": self.classifier(z_agg),
            "z_agg": z_agg,
            "d_rp": d_rp,
            "d_rf": d_rf,
            "d_motion": d_motion,
        }


class DecoTremorNet(nn.Module):
    def __init__(self, config: Optional[DecoTremorConfig] = None):
        super().__init__()
        self.config = config or DecoTremorConfig()
        self.intra = IntraTaskEncoder(self.config)
        self.inter = InterTaskAggregation(
            self.config.task_feature_dim,
            self.config.classifier_hidden_dim,
            self.config.num_classes,
            self.config.classifier_dropout,
        )

    def _task_id(self, batch_size: int, task_name: str, device: torch.device) -> torch.Tensor:
        idx = self.config.task_names.index(task_name)
        return torch.full((batch_size,), idx, dtype=torch.long, device=device)

    def encode_task(self, x: torch.Tensor, task_name: str) -> Dict[str, torch.Tensor]:
        return self.intra(x, self._task_id(x.size(0), task_name, x.device))

    def forward(self, x_rest: torch.Tensor, x_postural: torch.Tensor, x_finger: torch.Tensor) -> Dict[str, torch.Tensor]:
        rest = self.encode_task(x_rest, "resting")
        post = self.encode_task(x_postural, "postural")
        fing = self.encode_task(x_finger, "finger_to_nose")
        agg = self.inter(rest["task_feature"], post["task_feature"], fing["task_feature"])
        return {
            "logits": agg["logits"],
            "z_rest": rest["task_feature"],
            "z_postural": post["task_feature"],
            "z_finger": fing["task_feature"],
            "freq_rest": rest["frequency_trend"],
            "freq_postural": post["frequency_trend"],
            "freq_finger": fing["frequency_trend"],
            "attn_rest": rest["attention_weights"],
            "attn_postural": post["attention_weights"],
            "attn_finger": fing["attention_weights"],
            "gate_rest": rest["channel_gates"],
            "gate_postural": post["channel_gates"],
            "gate_finger": fing["channel_gates"],
            **agg,
        }


class MobileDecoTremorNet(DecoTremorNet):
    def __init__(self, config: Optional[MobileDecoTremorConfig] = None):
        super().__init__(config or MobileDecoTremorConfig())
