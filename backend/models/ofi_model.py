"""
OFI predictor: stacked LSTM with temporal attention.
Outputs (direction_logit, move_bps).

Weights are loaded from WEIGHT_PATH if it exists (written by train.py).
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHT_PATH = os.path.join(os.path.dirname(__file__), "ofi_weights.pt")


class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.attn(x).squeeze(-1)
        weights = F.softmax(scores, dim=-1)
        return (weights.unsqueeze(-1) * x).sum(dim=1)


class OFIPredictor(nn.Module):
    INPUT_DIM = 9
    SEQ_LEN = 50
    HIDDEN_DIM = 128
    NUM_LAYERS = 2

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=self.INPUT_DIM,
            hidden_size=self.HIDDEN_DIM,
            num_layers=self.NUM_LAYERS,
            batch_first=True,
            dropout=0.2,
        )
        self.attention = AttentionLayer(self.HIDDEN_DIM)
        self.norm = nn.LayerNorm(self.HIDDEN_DIM)
        self.head = nn.Sequential(
            nn.Linear(self.HIDDEN_DIM, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for name, p in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.lstm(x)
        context = self.attention(out)
        context = self.norm(context)
        preds = self.head(context)
        return preds[:, 0], preds[:, 1]


_model: OFIPredictor | None = None


def get_model() -> OFIPredictor:
    global _model
    if _model is None:
        _model = OFIPredictor()
        if os.path.exists(WEIGHT_PATH):
            state = torch.load(WEIGHT_PATH, map_location="cpu", weights_only=True)
            _model.load_state_dict(state)
            print(f"[model] loaded weights from {WEIGHT_PATH}")
        else:
            print("[model] no weights found — run train.py first")
        _model.eval()
    return _model


def reload_model() -> OFIPredictor:
    """Force reload after training."""
    global _model
    _model = None
    return get_model()
