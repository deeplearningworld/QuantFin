"""
Inference engine with EMA smoothing and trading signal generation.

Signal thresholds:
  LONG  if ema_prob_up > LONG_THRESHOLD
  SHORT if ema_prob_up < SHORT_THRESHOLD
  FLAT  otherwise
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from models.ofi_model import get_model, OFIPredictor
from schemas import OFIFeatures, InferencePrediction, TradingSignal

LONG_THRESHOLD = 0.57
SHORT_THRESHOLD = 0.43
EMA_ALPHA = 0.07          # smoothing on probability; lower = smoother


class InferenceEngine:
    def __init__(self):
        self._model: OFIPredictor = get_model()
        self._ema_prob: float | None = None

        # Warm-up
        dummy = torch.zeros(1, OFIPredictor.SEQ_LEN, OFIPredictor.INPUT_DIM)
        with torch.no_grad():
            self._model(dummy)

    def reload(self) -> None:
        from models.ofi_model import reload_model
        self._model = reload_model()
        self._ema_prob = None

    @torch.no_grad()
    def predict(
        self,
        seq: np.ndarray,
        features: OFIFeatures,
        timestamp: int,
        symbol: str,
    ) -> InferencePrediction:
        t0 = time.perf_counter_ns()

        tensor = torch.from_numpy(seq).unsqueeze(0)
        dir_logit, move_bps = self._model(tensor)

        prob_up = float(torch.sigmoid(dir_logit)[0])
        prob_down = 1.0 - prob_up
        move = float(move_bps[0])

        # EMA smoothing
        if self._ema_prob is None:
            self._ema_prob = prob_up
        else:
            self._ema_prob = EMA_ALPHA * prob_up + (1.0 - EMA_ALPHA) * self._ema_prob

        ema = self._ema_prob

        # Trading decision
        if ema > LONG_THRESHOLD:
            signal = TradingSignal.LONG
            strength = (ema - LONG_THRESHOLD) / (1.0 - LONG_THRESHOLD)
        elif ema < SHORT_THRESHOLD:
            signal = TradingSignal.SHORT
            strength = (SHORT_THRESHOLD - ema) / SHORT_THRESHOLD
        else:
            signal = TradingSignal.FLAT
            strength = 0.0

        confidence = abs(ema - 0.5) * 2.0
        latency_us = (time.perf_counter_ns() - t0) / 1_000.0

        return InferencePrediction(
            timestamp=timestamp,
            symbol=symbol,
            direction_prob_up=prob_up,
            direction_prob_down=prob_down,
            ema_prob_up=ema,
            predicted_move_bps=move,
            confidence=confidence,
            signal=signal,
            signal_strength=float(strength),
            features=features,
            inference_latency_us=latency_us,
        )
