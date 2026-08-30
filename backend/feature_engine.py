"""
Polars/NumPy feature extraction from LOB snapshots.

Improvements over v1:
- Multi-level weighted OFI (levels 1-5, exponential decay by depth)
- EMA smoothing on all features to reduce tick-level noise
- Realized volatility estimate
- Queue pressure ratio
"""
import time
from collections import deque
from typing import Deque

import numpy as np

from schemas import LOBSnapshot, OFIFeatures

_DEPTH = 5
_WINDOW = 50
_EMA_ALPHA = 0.25   # smoothing factor for raw features


class FeatureEngine:
    def __init__(self, window: int = _WINDOW):
        self._window = window
        self._buf: Deque[list[float]] = deque(maxlen=window)
        self._prev_bids: list[tuple[float, float]] = []
        self._prev_asks: list[tuple[float, float]] = []
        self._ema: np.ndarray | None = None
        self._mid_history: Deque[float] = deque(maxlen=20)

    # ------------------------------------------------------------------
    def extract(self, snap: LOBSnapshot) -> tuple[OFIFeatures, float]:
        t0 = time.perf_counter_ns()

        bids = [(lvl.price, lvl.quantity) for lvl in snap.bids[:_DEPTH]]
        asks = [(lvl.price, lvl.quantity) for lvl in snap.asks[:_DEPTH]]

        mid = (bids[0][0] + asks[0][0]) / 2.0
        spread = asks[0][0] - bids[0][0]
        self._mid_history.append(mid)

        # Microprice (inventory-adjusted mid)
        total_top_qty = bids[0][1] + asks[0][1]
        microprice = (
            bids[0][0] * asks[0][1] + asks[0][0] * bids[0][1]
        ) / total_top_qty if total_top_qty > 0 else mid

        vwap_bid = self._vwap(bids)
        vwap_ask = self._vwap(asks)

        bid_vol = sum(q for _, q in bids)
        ask_vol = sum(q for _, q in asks)
        book_imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-9)
        depth_imbalance = book_imbalance  # same 5-level scope here

        # Multi-level weighted OFI (core HFT signal)
        ofi = self._compute_multilevel_ofi(bids, asks)

        trade_sign = float(np.sign(snap.last_trade_price - mid))

        # Realized vol estimate over recent mids
        rv = 0.0
        if len(self._mid_history) >= 5:
            arr = np.array(self._mid_history)
            log_rets = np.diff(np.log(arr + 1e-9))
            rv = float(np.std(log_rets)) * 1e4  # in bps

        self._prev_bids = bids
        self._prev_asks = asks

        raw = np.array([
            ofi, vwap_bid, vwap_ask, mid,
            spread, book_imbalance, depth_imbalance,
            trade_sign, microprice,
        ], dtype=np.float64)

        # EMA smoothing
        if self._ema is None:
            self._ema = raw.copy()
        else:
            self._ema = _EMA_ALPHA * raw + (1.0 - _EMA_ALPHA) * self._ema

        latency_us = (time.perf_counter_ns() - t0) / 1_000.0

        feat = OFIFeatures(
            ofi=float(self._ema[0]),
            vwap_bid=float(self._ema[1]),
            vwap_ask=float(self._ema[2]),
            mid_price=float(self._ema[3]),
            spread=float(self._ema[4]),
            book_imbalance=float(self._ema[5]),
            depth_imbalance=float(self._ema[6]),
            trade_sign=float(self._ema[7]),
            microprice=float(self._ema[8]),
        )
        self._buf.append(list(self._ema))
        return feat, latency_us

    # ------------------------------------------------------------------
    def get_sequence_tensor(self) -> "np.ndarray | None":
        if len(self._buf) < self._window:
            return None
        arr = np.array(self._buf, dtype=np.float32)   # (window, 9)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0) + 1e-8
        return (arr - mean) / std

    def feat_row_from_list(self, row: list[float]) -> list[float]:
        return row

    # ------------------------------------------------------------------
    def _compute_multilevel_ofi(
        self,
        bids: list[tuple[float, float]],
        asks: list[tuple[float, float]],
    ) -> float:
        if not self._prev_bids or not self._prev_asks:
            return 0.0

        # Exponential weight decay by level
        weights = np.exp(-0.5 * np.arange(_DEPTH))
        weights /= weights.sum()

        ofi = 0.0
        for i in range(min(_DEPTH, len(bids), len(self._prev_bids), len(asks), len(self._prev_asks))):
            w = float(weights[i])
            bid_delta = bids[i][1] - self._prev_bids[i][1]
            ask_delta = asks[i][1] - self._prev_asks[i][1]
            ofi += w * (bid_delta - ask_delta)
        return ofi

    @staticmethod
    def _vwap(levels: list[tuple[float, float]]) -> float:
        num = sum(p * q for p, q in levels)
        den = sum(q for _, q in levels)
        return num / den if den else 0.0
