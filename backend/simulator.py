"""
LOB simulator with mean-reverting queue dynamics.

Queue sizes follow an Ornstein-Uhlenbeck process anchored to a target depth
profile, while the latent signal tilts bid vs. ask pressure. This keeps
book_imbalance fluctuating naturally (±0.2–0.4) instead of drifting to
an extreme.

Latent signal:  s_t = φ·s_{t-1} + σ_s·ε_t        (AR-1)
Mid-price:      Δmid = α·s_t·dt + σ_idio·√dt·W_t
Queue tilt:     bid_base* = target + β·s_t/κ
                ask_base* = target - β·s_t/κ        (mean-rev. steady state)
"""
import math
import random
import time

import numpy as np

from schemas import LOBLevel, LOBSnapshot

_SYMBOL = "BTC-USDT"
_BASE_PRICE = 67_500.0
_TICK = 0.5
_LEVELS = 10
_DEPTH = 5          # levels used for imbalance features

# Queue OU parameters
_Q_KAPPA = 2.0      # reversion speed
_Q_SIGMA = 0.08     # queue diffusion
_Q_SIGNAL_BETA = 0.7  # signal → queue tilt strength
_Q_TARGET_SCALE = 0.5  # base size at level 0
_Q_DECAY = 0.25     # exponential decay by level


class LOBSimulator:
    def __init__(self, symbol: str = _SYMBOL, hz: float = 200.0):
        self._symbol = symbol
        self._interval = 1.0 / hz
        self._dt = self._interval

        self._mid = _BASE_PRICE
        self._signal = 0.0
        self._phi = 0.97
        self._sigma_s = 0.10
        self._price_impact = 0.40
        self._idio_vol = 0.0012

        self._spread = 1.0
        self._spread_mean = 1.5
        self._spread_kappa = 0.20

        # Queue target profile: decays with level
        self._q_target = _Q_TARGET_SCALE * np.exp(-_Q_DECAY * np.arange(_LEVELS))

        # Initialise queues at target (no imbalance at t=0)
        self._bid_base = self._q_target.copy()
        self._ask_base = self._q_target.copy()

        self._last_trade_price = _BASE_PRICE
        self._last_trade_qty = 0.0

    # ------------------------------------------------------------------
    def _step(self) -> None:
        dt = self._dt
        sqrt_dt = math.sqrt(dt)

        # Latent signal (AR-1)
        self._signal = self._phi * self._signal + self._sigma_s * random.gauss(0, 1)

        # Mid-price drift
        drift = self._price_impact * self._signal * dt
        idio = self._idio_vol * sqrt_dt * random.gauss(0, 1)
        self._mid *= math.exp(drift + idio)

        # Spread OU
        self._spread += self._spread_kappa * (self._spread_mean - self._spread) * dt
        self._spread += 0.15 * random.gauss(0, 1) * sqrt_dt
        self._spread = max(0.5, min(5.0, self._spread))

        # Queue sizes: OU with signal tilt
        signal_effect = self._signal * np.exp(-_Q_DECAY * np.arange(_LEVELS))
        noise = _Q_SIGMA * sqrt_dt * np.random.randn(_LEVELS)

        bid_target_tilt = self._q_target + _Q_SIGNAL_BETA * signal_effect / _Q_KAPPA
        ask_target_tilt = self._q_target - _Q_SIGNAL_BETA * signal_effect / _Q_KAPPA

        self._bid_base += _Q_KAPPA * (bid_target_tilt - self._bid_base) * dt + noise
        self._ask_base += _Q_KAPPA * (ask_target_tilt - self._ask_base) * dt + noise
        self._bid_base = np.clip(self._bid_base, 0.02, 6.0)
        self._ask_base = np.clip(self._ask_base, 0.02, 6.0)

    def _generate(self) -> LOBSnapshot:
        self._step()

        half_spread = round(self._spread * _TICK / 2, 1)
        best_bid = round(self._mid - half_spread, 1)
        best_ask = round(self._mid + half_spread, 1)

        bids = [
            LOBLevel(
                price=round(best_bid - i * _TICK, 1),
                quantity=round(float(self._bid_base[i]) + random.expovariate(5.0) * 0.02, 4),
            )
            for i in range(_LEVELS)
        ]
        asks = [
            LOBLevel(
                price=round(best_ask + i * _TICK, 1),
                quantity=round(float(self._ask_base[i]) + random.expovariate(5.0) * 0.02, 4),
            )
            for i in range(_LEVELS)
        ]

        # Trades: correlated with signal direction
        trade_prob = 0.12 + 0.20 * abs(self._signal)
        if random.random() < trade_prob:
            side = 1 if self._signal > 0 else -1
            self._last_trade_price = best_ask if side == 1 else best_bid
            self._last_trade_qty = round(random.expovariate(3.0) * 0.12 + 0.01, 4)

        return LOBSnapshot(
            timestamp=time.time_ns() // 1_000,
            symbol=self._symbol,
            bids=bids,
            asks=asks,
            last_trade_price=self._last_trade_price,
            last_trade_qty=self._last_trade_qty,
        )

    async def stream(self):
        import asyncio
        while True:
            t0 = time.perf_counter()
            yield self._generate()
            elapsed = time.perf_counter() - t0
            await asyncio.sleep(max(0.0, self._interval - elapsed))
