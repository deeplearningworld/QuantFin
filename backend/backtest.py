"""
Backtesting engine for the OFI predictor.

Simulates live trading with realistic Binance transaction costs:
  - Taker fee:   0.04% per side (crossing the spread)
  - Spread cost: half-spread per entry and exit
  - Round-trip:  ~8–10 bps total depending on spread

Strategy: fixed-horizon — enter on signal tick, exit after exactly
`lookahead` ticks (matching the model's training objective). Trades are
non-overlapping: after entry at tick i, no new entry before tick i+lookahead.

Metrics reported (quant-standard):
  Sharpe ratio, Sortino ratio, Calmar ratio, max drawdown,
  win rate, profit factor, IC (Information Coefficient), ICIR,
  equity curve, alpha vs buy-and-hold.

Usage:
    from backtest import Backtester, BacktestResult
    result = Backtester(lookahead=15).run(records)
    result.summary()
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from scipy import stats


TAKER_FEE_BPS = 4.0        # 0.04% Binance taker


# ---------------------------------------------------------------------------
@dataclass
class Trade:
    entry_tick: int
    exit_tick: int
    side: str                  # "LONG" | "SHORT"
    entry_price: float
    exit_price: float
    gross_pnl_bps: float
    cost_bps: float            # round-trip: both entry and exit costs
    net_pnl_bps: float


@dataclass
class BacktestResult:
    trades: List[Trade]
    equity_curve: List[float]  # cumulative return in bps at each trade close
    timestamps: List[int]

    # Return metrics
    total_net_pnl_bps: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown_bps: float

    # Trade metrics
    num_trades: int
    win_rate: float
    profit_factor: float
    avg_winner_bps: float
    avg_loser_bps: float
    avg_hold_ticks: float

    # Signal quality
    ic: float                  # Spearman rank corr(signal, actual_return)
    icir: float                # IC / rolling std(IC)
    hit_rate_by_decile: List[float]  # accuracy per confidence decile

    # vs benchmark
    bnh_pnl_bps: float         # buy-and-hold P&L
    alpha_bps: float           # strategy - buy-and-hold

    def summary(self) -> str:
        lines = [
            "=" * 52,
            "  BACKTEST RESULTS",
            "=" * 52,
            f"  Trades            {self.num_trades}",
            f"  Total P&L         {self.total_net_pnl_bps:+.2f} bps",
            f"  Buy-and-hold      {self.bnh_pnl_bps:+.2f} bps",
            f"  Alpha             {self.alpha_bps:+.2f} bps",
            "-" * 52,
            f"  Sharpe ratio      {self.sharpe_ratio:.3f}",
            f"  Sortino ratio     {self.sortino_ratio:.3f}",
            f"  Calmar ratio      {self.calmar_ratio:.3f}",
            f"  Max drawdown      {self.max_drawdown_bps:.2f} bps",
            "-" * 52,
            f"  Win rate          {self.win_rate * 100:.1f}%",
            f"  Profit factor     {self.profit_factor:.3f}",
            f"  Avg winner        {self.avg_winner_bps:+.3f} bps",
            f"  Avg loser         {self.avg_loser_bps:+.3f} bps",
            f"  Avg hold          {self.avg_hold_ticks:.1f} ticks",
            "-" * 52,
            f"  IC                {self.ic:.4f}",
            f"  ICIR              {self.icir:.4f}",
            "=" * 52,
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
@dataclass
class Record:
    """One tick of data: signal + features + actual outcome."""
    timestamp: int
    mid_price: float
    spread: float
    signal: str              # "LONG" | "SHORT" | "FLAT"
    ema_prob_up: float
    confidence: float
    actual_return_bps: float  # forward return at lookahead, in bps
    ofi: float = 0.0          # order flow imbalance (for OFI baseline)
    book_imbalance: float = 0.0  # (bid_vol - ask_vol) / total (for linear baseline)


# ---------------------------------------------------------------------------
class Backtester:
    def __init__(
        self,
        taker_fee_bps: float = TAKER_FEE_BPS,
        min_confidence: float = 0.0,
        lookahead: int = 15,
    ):
        self._fee = taker_fee_bps
        self._min_conf = min_confidence
        self._lookahead = lookahead

    def run(self, records: List[Record]) -> BacktestResult:
        """
        Fixed-horizon backtest: enter on signal, exit after exactly
        `lookahead` ticks. Trades are non-overlapping — no new entry
        while a position is open. Both entry and exit costs are included.
        """
        if len(records) < self._lookahead + 10:
            raise ValueError(f"Need at least {self._lookahead + 10} records.")

        trades: List[Trade] = []
        max_entry = len(records) - self._lookahead
        i = 0

        while i < max_entry:
            rec = records[i]
            signal = rec.signal if rec.confidence >= self._min_conf else "FLAT"

            if signal in ("LONG", "SHORT"):
                exit_rec = records[i + self._lookahead]
                entry_price = rec.mid_price
                exit_price = exit_rec.mid_price

                entry_spread_bps = (rec.spread / rec.mid_price) * 10_000 / 2
                exit_spread_bps = (exit_rec.spread / exit_rec.mid_price) * 10_000 / 2
                total_cost = (self._fee + entry_spread_bps) + (self._fee + exit_spread_bps)

                raw = (exit_price - entry_price) / entry_price * 10_000
                if signal == "SHORT":
                    raw = -raw
                net = raw - total_cost

                trades.append(Trade(
                    entry_tick=i,
                    exit_tick=i + self._lookahead,
                    side=signal,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    gross_pnl_bps=raw,
                    cost_bps=total_cost,
                    net_pnl_bps=net,
                ))
                i += self._lookahead  # non-overlapping: jump past this trade
            else:
                i += 1

        # Equity curve at trade close ticks
        equity: List[float] = [0.0]
        timestamps: List[int] = [records[0].timestamp]
        for t in trades:
            equity.append(equity[-1] + t.net_pnl_bps)
            timestamps.append(records[t.exit_tick].timestamp)

        # --- Performance metrics ---
        total_pnl = equity[-1]
        bnh = (records[-1].mid_price - records[0].mid_price) / records[0].mid_price * 10_000

        trade_pnls = [t.net_pnl_bps for t in trades]
        sharpe = sortino = calmar = 0.0
        if len(trade_pnls) >= 2:
            mu = statistics.mean(trade_pnls)
            sigma = statistics.stdev(trade_pnls)
            downside = statistics.stdev([min(p, 0) for p in trade_pnls]) or 1e-9
            sharpe = (mu / sigma) * math.sqrt(len(trade_pnls)) if sigma > 0 else 0.0
            sortino = (mu / downside) * math.sqrt(len(trade_pnls))

        peak = 0.0
        max_dd = 0.0
        for e in equity:
            if e > peak:
                peak = e
            dd = peak - e
            if dd > max_dd:
                max_dd = dd
        calmar = (total_pnl / max_dd) if max_dd > 0 else 0.0

        winners = [t.net_pnl_bps for t in trades if t.net_pnl_bps > 0]
        losers = [t.net_pnl_bps for t in trades if t.net_pnl_bps <= 0]
        win_rate = len(winners) / len(trades) if trades else 0.0
        gross_profit = sum(winners)
        gross_loss = abs(sum(losers)) or 1e-9
        profit_factor = gross_profit / gross_loss
        avg_hold = statistics.mean([t.exit_tick - t.entry_tick for t in trades]) if trades else 0.0

        # IC — Spearman rank correlation(ema_prob_up, actual_return_bps)
        probs = [r.ema_prob_up for r in records]
        actuals = [r.actual_return_bps for r in records]
        ic, _ = stats.spearmanr(probs, actuals)
        ic = float(ic) if not math.isnan(ic) else 0.0

        # ICIR — IC divided by rolling std of IC (20-tick window)
        window = 20
        rolling_ics = []
        for j in range(window, len(records)):
            p_w = probs[j - window: j]
            a_w = actuals[j - window: j]
            r_ic, _ = stats.spearmanr(p_w, a_w)
            if not math.isnan(r_ic):
                rolling_ics.append(r_ic)
        icir = (statistics.mean(rolling_ics) / statistics.stdev(rolling_ics)
                if len(rolling_ics) >= 2 and statistics.stdev(rolling_ics) > 0
                else 0.0)

        # Hit rate by confidence decile
        sorted_by_conf = sorted(records, key=lambda r: r.confidence)
        n = len(sorted_by_conf)
        decile_size = max(1, n // 10)
        hit_rate_by_decile = []
        for d in range(10):
            chunk = sorted_by_conf[d * decile_size: (d + 1) * decile_size]
            hits = sum(
                1 for r in chunk
                if (r.ema_prob_up > 0.5 and r.actual_return_bps > 0) or
                   (r.ema_prob_up < 0.5 and r.actual_return_bps < 0)
            )
            hit_rate_by_decile.append(hits / len(chunk) if chunk else 0.0)

        return BacktestResult(
            trades=trades,
            equity_curve=equity,
            timestamps=timestamps,
            total_net_pnl_bps=total_pnl,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            max_drawdown_bps=max_dd,
            num_trades=len(trades),
            win_rate=win_rate,
            profit_factor=profit_factor,
            avg_winner_bps=statistics.mean(winners) if winners else 0.0,
            avg_loser_bps=statistics.mean(losers) if losers else 0.0,
            avg_hold_ticks=avg_hold,
            ic=ic,
            icir=icir,
            hit_rate_by_decile=hit_rate_by_decile,
            bnh_pnl_bps=bnh,
            alpha_bps=total_pnl - bnh,
        )


# ---------------------------------------------------------------------------
def build_records(
    data_path: str,
    lookahead: int = 15,
) -> List[Record]:
    """
    Load collected .jsonl data, run feature engine + inference,
    and attach forward returns to each prediction.
    """
    from feature_engine import FeatureEngine
    from inference import InferenceEngine
    from schemas import LOBSnapshot

    engine = FeatureEngine()
    inf = InferenceEngine()
    snaps: List[LOBSnapshot] = []

    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                snaps.append(LOBSnapshot.model_validate_json(line))

    records: List[Record] = []
    predictions = []
    mids: List[float] = []

    for snap in snaps:
        feat, _ = engine.extract(snap)
        mids.append(feat.mid_price)
        seq = engine.get_sequence_tensor()
        if seq is None:
            predictions.append(None)
            continue
        pred = inf.predict(seq, feat, snap.timestamp, snap.symbol)
        predictions.append(pred)

    # Attach lookahead returns
    for i, pred in enumerate(predictions):
        if pred is None:
            continue
        if i + lookahead >= len(mids):
            break
        future_ret_bps = (mids[i + lookahead] - mids[i]) / mids[i] * 10_000
        records.append(Record(
            timestamp=pred.timestamp,
            mid_price=pred.features.mid_price,
            spread=pred.features.spread,
            signal=pred.signal,
            ema_prob_up=pred.ema_prob_up,
            confidence=pred.confidence,
            actual_return_bps=future_ret_bps,
            ofi=pred.features.ofi,
            book_imbalance=pred.features.book_imbalance,
        ))

    return records
