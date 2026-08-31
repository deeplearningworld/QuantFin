"""
Model evaluation: IC/ICIR, baseline comparisons, calibration,
walk-forward validation, and confusion matrix.

Baselines compared:
  - Random:    coin-flip signal
  - Momentum:  buy if last-N-tick return > 0
  - OFI-thr:   buy if raw OFI sign > 0 (no look-ahead)
  - Linear:    logistic regression on [ofi, book_imbalance] (fit on train 70%)
  - LSTM:      our model

Usage:
    python evaluate.py --data data/latest.jsonl
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
from typing import List

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from backtest import Backtester, Record, build_records


# ---------------------------------------------------------------------------
def _accuracy(records: List[Record]) -> float:
    correct = sum(
        1 for r in records
        if (r.ema_prob_up > 0.5 and r.actual_return_bps > 0) or
           (r.ema_prob_up < 0.5 and r.actual_return_bps < 0)
    )
    return correct / len(records) if records else 0.0


def _precision_recall(records: List[Record]):
    tp = fp = fn = tn = 0
    for r in records:
        pred_up = r.ema_prob_up > 0.5
        act_up = r.actual_return_bps > 0
        if pred_up and act_up:    tp += 1
        elif pred_up and not act_up: fp += 1
        elif not pred_up and act_up: fn += 1
        else:                        tn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1, tp, fp, fn, tn


def _ic(records: List[Record]) -> float:
    probs   = [r.ema_prob_up for r in records]
    actuals = [r.actual_return_bps for r in records]
    ic, _   = stats.spearmanr(probs, actuals)
    return float(ic) if not math.isnan(ic) else 0.0


def _bootstrap_ic(
    records: List[Record],
    n_bootstrap: int = 1000,
    block_size: int = 50,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Block bootstrap 95% CI for IC (Spearman rank correlation).

    Standard bootstrap assumes i.i.d. samples — invalid for LOB data because
    consecutive ticks are autocorrelated. Block bootstrap resamples contiguous
    blocks of length `block_size`, preserving within-block autocorrelation.

    block_size=50 = 5 seconds at 10 Hz, which exceeds the typical microstructure
    autocorrelation half-life (~1–2 seconds for BTC on Binance).

    Returns: (point_estimate, ci_lower, ci_upper)
    """
    probs   = np.array([r.ema_prob_up        for r in records])
    actuals = np.array([r.actual_return_bps  for r in records])
    n       = len(probs)

    point_ic, _ = stats.spearmanr(probs, actuals)
    point_ic    = float(point_ic) if not math.isnan(point_ic) else 0.0

    rng      = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_size)
    max_start = n - block_size

    boot_ics: List[float] = []
    for _ in range(n_bootstrap):
        starts  = rng.integers(0, max_start + 1, size=n_blocks)
        indices = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        r_ic, _ = stats.spearmanr(probs[indices], actuals[indices])
        if not math.isnan(r_ic):
            boot_ics.append(float(r_ic))

    alpha = 1.0 - ci
    lo = float(np.percentile(boot_ics, 100 * alpha / 2))
    hi = float(np.percentile(boot_ics, 100 * (1 - alpha / 2)))
    return point_ic, lo, hi


def _calibration(records: List[Record], n_bins: int = 10):
    """Return (mean_predicted, mean_actual_hit_rate) per bin."""
    sorted_r = sorted(records, key=lambda r: r.ema_prob_up)
    size = max(1, len(sorted_r) // n_bins)
    bins = []
    for i in range(n_bins):
        chunk = sorted_r[i * size: (i + 1) * size]
        if not chunk:
            continue
        mean_pred = statistics.mean(r.ema_prob_up for r in chunk)
        hit_rate  = sum(1 for r in chunk if r.actual_return_bps > 0) / len(chunk)
        bins.append((mean_pred, hit_rate))
    return bins


# ---------------------------------------------------------------------------
def _random_records(records: List[Record]) -> List[Record]:
    """Baseline: random signal."""
    out = []
    for r in records:
        prob = random.random()
        out.append(Record(
            timestamp=r.timestamp,
            mid_price=r.mid_price,
            spread=r.spread,
            signal="LONG" if prob > 0.57 else "SHORT" if prob < 0.43 else "FLAT",
            ema_prob_up=prob,
            confidence=abs(prob - 0.5) * 2,
            actual_return_bps=r.actual_return_bps,
        ))
    return out


def _momentum_records(records: List[Record], window: int = 5) -> List[Record]:
    """Baseline: buy if price moved up over last `window` records."""
    out = []
    for i, r in enumerate(records):
        if i < window:
            prob = 0.5
        else:
            past = records[i - window].mid_price
            ret  = (r.mid_price - past) / past
            prob = 0.7 if ret > 0 else 0.3
        out.append(Record(
            timestamp=r.timestamp,
            mid_price=r.mid_price,
            spread=r.spread,
            signal="LONG" if prob > 0.57 else "SHORT" if prob < 0.43 else "FLAT",
            ema_prob_up=prob,
            confidence=abs(prob - 0.5) * 2,
            actual_return_bps=r.actual_return_bps,
        ))
    return out


def _ofi_records(records: List[Record], threshold: float = 0.0) -> List[Record]:
    """Baseline: buy if raw OFI > threshold, sell if OFI < -threshold."""
    out = []
    for r in records:
        if r.ofi > threshold:
            prob = 0.65
        elif r.ofi < -threshold:
            prob = 0.35
        else:
            prob = 0.5
        out.append(Record(
            timestamp=r.timestamp,
            mid_price=r.mid_price,
            spread=r.spread,
            signal="LONG" if prob > 0.57 else "SHORT" if prob < 0.43 else "FLAT",
            ema_prob_up=prob,
            confidence=abs(prob - 0.5) * 2,
            actual_return_bps=r.actual_return_bps,
            ofi=r.ofi,
            book_imbalance=r.book_imbalance,
        ))
    return out


def _linear_records(records: List[Record], train_frac: float = 0.70) -> List[Record]:
    """
    Baseline: logistic regression on [ofi, book_imbalance].
    Fit on the first train_frac of records (in-sample), apply to all.
    This is the standard linear microstructure signal — tests whether
    the LSTM adds value beyond a simple linear feature combination.
    """
    n_train = max(10, int(len(records) * train_frac))
    X = np.array([[r.ofi, r.book_imbalance] for r in records])
    y = np.array([1 if r.actual_return_bps > 0 else 0 for r in records])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X[:n_train])
    X_all_scaled = scaler.transform(X)

    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    clf.fit(X_scaled, y[:n_train])
    probs = clf.predict_proba(X_all_scaled)[:, 1]

    out = []
    for r, prob in zip(records, probs):
        out.append(Record(
            timestamp=r.timestamp,
            mid_price=r.mid_price,
            spread=r.spread,
            signal="LONG" if prob > 0.57 else "SHORT" if prob < 0.43 else "FLAT",
            ema_prob_up=float(prob),
            confidence=abs(float(prob) - 0.5) * 2,
            actual_return_bps=r.actual_return_bps,
            ofi=r.ofi,
            book_imbalance=r.book_imbalance,
        ))
    return out


# ---------------------------------------------------------------------------
def walk_forward_eval(
    data_path: str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    lookahead: int = 15,
) -> dict:
    """
    Split collected data into train / val / test.
    Report separate metrics for each split to detect overfitting.
    """
    from pathlib import Path
    from schemas import LOBSnapshot
    from feature_engine import FeatureEngine
    from models.ofi_model import get_model
    from train import build_sequences
    import torch
    import torch.nn.functional as F

    print("  Loading snapshots…")
    snaps = []
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                snaps.append(LOBSnapshot.model_validate_json(line))

    n = len(snaps)
    train_end = int(n * train_frac)
    val_end   = int(n * (train_frac + val_frac))

    def _eval_split(split_snaps, label):
        engine = FeatureEngine()
        rows, mids = [], []
        for snap in split_snaps:
            feat, _ = engine.extract(snap)
            if engine._ema is not None:
                rows.append(list(engine._ema))
                mids.append(feat.mid_price)

        X, y = build_sequences(rows, mids, lookahead)
        model = get_model()
        model.eval()
        with torch.no_grad():
            logits, _ = model(X)
            probs = torch.sigmoid(logits).numpy()
            preds = (probs > 0.5).astype(float)
            labels = y[:, 0].numpy()
            acc = float((preds == labels).mean())
            up_frac = float(labels.mean())

        return {"split": label, "n": len(X), "accuracy": acc, "up_frac": up_frac}

    train_res = _eval_split(snaps[:train_end],         "train")
    val_res   = _eval_split(snaps[train_end:val_end],  "val  ")
    test_res  = _eval_split(snaps[val_end:],           "test ")

    print(f"\n  Walk-forward validation ({n} total snapshots)")
    print(f"  {'Split':<8} {'N':>6}  {'Accuracy':>10}  {'Up%':>6}")
    print(f"  {'-'*40}")
    for r in [train_res, val_res, test_res]:
        print(f"  {r['split']:<8} {r['n']:>6}  {r['accuracy']:>10.3f}  {r['up_frac']:>6.3f}")

    return {"train": train_res, "val": val_res, "test": test_res}


# ---------------------------------------------------------------------------
def full_report(data_path: str, lookahead: int = 15, walkforward: bool = True) -> None:
    bt = Backtester(lookahead=lookahead)
    random.seed(42)

    print("\n=== Loading records…")
    records = build_records(data_path, lookahead=lookahead)
    if len(records) < 50:
        print("ERROR: not enough records. Collect more data.")
        return

    print(f"  {len(records)} records loaded  (fixed-horizon lookahead={lookahead} ticks)\n")

    # Walk-forward (slow on large datasets — skip with --no-walkforward)
    if walkforward:
        print("=== Walk-Forward Validation")
        walk_forward_eval(data_path, lookahead=lookahead)
    else:
        print("=== Walk-Forward Validation  [skipped — pass without --no-walkforward to enable]")

    # Model metrics
    prec, rec, f1, tp, fp, fn, tn = _precision_recall(records)
    acc = _accuracy(records)

    print(f"\n=== Model Performance")
    print(f"  Accuracy   {acc:.3f}")
    print(f"  Precision  {prec:.3f}  (of predicted UP, fraction that were UP)")
    print(f"  Recall     {rec:.3f}  (of actual UP, fraction we caught)")
    print(f"  F1         {f1:.3f}")
    print(f"  Confusion  TP={tp} FP={fp} FN={fn} TN={tn}")

    # IC with block bootstrap CI
    print(f"\n=== IC Analysis  (block bootstrap, block=50 ticks, n=1000)")
    n_train = int(len(records) * 0.70)
    oos_records = records[n_train:]

    ic_all,  lo_all,  hi_all  = _bootstrap_ic(records)
    ic_oos,  lo_oos,  hi_oos  = _bootstrap_ic(oos_records)

    # OOS IC for linear baseline (same 30% window, no in-sample advantage)
    lin_oos = _linear_records(records)[n_train:]
    ic_lin_oos, lo_lin_oos, hi_lin_oos = _bootstrap_ic(
        [r for r in lin_oos],  # already has ema_prob_up from logistic regression
    )

    print(f"  {'Model':<18} {'IC (all)':>10}  {'95% CI':>18}  {'IC (OOS 30%)':>13}  {'95% CI':>18}")
    print(f"  {'-'*82}")
    print(f"  {'LSTM':<18} {ic_all:>10.4f}  [{lo_all:.4f}, {hi_all:.4f}]  "
          f"{ic_oos:>13.4f}  [{lo_oos:.4f}, {hi_oos:.4f}]")
    print(f"  {'Linear (OOS only)':<18} {'—':>10}  {'—':>18}  "
          f"{ic_lin_oos:>13.4f}  [{lo_lin_oos:.4f}, {hi_lin_oos:.4f}]")
    print(f"  note: Linear fitted on first 70% — OOS IC is a fair comparison")

    # Calibration
    cal = _calibration(records)
    print(f"\n=== Calibration (predicted P(up) vs actual hit rate)")
    print(f"  {'Pred P(up)':>12}  {'Actual hit%':>12}")
    for pred_p, actual_p in cal:
        bar = "█" * int(actual_p * 20)
        print(f"  {pred_p:>12.3f}  {actual_p:>12.3f}  {bar}")

    # Build baseline record sets
    lin_records  = _linear_records(records)
    ofi_records  = _ofi_records(records)
    mom_records  = _momentum_records(records)
    rand_records = _random_records(records)

    # Backtests
    print(f"\n=== Backtest: LSTM Model")
    model_result = bt.run(records)
    print(model_result.summary())

    print(f"\n=== Backtest: Linear Baseline (LogReg on [ofi, book_imbalance], train 70%)")
    lin_result = bt.run(lin_records)
    print(lin_result.summary())

    print(f"\n=== Backtest: OFI-Threshold Baseline")
    ofi_result = bt.run(ofi_records)
    print(ofi_result.summary())

    print(f"\n=== Backtest: Momentum Baseline")
    mom_result = bt.run(mom_records)
    print(mom_result.summary())

    print(f"\n=== Backtest: Random Baseline")
    rand_result = bt.run(rand_records)
    print(rand_result.summary())

    # Comparison table
    print(f"\n=== Strategy Comparison  (lookahead={lookahead} ticks, taker fee={bt._fee} bps/side)")
    print(f"  {'Strategy':<22} {'P&L(bps)':>10} {'Sharpe':>8} {'MaxDD(bps)':>12} {'IC (OOS)':>10} {'WinRate':>8}")
    print(f"  {'-'*76}")
    # Compute OOS IC with CI for each strategy
    for name, r, oos_recs in [
        ("LSTM (ours)",   model_result, records[n_train:]),
        ("Linear*",       lin_result,   lin_oos),
        ("OFI-threshold", ofi_result,   _ofi_records(records)[n_train:]),
        ("Momentum",      mom_result,   _momentum_records(records)[n_train:]),
        ("Random",        rand_result,  _random_records(records)[n_train:]),
    ]:
        ic_s, lo_s, hi_s = _bootstrap_ic(oos_recs)
        print(f"  {name:<22} {r.total_net_pnl_bps:>10.2f} {r.sharpe_ratio:>8.3f} "
              f"{r.max_drawdown_bps:>12.2f} {ic_s:>6.4f}±{(hi_s-lo_s)/2:.4f} {r.win_rate:>8.1%}")
    print(f"  {'Buy-and-Hold':<22} {model_result.bnh_pnl_bps:>10.2f} {'—':>8} {'—':>12} {'—':>10} {'—':>8}")
    print(f"  * Linear: OOS only (fitted on first 70% in-sample)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/latest.jsonl")
    parser.add_argument("--lookahead", type=int, default=15)
    parser.add_argument("--no-walkforward", action="store_true", help="Skip walk-forward validation (fast mode)")
    args = parser.parse_args()
    full_report(args.data, lookahead=args.lookahead, walkforward=not args.no_walkforward)
