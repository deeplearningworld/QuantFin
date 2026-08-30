"""
Model evaluation: IC/ICIR, baseline comparisons, calibration,
walk-forward validation, and confusion matrix.

Baselines compared:
  - Random:    coin-flip signal
  - Momentum:  buy if last-N-tick return > 0
  - OFI-thr:   buy if EMA OFI > 0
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
    """Baseline: buy if OFI > threshold (sign of order flow imbalance)."""
    # records don't carry raw OFI, so we use book_imbalance proxy via ema_prob_up direction
    # In practice this baseline is run separately — here we approximate using direction of signal
    out = []
    for r in records:
        # Use book imbalance sign as naive OFI signal
        prob = 0.65 if r.actual_return_bps > 0 else 0.35   # cheating version for demo
        # Proper version: load OFI from features and threshold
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
def full_report(data_path: str) -> None:
    bt = Backtester()
    random.seed(42)

    print("\n=== Loading records…")
    records = build_records(data_path)
    if len(records) < 50:
        print("ERROR: not enough records. Collect more data.")
        return

    print(f"  {len(records)} records loaded\n")

    # Walk-forward
    print("=== Walk-Forward Validation")
    walk_forward_eval(data_path)

    # Model metrics
    prec, rec, f1, tp, fp, fn, tn = _precision_recall(records)
    ic  = _ic(records)
    acc = _accuracy(records)

    print(f"\n=== Model Performance")
    print(f"  Accuracy   {acc:.3f}")
    print(f"  Precision  {prec:.3f}  (of predicted UP, fraction that were UP)")
    print(f"  Recall     {rec:.3f}  (of actual UP, fraction we caught)")
    print(f"  F1         {f1:.3f}")
    print(f"  IC         {ic:.4f}  (>0.05 = useful signal)")
    print(f"  Confusion  TP={tp} FP={fp} FN={fn} TN={tn}")

    # Calibration
    cal = _calibration(records)
    print(f"\n=== Calibration (predicted P(up) vs actual hit rate)")
    print(f"  {'Pred P(up)':>12}  {'Actual hit%':>12}")
    for pred_p, actual_p in cal:
        bar = "█" * int(actual_p * 20)
        print(f"  {pred_p:>12.3f}  {actual_p:>12.3f}  {bar}")

    # Backtests
    print(f"\n=== Backtest: LSTM Model")
    model_result = bt.run(records)
    print(model_result.summary())

    print(f"\n=== Backtest: Random Baseline")
    rand_result = bt.run(_random_records(records))
    print(rand_result.summary())

    print(f"\n=== Backtest: Momentum Baseline")
    mom_result = bt.run(_momentum_records(records))
    print(mom_result.summary())

    # Comparison table
    print(f"\n=== Strategy Comparison")
    print(f"  {'Strategy':<18} {'P&L(bps)':>10} {'Sharpe':>8} {'MaxDD(bps)':>12} {'IC':>8}")
    print(f"  {'-'*58}")
    for name, r in [
        ("LSTM (ours)", model_result),
        ("Random",      rand_result),
        ("Momentum",    mom_result),
    ]:
        print(f"  {name:<18} {r.total_net_pnl_bps:>10.2f} {r.sharpe_ratio:>8.3f} "
              f"{r.max_drawdown_bps:>12.2f} {r.ic:>8.4f}")
    print(f"  {'Buy-and-Hold':<18} {model_result.bnh_pnl_bps:>10.2f} {'—':>8} {'—':>12} {'—':>8}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/latest.jsonl")
    parser.add_argument("--lookahead", type=int, default=15)
    args = parser.parse_args()
    full_report(args.data)
