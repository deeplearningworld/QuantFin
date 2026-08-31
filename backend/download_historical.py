"""
Download historical BTCUSDT aggTrades from data.binance.vision and reconstruct
LOBSnapshot objects suitable for training the OFI-LSTM.

Since Binance's public archive only has trades (not full order book snapshots),
we reconstruct LOB features as follows:
  - mid_price   : last trade price in each 100ms window
  - spread      : rolling realized spread (Roll 1984 estimator), min 0.01 USDT
  - book_imbal  : rolling 10-sec net buy/sell volume ratio
  - bid/ask lvls: 5 synthetic levels with exponential size decay, quantities
                  slightly tilted toward dominant side (buy vs sell pressure)
  - trade_sign  : +1 buy-initiated, -1 sell-initiated in the 100ms window

This gives ~10× more training data across diverse market regimes (different
UTC hours → Asian / EU / NY sessions; different days → trending and ranging).

Usage:
    python download_historical.py --days 14 --end-date 2026-08-25
    python download_historical.py --days 7  --end-date 2026-08-25 --window 60
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import urllib.request
import zipfile
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np


BASE_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
SYMBOL   = "BTCUSDT"
TICK_BPS = 0.01   # USDT tick size for BTCUSDT

# Rotate start-hour across days to sample different trading sessions
# (0=Asia-late, 4=Asia-close/EU-pre, 8=EU-open, 12=EU-mid, 14=NY-open, ...)
_SESSION_HOURS = [0, 3, 6, 8, 10, 12, 14, 16, 18, 20, 22, 1, 5, 9]


def _download_zip(date_str: str) -> Optional[bytes]:
    url = (f"{BASE_URL}/data/spot/daily/aggTrades/{SYMBOL}/"
           f"{SYMBOL}-aggTrades-{date_str}.zip")
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.read()
    except Exception as e:
        print(f"    [!] Could not download {date_str}: {e}")
        return None


def _parse_zip(raw: bytes, start_us: int, end_us: int):
    """Yield (timestamp_us, price, qty, is_buy) rows within [start_us, end_us)."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        with z.open(z.namelist()[0]) as f:
            for line in f:
                parts = line.decode().strip().split(",")
                if len(parts) < 7:
                    continue
                ts  = int(parts[5])
                if ts < start_us:
                    continue
                if ts >= end_us:
                    break
                price  = float(parts[1])
                qty    = float(parts[2])
                is_buy = parts[6].strip() == "False"   # is_buyer_maker=False → buyer initiated
                yield ts, price, qty, is_buy


def _reconstruct_snapshots(
    trades: list,          # [(ts_us, price, qty, is_buy), ...]
    window_size_us: int = 100_000,   # 100ms = 10 Hz
    roll_secs: float = 10.0,
) -> List[dict]:
    """
    Group trades into 100ms bins, compute rolling features, and return
    a list of LOBSnapshot-compatible dicts.
    """
    if not trades:
        return []

    # --- Group into 100ms bins ---
    bins: dict[int, list] = {}
    for ts, price, qty, is_buy in trades:
        key = (ts // window_size_us) * window_size_us
        bins.setdefault(key, []).append((ts, price, qty, is_buy))

    # Fill any missing bins between first and last
    t_start = min(bins)
    t_end   = max(bins)
    all_keys = range(t_start, t_end + window_size_us, window_size_us)

    roll_n   = int(roll_secs * 1e6 / window_size_us)   # windows in roll_secs
    buy_dq: deque[float]  = deque()
    sell_dq: deque[float] = deque()
    price_dq: deque[float] = deque()
    last_price  = trades[0][1]
    last_spread = TICK_BPS

    # For Roll spread estimator: cov(r_t, r_{t-1})
    ret_dq: deque[float] = deque(maxlen=60)
    prev_price = last_price

    snapshots = []

    for key in all_keys:
        window = bins.get(key, [])

        if window:
            prices   = [t[1] for t in window]
            qtys     = [t[2] for t in window]
            buy_vol  = sum(t[2] for t in window if t[3])
            sell_vol = sum(t[2] for t in window if not t[3])
            last_price = prices[-1]
            last_qty   = qtys[-1]
            sign = 1.0 if buy_vol >= sell_vol else -1.0
        else:
            buy_vol  = 0.0
            sell_vol = 0.0
            last_qty = 0.0
            sign     = 0.0

        # Rolling buy/sell buffers
        buy_dq.append(buy_vol)
        sell_dq.append(sell_vol)
        price_dq.append(last_price)
        if len(buy_dq) > roll_n:
            buy_dq.popleft()
            sell_dq.popleft()
            price_dq.popleft()

        total_roll = sum(buy_dq) + sum(sell_dq)
        book_imb = ((sum(buy_dq) - sum(sell_dq)) / total_roll
                    if total_roll > 1e-9 else 0.0)

        # Roll spread estimator from recent price returns
        ret = (last_price - prev_price) / prev_price if prev_price else 0.0
        ret_dq.append(ret)
        prev_price = last_price
        if len(ret_dq) >= 4:
            rets = list(ret_dq)
            cov = float(np.cov(rets[:-1], rets[1:])[0, 1])
            last_spread = max(TICK_BPS, 2.0 * math.sqrt(max(0.0, -cov)) * last_price)
        else:
            last_spread = max(TICK_BPS, last_price * 1e-5)

        # Build 5 bid/ask levels
        half_spread = last_spread / 2.0
        best_bid = last_price - half_spread
        best_ask = last_price + half_spread

        # Base level sizes: exponentially decaying, typical BTC LOB
        base_sizes = [max(0.01, 8.0 * math.exp(-0.5 * i)) for i in range(5)]
        # Tilt toward dominant side based on rolling imbalance
        bid_tilt = 1.0 + max(-0.4, min(0.4, book_imb * 0.5))
        ask_tilt = 2.0 - bid_tilt

        bids = [{"price": round(best_bid - i * last_spread, 2),
                 "quantity": round(base_sizes[i] * bid_tilt, 4)}
                for i in range(5)]
        asks = [{"price": round(best_ask + i * last_spread, 2),
                 "quantity": round(base_sizes[i] * ask_tilt, 4)}
                for i in range(5)]

        snap = {
            "timestamp": key,
            "symbol": "BTC-USDT",
            "bids": bids,
            "asks": asks,
            "last_trade_price": last_price,
            "last_trade_qty": last_qty,
        }
        snapshots.append(snap)

    return snapshots


def download_days(
    days: int,
    end_date: str,
    window_minutes: int,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    total_snaps = 0
    for i in range(days - 1, -1, -1):
        day_dt   = end_dt - timedelta(days=i)
        date_str = day_dt.strftime("%Y-%m-%d")
        hour     = _SESSION_HOURS[i % len(_SESSION_HOURS)]
        start_us = int((day_dt.replace(hour=hour, minute=0, second=0, microsecond=0)
                        .timestamp() * 1_000_000))
        end_us   = start_us + window_minutes * 60 * 1_000_000

        out_path = output_dir / f"btcusdt_hist_{date_str}_{hour:02d}h.jsonl"
        if out_path.exists():
            n = sum(1 for _ in open(out_path))
            print(f"  {date_str} {hour:02d}:00 UTC — already downloaded ({n} snaps), skipping")
            total_snaps += n
            continue

        print(f"  {date_str} {hour:02d}:00 UTC — downloading aggTrades…", end="", flush=True)
        raw = _download_zip(date_str)
        if raw is None:
            continue
        print(f" {len(raw)//1024}KB", end="", flush=True)

        trades = list(_parse_zip(raw, start_us, end_us))
        print(f"  →  {len(trades)} trades", end="", flush=True)

        if len(trades) < 10:
            print("  [skip: too few trades]")
            continue

        snaps = _reconstruct_snapshots(trades)
        print(f"  →  {len(snaps)} snapshots")

        with open(out_path, "w") as f:
            for s in snaps:
                f.write(json.dumps(s) + "\n")

        total_snaps += len(snaps)

    print(f"\nTotal snapshots downloaded: {total_snaps}")
    print("Run merge_and_retrain.sh (or scripts/collect_and_retrain.sh) to retrain.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days",       type=int,   default=14,          help="Number of past days to download")
    parser.add_argument("--end-date",   type=str,   default="2026-08-25", help="Last date to include (YYYY-MM-DD)")
    parser.add_argument("--window",     type=int,   default=30,           help="Minutes of data to extract per day")
    parser.add_argument("--output-dir", type=str,   default="data",       help="Directory to write .jsonl files")
    args = parser.parse_args()

    print(f"Downloading {args.days} days of BTCUSDT aggTrades ({args.window} min each)")
    print(f"End date: {args.end_date}  |  Rotating session hours for regime diversity\n")

    download_days(
        days=args.days,
        end_date=args.end_date,
        window_minutes=args.window,
        output_dir=Path(args.output_dir),
    )
