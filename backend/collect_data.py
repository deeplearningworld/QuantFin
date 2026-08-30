"""
Collect real Binance LOB snapshots to disk for retraining.

Usage:
    python collect_data.py                  # collect 5 minutes
    python collect_data.py --minutes 15     # collect 15 minutes
    python collect_data.py --minutes 30     # recommended for retraining

Data is saved as JSON Lines in backend/data/btcusdt_<timestamp>.jsonl
Each line is a LOBSnapshot serialised to JSON.

After collection, retrain with:
    python train.py --source real
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

from binance_feed import BinanceFeed
from schemas import LOBSnapshot

DATA_DIR = Path(__file__).parent / "data"
LATEST_SYMLINK = DATA_DIR / "latest.jsonl"


async def collect(minutes: float) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    out_path = DATA_DIR / f"btcusdt_{int(time.time())}.jsonl"

    feed = BinanceFeed()
    count = 0
    deadline = time.monotonic() + minutes * 60
    start = time.monotonic()

    print(f"Collecting real BTC-USDT LOB data for {minutes:.1f} min → {out_path}")
    print("Press Ctrl+C to stop early.\n")

    with open(out_path, "w") as f:
        async for snap in feed.stream():
            f.write(snap.model_dump_json() + "\n")
            f.flush()
            count += 1
            elapsed = time.monotonic() - start
            remaining = max(0, deadline - time.monotonic())

            if count % 50 == 0:
                rate = count / max(elapsed, 0.001)
                print(
                    f"  {count:>6} snaps | {elapsed:5.1f}s elapsed | "
                    f"{remaining:5.1f}s left | {rate:.1f} snap/s"
                )

            if time.monotonic() >= deadline:
                break

    # Update symlink so train.py --source real always finds the latest file
    if LATEST_SYMLINK.is_symlink():
        LATEST_SYMLINK.unlink()
    LATEST_SYMLINK.symlink_to(out_path.name)

    elapsed = time.monotonic() - start
    print(f"\nSaved {count} snapshots in {elapsed:.1f}s  →  {out_path}")
    print(f"Symlinked as {LATEST_SYMLINK}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Binance LOB data")
    parser.add_argument("--minutes", type=float, default=5.0,
                        help="Collection duration in minutes (default: 5)")
    args = parser.parse_args()

    if args.minutes < 1:
        print("Warning: <1 minute gives very few training samples.")

    try:
        asyncio.run(collect(args.minutes))
    except KeyboardInterrupt:
        print("\nCollection stopped by user.")
        sys.exit(0)


if __name__ == "__main__":
    main()
