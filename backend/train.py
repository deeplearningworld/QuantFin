"""
Train the OFI predictor.

Sources:
  --source sim   (default) Synthetic LOB from simulator — fast, always available
  --source real            Real data collected by collect_data.py

Usage:
    python train.py                          # synthetic, default settings
    python train.py --source real            # real Binance data (must collect first)
    python train.py --steps 10000 --epochs 40
    python train.py --source real --epochs 50
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from feature_engine import FeatureEngine
from models.ofi_model import OFIPredictor, WEIGHT_PATH
from schemas import LOBSnapshot

DATA_DIR = Path(__file__).parent / "data"
LATEST_REAL = DATA_DIR / "latest.jsonl"

LOOKAHEAD = 15
SEQ_LEN = 50
DEFAULT_STEPS = 7000
DEFAULT_EPOCHS = 35
BATCH = 128
LR = 5e-4
PATIENCE = 7


# ------------------------------------------------------------------
def build_sequences(raw_rows: list, mids: list, lookahead: int):
    seqs, labels = [], []
    for i in range(SEQ_LEN, len(mids) - lookahead):
        window = np.array(raw_rows[i - SEQ_LEN: i], dtype=np.float32)
        mean = window.mean(axis=0)
        std = window.std(axis=0) + 1e-8
        seqs.append((window - mean) / std)

        future_ret = (mids[i + lookahead] - mids[i]) / (mids[i] + 1e-9)
        labels.append([1.0 if future_ret > 0 else 0.0, future_ret * 10_000.0])

    X = torch.tensor(np.array(seqs), dtype=torch.float32)
    y = torch.tensor(np.array(labels, dtype=np.float32))
    return X, y


def generate_synthetic(n_steps: int, lookahead: int):
    from simulator import LOBSimulator
    print(f"  Generating {n_steps} synthetic LOB ticks…")
    sim = LOBSimulator(hz=10_000.0)
    engine = FeatureEngine(window=SEQ_LEN)
    raw_rows, mids = [], []
    for _ in range(n_steps):
        snap = sim._generate()
        feat, _ = engine.extract(snap)
        if engine._ema is not None:
            raw_rows.append(list(engine._ema))
            mids.append(feat.mid_price)
    return build_sequences(raw_rows, mids, lookahead)


def load_real(path: Path, lookahead: int):
    print(f"  Loading real data from {path}…")
    engine = FeatureEngine(window=SEQ_LEN)
    raw_rows, mids = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            snap = LOBSnapshot.model_validate_json(line)
            feat, _ = engine.extract(snap)
            if engine._ema is not None:
                raw_rows.append(list(engine._ema))
                mids.append(feat.mid_price)
    print(f"  Parsed {len(mids)} snapshots from real data")
    return build_sequences(raw_rows, mids, lookahead)


# ------------------------------------------------------------------
def train_model(X: torch.Tensor, y: torch.Tensor, epochs: int) -> None:
    up_frac = y[:, 0].mean().item()
    print(f"  Dataset: {len(X)} seqs | up={up_frac:.3f} | bps_std={y[:,1].std().item():.3f}")

    n_val = max(64, int(0.15 * len(X)))
    ds_train, ds_val = random_split(TensorDataset(X, y), [len(X) - n_val, n_val])
    dl_train = DataLoader(ds_train, batch_size=BATCH, shuffle=True, drop_last=True)
    dl_val = DataLoader(ds_val, batch_size=BATCH)

    model = OFIPredictor()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, steps_per_epoch=len(dl_train), epochs=epochs,
    )
    dir_loss_fn = nn.BCEWithLogitsLoss()
    move_loss_fn = nn.HuberLoss(delta=5.0)

    best_val = float("inf")
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in dl_train:
            dl, mb = model(xb)
            loss = dir_loss_fn(dl, yb[:, 0]) + 0.1 * move_loss_fn(mb, yb[:, 1])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in dl_val:
                dl, mb = model(xb)
                val_loss += (dir_loss_fn(dl, yb[:, 0]) + 0.1 * move_loss_fn(mb, yb[:, 1])).item()
                correct += ((dl > 0).float() == yb[:, 0]).sum().item()
                total += len(yb)

        train_loss /= len(dl_train)
        val_loss /= len(dl_val)
        acc = correct / total
        print(f"  epoch {epoch:3d}/{epochs}  train={train_loss:.4f}  val={val_loss:.4f}  acc={acc:.3f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), WEIGHT_PATH)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  Early stop at epoch {epoch}")
                break

    print(f"\n  Best val loss: {best_val:.4f}  →  {WEIGHT_PATH}")


# ------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["sim", "real"], default="sim")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help="Ticks to generate (sim mode only)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--data", type=str, default=None,
                        help="Path to .jsonl file (real mode). Defaults to data/latest.jsonl")
    args = parser.parse_args()

    t0 = time.time()
    print(f"\n=== OFI Predictor Training  [source={args.source}] ===")

    if args.source == "real":
        data_path = Path(args.data) if args.data else LATEST_REAL
        if not data_path.exists():
            print(f"ERROR: {data_path} not found. Run collect_data.py first.")
            return
        X, y = load_real(data_path, LOOKAHEAD)
    else:
        X, y = generate_synthetic(args.steps, LOOKAHEAD)

    if len(X) < 200:
        print(f"ERROR: only {len(X)} sequences — need at least 200. Collect more data.")
        return

    train_model(X, y, args.epochs)
    print(f"  Total time: {time.time() - t0:.1f}s\n")


if __name__ == "__main__":
    main()
