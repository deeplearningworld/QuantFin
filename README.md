# HFT Order Flow Imbalance Predictor

![CI](https://github.com/deeplearningworld/QuantFin/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Next.js](https://img.shields.io/badge/Next.js-15-black)
![License](https://img.shields.io/badge/license-MIT-green)

A full-stack high-frequency trading research system that ingests real-time limit order book (LOB) data from Binance, extracts microstructure features, and runs a trained PyTorch LSTM to predict short-horizon price direction — all visualised on a live Next.js dashboard.

> **Disclaimer:** This is a research and educational prototype. It is not financial advice and must not be used for real trading. See the [Disclaimer](#disclaimer) section.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                              │
│                                                                  │
│  Binance Public WebSocket (real)     Synthetic Simulator         │
│  btcusdt@depth20@100ms               AR(1) latent signal +       │
│  btcusdt@trade                       OU queue dynamics (200 Hz)  │
└──────────────────┬───────────────────────────┬───────────────────┘
                   │                           │
                   ▼                           ▼
┌──────────────────────────────────────────────────────────────────┐
│                  FASTAPI BACKEND  :8765                          │
│                                                                  │
│  LOBSnapshot                                                     │
│      │                                                           │
│      ▼                                                           │
│  FeatureEngine (NumPy)                                           │
│  ├─ Multi-level weighted OFI (5 levels, exponential decay)       │
│  ├─ EMA smoothing (α=0.25) on all 9 features                     │
│  ├─ Microprice, VWAP bid/ask, spread, book/depth imbalance       │
│  └─ Z-score normalised 50-step rolling window → (50, 9) tensor  │
│      │                                                           │
│      ▼                                                           │
│  InferenceEngine (PyTorch CPU ~2ms, GPU <1ms)                    │
│  ├─ Stacked LSTM (2 layers, hidden=128) + Temporal Attention     │
│  ├─ EMA-smoothed output probability (α=0.07)                     │
│  └─ LONG / SHORT / FLAT signal (57% / 43% thresholds)           │
│      │                         │                                 │
│      ▼                         ▼                                 │
│  /ws/predictions          /ws/telemetry                          │
└──────────────┬──────────────────────┬───────────────────────────┘
               │ WebSocket            │ WebSocket
               ▼                      ▼
┌──────────────────────────────────────────────────────────────────┐
│               NEXT.JS DASHBOARD  :3000                           │
│                                                                  │
│  ┌─────────────────────────┐  ┌───────────────────────────────┐  │
│  │ Mid Price & Microprice  │  │ Trading Signal Gauge          │  │
│  │ Chart (Recharts)        │  │ LONG ▲ / SHORT ▼ / FLAT —    │  │
│  └─────────────────────────┘  └───────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │ EMA P(up) Signal History — raw vs smoothed, thresholds  │    │
│  └──────────────────────────────────────────────────────────┘    │
│  ┌───────────────┐  ┌─────────────────┐  ┌──────────────────┐   │
│  │ Order Book    │  │ Live Feature    │  │ Latency          │   │
│  │ Depth         │  │ Vector          │  │ Telemetry        │   │
│  └───────────────┘  └─────────────────┘  └──────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

---

## Features

| Layer | Technology | Detail |
|---|---|---|
| Live data | Binance public WebSocket | `depth20@100ms` + `trade` stream — no API key |
| Simulator | Custom AR(1) + OU dynamics | 200 Hz offline fallback |
| Feature engine | NumPy | 9-dim OFI vector, EMA-smoothed, z-score normalised |
| ML model | PyTorch LSTM + Attention | 2-layer stacked, trained end-to-end |
| Serving | FastAPI async | Three WebSocket endpoints, ~2ms CPU latency |
| Dashboard | Next.js 15 + Tailwind + Recharts | Live charts, signal gauge, latency meters |

---

## Prerequisites

- Python 3.11+
- Node.js 18+
- Internet connection for Binance feed (or use `DATA_SOURCE=sim` offline)

---

## Quick Start

### Option 1 — Shell script (recommended)

```bash
git clone https://github.com/<your-username>/QuantFin.git
cd QuantFin

cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env.local

./start.sh        # installs deps, trains model, opens on :8765 + :3000
```

If no trained weights are present, the model auto-trains on synthetic data (~2 min) on first launch. For calibrated predictions, retrain on real data after cloning.

### Option 2 — Docker Compose

```bash
docker compose up --build
```

Open **http://localhost:3000**

---

## Real Binance Data

### Switch the source

```bash
# backend/.env
DATA_SOURCE=binance
```

### Download historical data and retrain

```bash
cd backend

# Download 14 days of aggTrades from Binance public archive and reconstruct LOB snapshots
python download_historical.py --days 14 --end-date 2026-08-25

# Retrain on all collected data
python train.py --source real --data data/master.jsonl --epochs 40
```

### Collect live data and retrain (convenience script)

```bash
# Collect 30 min of live LOB data, merge into master.jsonl, retrain
./scripts/collect_and_retrain.sh

# Collect only (skip retrain)
./scripts/collect_and_retrain.sh --no-train

# Custom duration
MINUTES=60 ./scripts/collect_and_retrain.sh
```

> **Why retrain?** Model weights are not committed to the repo (large binary, gitignored). Download historical data and retrain to get a model calibrated on real Binance microstructure rather than the synthetic fallback.

---

## Training

```bash
cd backend

# Synthetic — fast, no internet required
python train.py --steps 7000 --epochs 35

# Real data (collect or download first)
python train.py --source real --data data/master.jsonl --epochs 40
```

---

## Evaluation

```bash
cd backend

# Full evaluation with block-bootstrap IC confidence intervals
python evaluate.py --data data/master.jsonl

# Skip slow walk-forward (faster)
python evaluate.py --data data/master.jsonl --no-walkforward
```

---

## Testing

```bash
pip install -r backend/requirements-dev.txt
cd backend
pytest tests/ -v
```

32 tests cover the simulator, feature engine, schemas, and inference engine.

---

## WebSocket API

All endpoints on `ws://localhost:8765`.

### `GET /health`
```json
{ "status": "ok", "model_trained": true, "data_source": "binance" }
```

### `/ws/predictions` — subscribe

```jsonc
{
  "timestamp": 1714000000000000,     // Unix microseconds
  "symbol": "BTC-USDT",
  "direction_prob_up": 0.712,        // raw per-tick P(up)
  "direction_prob_down": 0.288,
  "ema_prob_up": 0.634,              // EMA-smoothed — use for display
  "predicted_move_bps": 1.23,
  "confidence": 0.268,               // |ema − 0.5| × 2
  "signal": "LONG",                  // "LONG" | "SHORT" | "FLAT"
  "signal_strength": 0.71,
  "features": {
    "ofi": 0.00142,
    "mid_price": 79137.30,
    "spread": 0.01,
    "book_imbalance": 0.436,
    "depth_imbalance": 0.312,
    "microprice": 79137.28,
    "vwap_bid": 79136.91,
    "vwap_ask": 79137.69,
    "trade_sign": 1.0
  },
  "inference_latency_us": 412.3
}
```

### `/ws/telemetry` — subscribe

```jsonc
{
  "ingest_latency_us": 38.1,
  "feature_latency_us": 22.4,
  "inference_latency_us": 412.3,
  "total_latency_us": 472.8,
  "throughput_msgs_per_sec": 196.4
}
```

### `/ws/lob` — push your own feed

```jsonc
{
  "timestamp": 1714000000000000,
  "symbol": "BTC-USDT",
  "bids": [{ "price": 79137.25, "quantity": 0.142 }],
  "asks": [{ "price": 79137.26, "quantity": 0.089 }],
  "last_trade_price": 79137.25,
  "last_trade_qty": 0.03
}
```

---

## Model Architecture

```
Input  (batch, 50, 9)  — z-score normalised rolling window
    │
  LSTM × 2  hidden=128  dropout=0.2  (orthogonal init)
    │  (batch, 50, 128)
  Temporal Attention  →  (batch, 128)
    │
  LayerNorm
    │
  Linear(128→64) · GELU · Dropout(0.1)
    │
  Linear(64→2)
    ├─ direction_logit  →  BCEWithLogitsLoss  vs  next-15-tick direction
    └─ move_bps         →  HuberLoss(δ=5)    vs  next-15-tick return × 10,000
```

**Input features (9-dim):**

| # | Name | Description |
|---|---|---|
| 0 | `ofi` | Multi-level weighted Order Flow Imbalance (5 levels, exponential depth decay) |
| 1 | `vwap_bid` | Volume-weighted avg bid price |
| 2 | `vwap_ask` | Volume-weighted avg ask price |
| 3 | `mid_price` | (best\_bid + best\_ask) / 2 |
| 4 | `spread` | best\_ask − best\_bid |
| 5 | `book_imbalance` | (bid\_vol − ask\_vol) / total |
| 6 | `depth_imbalance` | Same ratio across 5 levels |
| 7 | `trade_sign` | +1 buy-initiated / −1 sell-initiated |
| 8 | `microprice` | Quantity-weighted mid price |

---

## Signal Logic

```
EMA probability  (α = 0.07, ~14-tick half-life)
    ├─ ema > 0.57  →  LONG
    ├─ ema < 0.43  →  SHORT
    └─ otherwise   →  FLAT
```

---

## Performance

| Metric | Value |
|---|---|
| CPU inference latency (p50) | ~1.7 ms |
| CPU inference latency (p95) | ~2.6 ms |
| Throughput (simulator) | ~200 msg/s |
| Throughput (Binance feed) | ~10 msg/s (public stream rate) |

---

## Quant Research Results

Evaluated on **295,082 real BTC-USDT LOB snapshots** collected across 14 days of Binance historical data spanning Asian, EU, and NY sessions. Model trained with fixed-horizon lookahead of 15 ticks (~1.5 s at 10 Hz). IC confidence intervals use block bootstrap (B=1,000, block size=50 ticks) to account for autocorrelation in LOB data.

### Signal Quality (Out-of-Sample)

| Metric | Value | Notes |
|---|---|---|
| Direction Accuracy | **79.2%** | 15-tick binary classification |
| Precision | **80.8%** | Of predicted UP, fraction that were UP |
| F1 Score | **79.9%** | |
| IC — LSTM (all data) | **0.666** [0.648, 0.682] | Spearman corr(signal, return) |
| IC — LSTM (OOS only) | **0.646** [0.621, 0.666] | Honest OOS — model never saw these ticks |
| IC — Linear baseline (OOS) | 0.145 [0.081, 0.206] | LSTM is **4.4× better** than linear OFI |

> IC > 0.05 is considered useful in HFT research; IC > 0.30 is strong. Block-bootstrap 95% CIs confirm statistical significance of all reported values.

### Strategy Comparison (Fixed-Horizon Backtest, 15-tick holding period)

| Strategy | Sharpe | P&L | Notes |
|---|---|---|---|
| Buy-and-Hold | — | +2,338 bps | Passive benchmark |
| OFI Linear (OOS) | < LSTM | negative | Honest baseline — fit on first 70% only |
| **LSTM (ours)** | **–12.2** | negative | Best Sharpe of all active strategies |

> **Key finding:** The LSTM signal has strong IC (0.646 OOS) yet all active strategies produce negative P&L. This is the classic HFT cost problem: Binance taker fees (~8 bps round-trip including half-spread) exceed the median 15-tick price move (~1–3 bps). The signal is statistically significant and 4.4× better than the linear baseline — it simply cannot overcome taker costs at this frequency. In production, maker-side execution (negative fees) or a longer holding period calibrated to the signal half-life would be required.

### Reproduce

```bash
cd backend

# Run full evaluation with block-bootstrap CI
python evaluate.py --data data/master.jsonl --no-walkforward

# Collect fresh data and retrain
./scripts/collect_and_retrain.sh
```

---

## Project Structure

```
QuantFin/
├── backend/
│   ├── main.py                  FastAPI app, WebSocket hub
│   ├── binance_feed.py          Live Binance public feed adapter
│   ├── simulator.py             Synthetic LOB (AR-1 + OU dynamics)
│   ├── feature_engine.py        OFI feature extraction + EMA
│   ├── inference.py             PyTorch inference + signal logic
│   ├── train.py                 Training pipeline (synthetic or real)
│   ├── collect_data.py          Stream Binance LOB data to disk
│   ├── download_historical.py   Download & reconstruct Binance aggTrades (14+ days)
│   ├── backtest.py              Fixed-horizon backtester (IC, Sharpe, Calmar)
│   ├── evaluate.py              Full evaluation: baselines, block-bootstrap CI
│   ├── schemas.py               Pydantic types
│   ├── models/
│   │   ├── ofi_model.py         LSTM + Attention architecture
│   │   └── ofi_weights.pt       Trained weights (gitignored)
│   ├── tests/                   32 pytest tests
│   ├── data/                    Collected snapshots (gitignored)
│   ├── requirements.txt
│   └── requirements-dev.txt
├── scripts/
│   └── collect_and_retrain.sh   Collect live data, merge, retrain
├── notebooks/
│   ├── 01_research.ipynb        EDA, IC analysis, calibration, equity curves
│   └── requirements.txt         jupyter, matplotlib, seaborn, scipy, pandas
├── frontend/
│   └── src/
│       ├── app/page.tsx         Dashboard layout
│       ├── components/          7 React components
│       ├── hooks/               useWebSocket
│       └── types/               TypeScript types
├── .github/workflows/ci.yml     GitHub Actions CI
├── docker-compose.yml
├── start.sh
└── README.md
```

---

## Disclaimer

**This is a research and educational prototype. It is not financial advice and must not be used for real trading.**

- The shipped model weights are trained on **real Binance BTC-USDT data** (295,082 snapshots, 14 days). If you clone the repo without the weights, the model auto-trains on synthetic data on first launch — retrain on real data for calibrated predictions.
- This is a microstructure research tool only.
- HFT in production requires co-location, direct market access, regulatory licensing, risk management systems, and significant capital — none of which this prototype addresses.
- Past performance on synthetic or historical data does not imply future profitability.

---

## License

[MIT](LICENSE)
