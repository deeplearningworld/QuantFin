"""
FastAPI entry point.

Data source (set via env var DATA_SOURCE):
  sim     (default)  500 Hz synthetic LOB simulator
  binance            Live Binance BTC-USDT public feed (~10 Hz)

On startup: trains OFI model on synthetic data if weights not found.

WebSocket endpoints:
  /ws/predictions  — InferencePrediction JSON stream (subscribe)
  /ws/telemetry    — LatencyTelemetry JSON stream    (subscribe)
  /ws/lob          — Push external LOB snapshots     (ingest)
"""
import asyncio
import os
import time
from contextlib import asynccontextmanager
from typing import Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from feature_engine import FeatureEngine
from inference import InferenceEngine
from models.ofi_model import WEIGHT_PATH
from schemas import InferencePrediction, LatencyTelemetry, LOBSnapshot

DATA_SOURCE = os.environ.get("DATA_SOURCE", "sim").lower()

# ---------------------------------------------------------------------------
_pred_clients: Set[WebSocket] = set()
_telem_clients: Set[WebSocket] = set()

feature_engine = FeatureEngine()
_inference_engine: InferenceEngine | None = None

_msg_count = 0
_window_start = time.perf_counter()


def get_inference() -> InferenceEngine:
    global _inference_engine
    if _inference_engine is None:
        _inference_engine = InferenceEngine()
    return _inference_engine


# ---------------------------------------------------------------------------
async def _broadcast(clients: Set[WebSocket], payload: str) -> None:
    dead: Set[WebSocket] = set()
    for ws in list(clients):
        try:
            await ws.send_text(payload)
        except Exception:
            dead.add(ws)
    clients -= dead


async def _process_snapshot(snap: LOBSnapshot) -> None:
    global _msg_count, _window_start

    t_ingest = time.perf_counter_ns()
    features, feat_latency_us = feature_engine.extract(snap)
    t_feat = time.perf_counter_ns()

    seq = feature_engine.get_sequence_tensor()
    if seq is None:
        return

    pred = get_inference().predict(seq, features, snap.timestamp, snap.symbol)
    t_inf = time.perf_counter_ns()

    ingest_us = (t_feat - t_ingest) / 1_000.0
    inf_us = (t_inf - t_feat) / 1_000.0
    total_us = (t_inf - t_ingest) / 1_000.0

    _msg_count += 1
    elapsed = time.perf_counter() - _window_start
    throughput = _msg_count / max(elapsed, 0.001)
    if elapsed >= 1.0:
        _msg_count = 0
        _window_start = time.perf_counter()

    telemetry = LatencyTelemetry(
        timestamp=snap.timestamp,
        ingest_latency_us=ingest_us,
        feature_latency_us=feat_latency_us,
        inference_latency_us=inf_us,
        total_latency_us=total_us,
        throughput_msgs_per_sec=throughput,
    )

    await asyncio.gather(
        _broadcast(_pred_clients, pred.model_dump_json()),
        _broadcast(_telem_clients, telemetry.model_dump_json()),
    )


# ---------------------------------------------------------------------------
async def _run_simulator() -> None:
    from simulator import LOBSimulator
    sim = LOBSimulator(hz=200.0)
    print("[source] synthetic simulator @ 200 Hz")
    async for snap in sim.stream():
        await _process_snapshot(snap)


async def _run_binance() -> None:
    from binance_feed import BinanceFeed
    feed = BinanceFeed()
    print("[source] Binance BTC-USDT live feed @ ~10 Hz")
    async for snap in feed.stream():
        await _process_snapshot(snap)


# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.exists(WEIGHT_PATH):
        print("[startup] No weights found — training on synthetic data…")
        from train import generate_synthetic, train_model
        X, y = await asyncio.get_event_loop().run_in_executor(
            None, generate_synthetic, 7000, 15
        )
        await asyncio.get_event_loop().run_in_executor(
            None, train_model, X, y, 35
        )
        get_inference().reload()
        print("[startup] Training complete.")

    runner = _run_binance if DATA_SOURCE == "binance" else _run_simulator
    task = asyncio.create_task(runner())
    yield
    task.cancel()


# ---------------------------------------------------------------------------
app = FastAPI(title="HFT OFI Predictor", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.websocket("/ws/predictions")
async def ws_predictions(ws: WebSocket):
    await ws.accept()
    _pred_clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        _pred_clients.discard(ws)


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket):
    await ws.accept()
    _telem_clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        _telem_clients.discard(ws)


@app.websocket("/ws/lob")
async def ws_lob(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            raw = await ws.receive_text()
            snap = LOBSnapshot.model_validate_json(raw)
            await _process_snapshot(snap)
    except WebSocketDisconnect:
        pass


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_trained": os.path.exists(WEIGHT_PATH),
        "data_source": DATA_SOURCE,
    }


if __name__ == "__main__":
    port = int(os.environ.get("BACKEND_PORT", 8765))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
