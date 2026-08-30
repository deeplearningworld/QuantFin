"""
Binance public WebSocket adapter.

Subscribes to two combined streams:
  btcusdt@depth20@100ms  — top-20 LOB snapshot every 100 ms
  btcusdt@trade          — real-time trade prints

No API key required — both are public endpoints.
Converts Binance messages to our internal LOBSnapshot schema.
"""
import asyncio
import json
import time

import websockets
from websockets.exceptions import ConnectionClosed

from schemas import LOBLevel, LOBSnapshot

BINANCE_WS = "wss://stream.binance.com:9443/stream"
DEPTH_STREAM = "btcusdt@depth20@100ms"
TRADE_STREAM = "btcusdt@trade"
COMBINED_URL = f"{BINANCE_WS}?streams={DEPTH_STREAM}/{TRADE_STREAM}"

SYMBOL = "BTC-USDT"
_RECONNECT_DELAY = 3.0


class BinanceFeed:
    def __init__(self) -> None:
        self._last_trade_price: float = 0.0
        self._last_trade_qty: float = 0.0

    async def stream(self):
        """Yields LOBSnapshot objects from the live Binance feed. Auto-reconnects."""
        while True:
            try:
                async with websockets.connect(
                    COMBINED_URL,
                    ping_interval=20,
                    ping_timeout=10,
                    close_timeout=5,
                ) as ws:
                    print("[binance] connected")
                    async for raw in ws:
                        snap = self._parse(raw)
                        if snap is not None:
                            yield snap
            except ConnectionClosed as e:
                print(f"[binance] connection closed: {e} — reconnecting in {_RECONNECT_DELAY}s")
            except Exception as e:
                print(f"[binance] error: {e} — reconnecting in {_RECONNECT_DELAY}s")
            await asyncio.sleep(_RECONNECT_DELAY)

    # ------------------------------------------------------------------
    def _parse(self, raw: str) -> LOBSnapshot | None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return None

        stream = msg.get("stream", "")
        data = msg.get("data", {})

        if "trade" in stream:
            self._last_trade_price = float(data["p"])
            self._last_trade_qty = float(data["q"])
            return None

        if "depth" in stream:
            raw_bids = data.get("bids", [])
            raw_asks = data.get("asks", [])
            if not raw_bids or not raw_asks:
                return None

            bids = [
                LOBLevel(price=float(p), quantity=float(q))
                for p, q in raw_bids[:10]
                if float(q) > 0
            ]
            asks = [
                LOBLevel(price=float(p), quantity=float(q))
                for p, q in raw_asks[:10]
                if float(q) > 0
            ]
            if len(bids) < 3 or len(asks) < 3:
                return None

            return LOBSnapshot(
                timestamp=time.time_ns() // 1_000,
                symbol=SYMBOL,
                bids=bids,
                asks=asks,
                last_trade_price=self._last_trade_price or float(raw_bids[0][0]),
                last_trade_qty=self._last_trade_qty,
            )

        return None
