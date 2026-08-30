import time
import pytest
from schemas import LOBLevel, LOBSnapshot


def make_snapshot(
    mid: float = 50_000.0,
    spread: float = 1.0,
    levels: int = 10,
    trade_price: float | None = None,
) -> LOBSnapshot:
    half = spread / 2
    bids = [LOBLevel(price=round(mid - half - i, 1), quantity=round(0.5 - i * 0.03, 4)) for i in range(levels)]
    asks = [LOBLevel(price=round(mid + half + i, 1), quantity=round(0.5 - i * 0.03, 4)) for i in range(levels)]
    return LOBSnapshot(
        timestamp=time.time_ns() // 1_000,
        symbol="BTC-USDT",
        bids=bids,
        asks=asks,
        last_trade_price=trade_price or mid,
        last_trade_qty=0.1,
    )
