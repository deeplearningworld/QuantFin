import pytest
from simulator import LOBSimulator


@pytest.fixture
def sim():
    return LOBSimulator(hz=1000.0)


def test_generate_returns_valid_snapshot(sim):
    snap = sim._generate()
    assert snap.symbol == "BTC-USDT"
    assert len(snap.bids) == 10
    assert len(snap.asks) == 10
    assert snap.timestamp > 0


def test_bids_descending_price(sim):
    snap = sim._generate()
    prices = [lvl.price for lvl in snap.bids]
    assert prices == sorted(prices, reverse=True), "Bids must be descending"


def test_asks_ascending_price(sim):
    snap = sim._generate()
    prices = [lvl.price for lvl in snap.asks]
    assert prices == sorted(prices), "Asks must be ascending"


def test_best_bid_below_best_ask(sim):
    for _ in range(20):
        snap = sim._generate()
        assert snap.bids[0].price < snap.asks[0].price, "Best bid must be below best ask"


def test_quantities_positive(sim):
    snap = sim._generate()
    assert all(lvl.quantity > 0 for lvl in snap.bids)
    assert all(lvl.quantity > 0 for lvl in snap.asks)


def test_mid_price_evolves(sim):
    prices = [sim._generate().bids[0].price for _ in range(50)]
    # Mid price should not be constant across 50 ticks
    assert len(set(prices)) > 5


def test_signal_bounded(sim):
    for _ in range(100):
        sim._step()
    # AR(1) signal should remain in a reasonable range
    assert -10.0 < sim._signal < 10.0


def test_queue_sizes_bounded(sim):
    for _ in range(200):
        sim._step()
    import numpy as np
    assert np.all(sim._bid_base > 0)
    assert np.all(sim._ask_base > 0)
    assert np.all(sim._bid_base < 10.0)
    assert np.all(sim._ask_base < 10.0)
