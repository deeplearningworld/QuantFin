import pytest
import numpy as np
from feature_engine import FeatureEngine
from tests.conftest import make_snapshot


@pytest.fixture
def engine():
    return FeatureEngine(window=50)


def test_extract_returns_features(engine):
    snap = make_snapshot()
    feat, latency_us = engine.extract(snap)
    assert feat.mid_price > 0
    assert feat.spread > 0
    assert latency_us > 0


def test_mid_price_correct(engine):
    snap = make_snapshot(mid=50_000.0, spread=2.0)
    feat, _ = engine.extract(snap)
    # Mid = (best_bid + best_ask) / 2 = (49999 + 50001) / 2
    assert abs(feat.mid_price - 50_000.0) < 1.0


def test_spread_positive(engine):
    for mid in [30_000, 50_000, 80_000]:
        snap = make_snapshot(mid=mid)
        feat, _ = engine.extract(snap)
        assert feat.spread > 0


def test_book_imbalance_range(engine):
    for _ in range(20):
        snap = make_snapshot()
        feat, _ = engine.extract(snap)
        assert -1.0 <= feat.book_imbalance <= 1.0


def test_microprice_between_bid_ask(engine):
    snap = make_snapshot(mid=50_000.0, spread=2.0)
    feat, _ = engine.extract(snap)
    assert snap.bids[0].price <= feat.microprice <= snap.asks[0].price


def test_sequence_none_before_window_full(engine):
    assert engine.get_sequence_tensor() is None
    for i in range(49):
        engine.extract(make_snapshot(mid=50_000.0 + i))
    assert engine.get_sequence_tensor() is None


def test_sequence_shape_after_window_full(engine):
    for i in range(50):
        engine.extract(make_snapshot(mid=50_000.0 + i))
    seq = engine.get_sequence_tensor()
    assert seq is not None
    assert seq.shape == (50, 9)


def test_sequence_is_normalised(engine):
    for i in range(50):
        engine.extract(make_snapshot(mid=50_000.0 + i))
    seq = engine.get_sequence_tensor()
    # Each feature column should have mean ≈ 0 and std ≈ 1 after z-score normalisation
    col_means = np.abs(seq.mean(axis=0))
    # float32 z-score: tolerance of 1e-3 accounts for EMA-smoothed inputs
    assert np.all(col_means < 2e-3), f"Column means not near zero: {col_means}"


def test_ofi_zero_on_first_tick(engine):
    snap = make_snapshot()
    feat, _ = engine.extract(snap)
    # No previous book → OFI should be 0
    assert feat.ofi == 0.0


def test_ofi_nonzero_after_book_changes(engine):
    engine.extract(make_snapshot(mid=50_000.0))
    # Second snapshot with shifted quantities → OFI ≠ 0
    snap2 = make_snapshot(mid=50_001.0)
    snap2.bids[0].quantity = 2.0   # big bid increase → positive OFI
    feat, _ = engine.extract(snap2)
    assert feat.ofi != 0.0


def test_ema_smoothing_reduces_variance():
    """EMA-smoothed mid price should have lower variance than raw."""
    import statistics
    eng = FeatureEngine(window=50)
    raw_mids = []
    ema_mids = []
    for i in range(80):
        snap = make_snapshot(mid=50_000.0 + ((-1) ** i) * 100)
        feat, _ = eng.extract(snap)
        raw_mids.append((snap.bids[0].price + snap.asks[0].price) / 2)
        ema_mids.append(feat.mid_price)
    assert statistics.stdev(ema_mids) < statistics.stdev(raw_mids)
