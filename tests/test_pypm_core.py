"""Unit and regression tests for modernized `pypm` and `L2CapacitySimulator`."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from pypm import (
    capacity_sim,
    data_io,
    filters,
    indicators,
    labels,
    metrics,
    okx_data,
    signals,
    simulation,
    weights,
)


def _make_synthetic_prices(n_days: int = 120) -> pd.DataFrame:
    dates = pd.date_range('2025-01-01', periods=n_days, freq='D')
    t = np.arange(n_days, dtype=float)
    a = 100.0 * np.exp(0.002 * t + 0.08 * np.sin(t / 7.0))
    b = 50.0 * np.exp(0.001 * t + 0.10 * np.cos(t / 9.0))
    return pd.DataFrame({'AAA': a, 'BBB': b}, index=dates)


def test_metrics_and_drawdown_metadata():
    prices = _make_synthetic_prices(100)['AAA']
    ret = metrics.calculate_return_series(prices)
    assert math.isnan(ret.iloc[0])
    assert metrics.calculate_cagr(prices) > 0
    assert metrics.calculate_sharpe_ratio(prices) != 0

    mdd = metrics.calculate_max_drawdown_with_metadata(prices, method='percent')
    assert mdd['max_drawdown'] >= 0
    assert mdd['peak_date'] <= mdd['trough_date']

    # Zero-volatility series should return 0.0 safely without NaN/ZeroDivisionError
    flat = pd.Series(100.0, index=prices.index)
    assert metrics.calculate_sharpe_ratio(flat) == 0.0
    assert metrics.calculate_sortino_ratio(flat) == 0.0


def test_indicators_and_signals():
    prices = _make_synthetic_prices(120)['AAA']
    bands = indicators.calculate_bollinger_bands(prices, n=20)
    assert list(bands.columns) == ['middle', 'upper', 'lower']
    valid = bands.dropna()
    assert (valid['upper'] >= valid['middle']).all()
    assert (valid['middle'] >= valid['lower']).all()

    macd_sig = signals.create_macd_signal(prices, n1=5, n2=20).dropna()
    assert set(macd_sig.unique()).issubset({-1.0, 0.0, 1.0})


def test_cusum_triple_barrier_and_uniqueness_weights():
    prices = _make_synthetic_prices(150)['AAA']
    log_ret = metrics.calculate_log_return_series(prices).dropna()
    ev_idx = filters.calculate_cusum_events(log_ret, filter_threshold=0.03)
    assert len(ev_idx) > 0

    cutoff = prices.index.max() - pd.Timedelta(days=15)
    ev_idx = ev_idx[ev_idx <= cutoff]
    ev_labels, ev_spans = labels.compute_triple_barrier_labels(
        prices, ev_idx, time_delta_days=14, upper_z=1.2, lower_z=-1.2
    )
    assert ev_labels.dtype == np.int64
    assert len(ev_labels) == len(ev_idx)

    # Verifies Pandas 3 Copy-on-Write fix in weights.calculate_uniqueness
    w = weights.calculate_uniqueness(ev_spans, prices.index)
    assert w.dtype == float
    assert (w > 0).all() and (w <= 1.0 + 1e-9).all()

    # Empty event_index should keep explicit int64 / datetime64 dtypes (no object coercion)
    empty_idx = pd.DatetimeIndex([])
    empty_y, empty_spans = labels.compute_triple_barrier_labels(prices, empty_idx, time_delta_days=14)
    assert empty_y.dtype == np.int64
    assert empty_spans.dtype == 'datetime64[ns]'


def test_simple_simulator_final_bar_churn_guard_and_custom_benchmark():
    prices = _make_synthetic_prices(60)
    sig = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    # Trigger a buy signal on the very last bar (previously raised same-day churn AssertionError)
    sig.iloc[5, 0] = 1.0
    sig.iloc[20, 0] = -1.0
    sig.iloc[-1, 1] = 1.0
    pref = pd.DataFrame(1.0, index=prices.index, columns=prices.columns)

    bench = prices.mean(axis=1)
    sim = simulation.SimpleSimulator(
        initial_cash=100_000.0,
        max_active_positions=2,
        benchmark=bench,
        benchmark_name='Synthetic Index',
    )
    sim.simulate(prices, sig, pref)
    hist = sim.portfolio_history
    assert hist.number_of_trades == 1
    assert hist.final_equity > 0
    assert hist.spy_percent_return == pytest.approx(bench.iloc[-1] / bench.iloc[0] - 1.0, rel=1e-6)


def test_l2_capacity_simulator_impact_twap_and_reserve_yield():
    # Verify exact fourthStateSim.js square-root impact scaling with TWAP slicing
    imp_single = capacity_sim.compute_sqrt_impact_bps(
        order_notional_usd=1_250_000.0, top5_depth_usd=100_000.0, twap_slices=1
    )
    imp_twap10 = capacity_sim.compute_sqrt_impact_bps(
        order_notional_usd=1_250_000.0, top5_depth_usd=100_000.0, twap_slices=10
    )
    assert imp_single == pytest.approx(imp_twap10 * math.sqrt(10.0), rel=1e-6)

    prices = _make_synthetic_prices(100)
    sig = prices.apply(signals.create_macd_signal, args=(5, 20), axis=0)
    pref = prices.apply(metrics.calculate_rolling_sharpe_ratio, args=(20,), axis=0)
    bench = prices.mean(axis=1)

    sim_single = capacity_sim.L2CapacitySimulator(
        initial_cash=5_000_000.0,
        max_active_positions=2,
        active_allocation_pct=50.0,
        reserve_yield_apy=4.25,
        round_trip_fee_bps=2.5,
        spread_bps_by_symbol={'AAA': 0.02, 'BBB': 0.06},
        top5_depth_by_symbol={'AAA': 100_000.0, 'BBB': 30_000.0},
        twap_slices=1,
        benchmark=bench,
        benchmark_name='Synthetic',
    )
    sim_single.simulate(prices, sig, pref)

    sim_twap = capacity_sim.L2CapacitySimulator(
        initial_cash=5_000_000.0,
        max_active_positions=2,
        active_allocation_pct=50.0,
        reserve_yield_apy=4.25,
        round_trip_fee_bps=2.5,
        spread_bps_by_symbol={'AAA': 0.02, 'BBB': 0.06},
        top5_depth_by_symbol={'AAA': 100_000.0, 'BBB': 30_000.0},
        twap_slices=10,
        benchmark=bench,
        benchmark_name='Synthetic',
    )
    sim_twap.simulate(prices, sig, pref)

    s_single = sim_single.get_execution_summary()
    s_twap = sim_twap.get_execution_summary()
    assert s_single['legs'] > 0
    assert s_twap['avg_impact_bps'] < s_single['avg_impact_bps']
    assert s_twap['total_execution_cost_usd'] < s_single['total_execution_cost_usd']
    assert s_twap['total_reserve_yield_usd'] > 0


def test_bundled_eod_and_okx_datasets_load():
    symbols = data_io.get_all_symbols()
    assert len(symbols) == 100
    assert all(not s.endswith('.csv') for s in symbols)

    okx_prices = okx_data.load_okx_matrix(okx_data.OKX_DEFAULT_PAIRS, attr='close')
    assert list(okx_prices.columns) == ['BTC-USDT', 'ETH-USDT']
    assert len(okx_prices) >= 1000
