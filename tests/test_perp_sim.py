"""Unit tests for PerpPortfolioSimulator (long/short, funding rates, ATR stops, vol targeting)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pypm import perp_sim


def _make_trend_ohlc(direction: float = -1.0, n: int = 80):
    dates = pd.date_range('2026-01-01', periods=n, freq='D')
    t = np.arange(n, dtype=float)
    close_a = 100.0 * np.exp(direction * 0.008 * t)
    close_b = 50.0 * np.exp(direction * 0.006 * t)
    close = pd.DataFrame({'A': close_a, 'B': close_b}, index=dates)
    high = close * 1.01
    low = close * 0.99
    return close, high, low


def test_short_profits_in_downtrend_and_receives_positive_funding():
    close, high, low = _make_trend_ohlc(direction=-1.0, n=60)
    sig = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    sig.iloc[5, 0] = -1.0  # Open short A on day 5
    pref = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    # Positive daily funding rate (0.0003/day => longs pay, shorts RECEIVE)
    funding = pd.DataFrame(0.0003, index=close.index, columns=close.columns)

    sim = perp_sim.PerpPortfolioSimulator(
        initial_cash=1_000_000.0,
        max_active_positions=2,
        active_allocation_pct=100.0,
        reserve_yield_apy=0.0,
        allow_shorts=True,
        use_vol_targeting=False,
        atr_stop_mult=None,
        round_trip_fee_bps=2.5,
        twap_slices=10,
    )
    sim.simulate(close, sig, pref, funding_rates=funding, high=high, low=low)
    s = sim.summary('Short Downtrend Test')
    assert s['short_trades'] == 1
    assert s['long_trades'] == 0
    assert s['short_net_pnl_usd'] > 0
    assert s['net_funding_pnl_usd'] > 0  # Short collected positive funding!
    assert s['final_equity'] > 1_000_000.0


def test_atr_trailing_stop_cuts_reversal():
    dates = pd.date_range('2026-01-01', periods=50, freq='D')
    # Rally from 100 -> 140 then crash to 80
    px = np.concatenate([np.linspace(100.0, 140.0, 25), np.linspace(138.0, 80.0, 25)])
    close = pd.DataFrame({'A': px}, index=dates)
    high = close * 1.01
    low = close * 0.99
    atr = pd.DataFrame({'A': perp_sim.calculate_atr(high['A'], low['A'], close['A'], n=5)}, index=dates)

    sig = pd.DataFrame(0.0, index=dates, columns=['A'])
    sig.iloc[6, 0] = 1.0  # Enter long; no exit signal ever fires
    pref = pd.DataFrame(1.0, index=dates, columns=['A'])

    sim_stop = perp_sim.PerpPortfolioSimulator(
        initial_cash=1_000_000.0,
        max_active_positions=1,
        active_allocation_pct=100.0,
        reserve_yield_apy=0.0,
        allow_shorts=False,
        use_vol_targeting=False,
        atr_stop_mult=2.0,
    )
    sim_stop.simulate(close, sig, pref, atr=atr, high=high, low=low)
    s_stop = sim_stop.summary('With ATR Stop')

    sim_nostop = perp_sim.PerpPortfolioSimulator(
        initial_cash=1_000_000.0,
        max_active_positions=1,
        active_allocation_pct=100.0,
        reserve_yield_apy=0.0,
        allow_shorts=False,
        use_vol_targeting=False,
        atr_stop_mult=None,
    )
    sim_nostop.simulate(close, sig, pref, atr=atr, high=high, low=low)
    s_nostop = sim_nostop.summary('No Stop')

    assert s_stop['atr_stops_hit'] == 1
    assert s_stop['final_equity'] > s_nostop['final_equity']


def test_inverse_vol_sizing_allocates_less_to_higher_vol_asset():
    sim = perp_sim.PerpPortfolioSimulator(
        initial_cash=1_000_000.0,
        max_active_positions=4,
        active_allocation_pct=100.0,
        use_vol_targeting=True,
        target_annual_vol=0.20,
        max_gross_leverage=1.0,
        max_single_weight=0.40,
    )
    low_vol_size = sim._size_notional(active_equity=1_000_000.0, gross_used=0.0, asset_vol=0.40)
    high_vol_size = sim._size_notional(active_equity=1_000_000.0, gross_used=0.0, asset_vol=1.00)
    assert low_vol_size > high_vol_size
    assert high_vol_size == pytest.approx(100_000.0, rel=1e-6)
