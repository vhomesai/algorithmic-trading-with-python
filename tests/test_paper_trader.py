"""Unit tests for stateful forward OKX PaperPortfolio engine."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from pypm import paper_trader


def test_paper_portfolio_persistence_fills_funding_and_idempotency(tmp_path):
    state_dir = str(tmp_path / 'paper')
    t0 = datetime(2027, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    books_t0 = {
        'BTC-USDT': {'mid_price': 50_000.0, 'spread_bps': 0.02, 'top5_depth_usd': 100_000.0},
        'ETH-USDT': {'mid_price': 1_600.0, 'spread_bps': 0.06, 'top5_depth_usd': 40_000.0},
    }

    p1 = paper_trader.PaperPortfolio(state_dir=state_dir, initial_cash=5_000_000.0)
    p1.state['last_updated_utc'] = t0.isoformat()

    radar_t0 = [
        {
            'symbol': 'BTC-USDT',
            'bar_utc': t0.isoformat(),
            'actionable_signal': -1,  # Short BTC
            'meta_prob': 0.62,
            'meta_pass': True,
            'ann_vol': 0.50,
            'reason': 'MACD_1H_CROSSOVER',
        },
        {
            'symbol': 'ETH-USDT',
            'bar_utc': t0.isoformat(),
            'actionable_signal': 1,  # Filtered out by meta_pass=False
            'meta_prob': 0.41,
            'meta_pass': False,
            'ann_vol': 0.60,
            'reason': 'MACD_1H_CROSSOVER',
        },
    ]

    fills_1 = p1.process_signals(radar_t0, books_t0, t0)
    assert len(fills_1) == 1
    assert fills_1[0]['action'] == 'OPEN_SHORT'
    assert fills_1[0]['symbol'] == 'BTC-USDT'
    assert fills_1[0]['cost_usd'] > 0
    snap_1 = p1.finalize_cycle(books_t0, radar_t0, fills_1, {'training_trades': 200}, t0)
    assert snap_1['cycle_number'] == 1
    assert os.path.isfile(os.path.join(state_dir, 'livePaperTelemetry.js'))

    # Reload from disk 8 hours later: BTC drops 5% (short profits!), positive funding settles, reserve accrues
    t1 = t0 + timedelta(hours=8)
    books_t1 = {
        'BTC-USDT': {'mid_price': 47_500.0, 'spread_bps': 0.02, 'top5_depth_usd': 100_000.0},
        'ETH-USDT': {'mid_price': 1_600.0, 'spread_bps': 0.06, 'top5_depth_usd': 40_000.0},
    }
    p2 = paper_trader.PaperPortfolio(state_dir=state_dir)
    yield_8h = p2.accrue_reserve_yield(t1)
    assert yield_8h > 0

    funding_events = {
        'BTC-USDT': [
            {'time_utc': (t0 - timedelta(hours=8)).isoformat(), 'rate': 0.0002},  # Before entry -> ignored
            {'time_utc': t1.isoformat(), 'rate': 0.0001},  # After entry -> short RECEIVES positive funding
        ]
    }
    cf1 = p2.settle_funding(funding_events, books_t1)
    assert cf1 > 0
    # Re-running funding settlement on same timestamp must be idempotent (0.0!)
    cf2 = p2.settle_funding(funding_events, books_t1)
    assert cf2 == 0.0

    # Re-running process_signals on same bar_utc must be idempotent (0 fills)
    dup_fills = p2.process_signals(radar_t0, books_t1, t1)
    assert dup_fills == []

    # Now flip signal to +1 on next bar -> closes short for profit and opens long
    radar_t1 = [
        {
            'symbol': 'BTC-USDT',
            'bar_utc': t1.isoformat(),
            'actionable_signal': 1,
            'meta_prob': 0.58,
            'meta_pass': True,
            'ann_vol': 0.50,
            'reason': 'MACD_1H_CROSSOVER',
        }
    ]
    fills_2 = p2.process_signals(radar_t1, books_t1, t1)
    assert [f['action'] for f in fills_2] == ['CLOSE_SHORT', 'OPEN_LONG']
    assert fills_2[0]['net_pnl_usd'] > 0

    snap_2 = p2.finalize_cycle(books_t1, radar_t1, fills_2, {'training_trades': 205}, t1)
    assert snap_2['cycle_number'] == 2
    assert snap_2['portfolio']['closed_trades'] == 1
    assert snap_2['portfolio']['win_rate'] == 1.0
    assert snap_2['portfolio']['total_equity_usd'] > 5_000_000.0

    # Ledger has 3 fills (OPEN_SHORT, CLOSE_SHORT, OPEN_LONG)
    with open(os.path.join(state_dir, 'trade_ledger.jsonl'), 'r', encoding='utf-8') as f:
        ledger_lines = [json.loads(line) for line in f if line.strip()]
    assert len(ledger_lines) == 3
