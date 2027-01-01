"""Unit tests for OKX US v5 Spot client & $5 Option-B micro-execution engine."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from pypm import okx_live_spot


def _sample_instruments():
    return {
        'BTC-USDC': {
            'inst_id': 'BTC-USDC',
            'base_ccy': 'BTC',
            'quote_ccy': 'USDC',
            'min_sz': Decimal('0.00001'),
            'lot_sz': Decimal('0.00000001'),
            'tick_sz': Decimal('0.1'),
            'state': 'live',
        },
        'ETH-USDC': {
            'inst_id': 'ETH-USDC',
            'base_ccy': 'ETH',
            'quote_ccy': 'USDC',
            'min_sz': Decimal('0.001'),
            'lot_sz': Decimal('0.000001'),
            'tick_sz': Decimal('0.01'),
            'state': 'live',
        },
        'SOL-USDC': {
            'inst_id': 'SOL-USDC',
            'base_ccy': 'SOL',
            'quote_ccy': 'USDC',
            'min_sz': Decimal('0.01'),
            'lot_sz': Decimal('0.00001'),
            'tick_sz': Decimal('0.01'),
            'state': 'live',
        },
        'DOGE-USDC': {
            'inst_id': 'DOGE-USDC',
            'base_ccy': 'DOGE',
            'quote_ccy': 'USDC',
            'min_sz': Decimal('10'),
            'lot_sz': Decimal('0.01'),
            'tick_sz': Decimal('0.00001'),
            'state': 'live',
        },
        'DOGS-USDC': {
            'inst_id': 'DOGS-USDC',
            'base_ccy': 'DOGS',
            'quote_ccy': 'USDC',
            'min_sz': Decimal('1000'),
            'lot_sz': Decimal('1'),
            'tick_sz': Decimal('0.0000001'),
            'state': 'live',
        },
    }


def _sample_books():
    return {
        'BTC-USDC': {'best_bid': 49100.0, 'best_ask': 49110.0, 'mid_price': 49105.0, 'spread_bps': 2.0},
        'ETH-USDC': {'best_bid': 1618.0, 'best_ask': 1619.0, 'mid_price': 1618.5, 'spread_bps': 6.2},
        'SOL-USDC': {'best_bid': 60.70, 'best_ask': 60.75, 'mid_price': 60.725, 'spread_bps': 8.2},
        'DOGE-USDC': {'best_bid': 0.0462, 'best_ask': 0.0464, 'mid_price': 0.0463, 'spread_bps': 43.2},
        'DOGS-USDC': {'best_bid': 0.0000222, 'best_ask': 0.0000223, 'mid_price': 0.00002225, 'spread_bps': 44.9},
    }


def test_quantize_down_and_hmac_signature():
    # Always rounds DOWN to exact lotSz multiple without scientific notation
    q = okx_live_spot.quantize_down(0.000019999, '0.00000001')
    assert q == Decimal('0.00001999')
    assert okx_live_spot.format_decimal(q) == '0.00001999'

    client = okx_live_spot.OKXUSSpotClient(
        api_key='k', api_secret='test-secret', passphrase='p'
    )
    ts = '2027-01-01T15:12:00.123Z'
    sig = client._sign(ts, 'POST', '/api/v5/trade/order', '{"instId":"ETH-USDC"}')
    expected = base64.b64encode(
        hmac.new(
            b'test-secret',
            f'{ts}POST/api/v5/trade/order{{"instId":"ETH-USDC"}}'.encode('utf-8'),
            hashlib.sha256,
        ).digest()
    ).decode('utf-8')
    assert sig == expected


def test_live_kill_switch_blocks_without_env_var(tmp_path, monkeypatch):
    monkeypatch.delenv('OKX_LIVE_TRADING', raising=False)
    client = okx_live_spot.OKXUSSpotClient()
    with pytest.raises(RuntimeError, match='kill-switch'):
        okx_live_spot.MicroSpotPortfolio(state_dir=str(tmp_path), client=client, live=True)


def test_option_b_dry_run_inverse_vol_split_exit_and_idempotency(tmp_path):
    state_dir = str(tmp_path / 'spot_5usd')
    client = okx_live_spot.OKXUSSpotClient()
    insts = _sample_instruments()
    books = _sample_books()
    t0 = datetime(2027, 1, 1, 15, 0, 0, tzinfo=timezone.utc)

    bot = okx_live_spot.MicroSpotPortfolio(
        state_dir=state_dir,
        client=client,
        budget_usd=5.0,
        quote_ccy='USDC',
        max_active_positions=2,
        live=False,
    )

    # Mirror Cycle #16: ETH & SOL active LONGs, BTC & DOGE SHORTs (must be ignored on spot!)
    radar_t0 = [
        {
            'symbol': 'BTC-USDT',
            'bar_utc': t0.isoformat(),
            'actionable_signal': -1,
            'meta_prob': 0.75,
            'meta_pass': True,
            'ann_vol': 0.55,
            'reason': 'BOOTSTRAP_ACTIVE_TREND',
        },
        {
            'symbol': 'ETH-USDT',
            'bar_utc': t0.isoformat(),
            'actionable_signal': 1,
            'meta_prob': 0.6231,
            'meta_pass': True,
            'ann_vol': 0.5641,
            'reason': 'BOOTSTRAP_5M_OPEN_LONG',
        },
        {
            'symbol': 'SOL-USDT',
            'bar_utc': t0.isoformat(),
            'actionable_signal': 1,
            'meta_prob': 0.6044,
            'meta_pass': True,
            'ann_vol': 0.6911,
            'reason': 'BOOTSTRAP_5M_OPEN_LONG',
        },
        {
            'symbol': 'DOGE-USDT',
            'bar_utc': t0.isoformat(),
            'actionable_signal': 1,
            'meta_prob': 0.4685,
            'meta_pass': False,
            'ann_vol': 0.5611,
            'reason': 'MACD_1H_CROSSOVER',
        },
    ]

    fills = bot.process_signals(radar_t0, insts, books, t0)
    assert [f['inst_id'] for f in fills] == ['ETH-USDC', 'SOL-USDC']
    assert all(f['action'] == 'BUY_SPOT' for f in fills)
    # Inverse-vol split on $5.00: ETH ~$2.75 (55%), SOL ~$2.25 (45%)
    assert fills[0]['notional_usd'] == pytest.approx(2.75, abs=0.05)
    assert fills[1]['notional_usd'] == pytest.approx(2.25, abs=0.05)
    assert sum(f['notional_usd'] for f in fills) <= 5.00

    snap_1 = bot.finalize_cycle(books, radar_t0, fills, t0)
    assert snap_1['mode'] == 'DRY_RUN'
    assert snap_1['portfolio']['open_positions_count'] == 2

    # Idempotency check: re-running same bar produces 0 fills
    bot_reload = okx_live_spot.MicroSpotPortfolio(state_dir=state_dir, client=client, live=False)
    assert bot_reload.process_signals(radar_t0, insts, books, t0 + timedelta(minutes=5)) == []

    # Bearish crossover on ETH next hour -> sells ETH cleanly and profits when price rose 5%
    t1 = t0 + timedelta(hours=1)
    books_t1 = dict(books)
    books_t1['ETH-USDC'] = {'best_bid': 1700.0, 'best_ask': 1701.0, 'mid_price': 1700.5, 'spread_bps': 5.8}
    radar_t1 = [
        {
            'symbol': 'ETH-USDT',
            'bar_utc': t1.isoformat(),
            'actionable_signal': -1,
            'meta_prob': 0.61,
            'meta_pass': True,
            'ann_vol': 0.56,
            'reason': 'MACD_1H_CROSSOVER',
        }
    ]
    fills_2 = bot_reload.process_signals(radar_t1, insts, books_t1, t1)
    assert len(fills_2) == 1
    assert fills_2[0]['action'] == 'SELL_SPOT'
    assert fills_2[0]['inst_id'] == 'ETH-USDC'
    assert fills_2[0]['net_pnl_usd'] > 0
    snap_2 = bot_reload.finalize_cycle(books_t1, radar_t1, fills_2, t1)
    assert snap_2['portfolio']['closed_trades'] == 1
    assert snap_2['portfolio']['open_positions_count'] == 1


class _FakeLiveOKXClient(okx_live_spot.OKXUSSpotClient):
    """Mocked OKX US client to verify exact LIVE API payloads, fee subtraction, and safety caps."""

    def __init__(self, balances):
        super().__init__(api_key='k', api_secret='s', passphrase='p')
        self.balances = balances
        self.orders_sent = []

    def get_trading_balances(self, currencies=None):
        return self.balances

    def place_spot_order(self, inst_id, side, sz, ord_type='market', px=None, tgt_ccy=None, cl_ord_id=None):
        self.orders_sent.append(
            {
                'inst_id': inst_id,
                'side': side,
                'sz': sz,
                'ord_type': ord_type,
                'px': px,
                'tgt_ccy': tgt_ccy,
            }
        )
        return {'ordId': f'ord-{len(self.orders_sent)}', 'sCode': '0', 'sMsg': ''}

    def wait_for_fill(self, inst_id, ord_id, max_attempts=6, sleep_sec=0.0):
        last = self.orders_sent[-1]
        if last['side'] == 'buy' and inst_id == 'ETH-USDC':
            # Bought $3.00 USDC at $1619 -> 0.001853 ETH, fee 0.000002 ETH in base currency
            return {
                'state': 'filled',
                'accFillSz': '0.001853',
                'avgPx': '1619.0',
                'fee': '-0.000002',
                'feeCcy': 'ETH',
            }
        if last['side'] == 'sell' and inst_id == 'ETH-USDC':
            return {
                'state': 'filled',
                'accFillSz': last['sz'],
                'avgPx': '1650.0',
                'fee': '-0.003',
                'feeCcy': 'USDC',
            }
        return {'state': 'filled', 'accFillSz': last['sz'], 'avgPx': '60.75', 'fee': '0', 'feeCcy': 'USDC'}


def test_live_mode_respects_budget_cap_base_fee_and_never_touches_untracked_coins(tmp_path, monkeypatch):
    monkeypatch.setenv('OKX_LIVE_TRADING', 'true')
    # User has $500 USDC + untracked DOGS/DOGE, yet budget_usd=5.0 must strictly cap spending!
    fake_client = _FakeLiveOKXClient(
        balances={
            'USDC': {'avail_bal': 500.0},
            'DOGS': {'avail_bal': 178455.0},
            'DOGE': {'avail_bal': 70.05},
            'ETH': {'avail_bal': 0.001851},
        }
    )
    insts = _sample_instruments()
    books = _sample_books()
    t0 = datetime(2027, 1, 1, 16, 0, 0, tzinfo=timezone.utc)

    bot = okx_live_spot.MicroSpotPortfolio(
        state_dir=str(tmp_path / 'live'),
        client=fake_client,
        budget_usd=5.0,
        quote_ccy='USDC',
        max_active_positions=2,
        live=True,
    )

    # Single candidate with 2 free slots -> caps at 60% of $5 budget ($3.00), NOT $500!
    radar_buy = [
        {
            'symbol': 'ETH-USDT',
            'bar_utc': t0.isoformat(),
            'actionable_signal': 1,
            'meta_prob': 0.65,
            'meta_pass': True,
            'ann_vol': 0.56,
            'reason': 'MACD_1H_CROSSOVER',
        }
    ]
    fills = bot.process_signals(radar_buy, insts, books, t0, live_balances=fake_client.balances)
    assert len(fills) == 1
    assert fake_client.orders_sent[0]['inst_id'] == 'ETH-USDC'
    assert fake_client.orders_sent[0]['side'] == 'buy'
    assert fake_client.orders_sent[0]['tgt_ccy'] == 'quote_ccy'
    assert float(fake_client.orders_sent[0]['sz']) == pytest.approx(3.00, abs=0.01)
    # Net qty must subtract the 0.000002 ETH base-currency buy fee -> 0.001851 ETH
    assert bot.state['positions']['ETH-USDT']['qty'] == pytest.approx(0.001851, abs=1e-9)

    # Sync-with-5m closes ETH when 5M sim no longer holds ETH LONG; leaves DOGS/DOGE untouched!
    t1 = t0 + timedelta(hours=1)
    fills_exit = bot.process_signals(
        [{'symbol': 'ETH-USDT', 'bar_utc': t1.isoformat(), 'actionable_signal': 0, 'meta_prob': 0.4, 'meta_pass': False, 'ann_vol': 0.56, 'reason': 'HOLD'}],
        insts,
        books,
        t1,
        live_balances=fake_client.balances,
        mirror_5m_open_longs=[],
    )
    assert len(fills_exit) == 1
    assert fills_exit[0]['action'] == 'SELL_SPOT'
    assert fake_client.orders_sent[1]['inst_id'] == 'ETH-USDC'
    assert fake_client.orders_sent[1]['side'] == 'sell'
    assert fake_client.orders_sent[1]['sz'] == '0.001851'
    # Verify NO orders were ever placed for DOGS or DOGE
    assert all(o['inst_id'] == 'ETH-USDC' for o in fake_client.orders_sent)


def test_plan_holdings_conversion_from_dogs_and_doge():
    insts = _sample_instruments()
    books = _sample_books()
    # Mirrors user's screenshot: ~$3.96 DOGS + ~$3.24 DOGE, $0.00 USDC
    balances = {
        'USDC': {'avail_bal': 0.0},
        'DOGS': {'avail_bal': 178455.16},
        'DOGE': {'avail_bal': 70.053},
    }
    plan = okx_live_spot.plan_holdings_conversion_to_quote(
        balances=balances,
        instruments=insts,
        spot_books=books,
        target_quote_usd=5.0,
        quote_ccy='USDC',
        source_assets=['DOGS', 'DOGE'],
    )
    assert len(plan) == 2
    assert plan[0]['inst_id'] == 'DOGS-USDC'
    assert plan[0]['sell_qty'] == '178455'
    assert plan[1]['inst_id'] == 'DOGE-USDC'
    total_est = sum(step['est_proceeds_usd'] for step in plan)
    assert total_est == pytest.approx(5.05, abs=0.10)
