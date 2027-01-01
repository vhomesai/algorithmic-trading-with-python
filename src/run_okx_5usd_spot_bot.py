"""
OKX US $5 Option-B Live Spot Trading Bot CLI.

Mirrors the $5,000,000 6-pair 1H MACD 12/26 + Purged RandomForest Meta-Labeling algorithm
for a real $5.00 OKX US Spot account (`https://us.okx.com`, `tdMode="cash"`, long-only,
100% active Option B sleeve across up to 2 inverse-volatility-weighted positions).

Safety defaults:
  - Runs in DRY-RUN mode by default (zero orders sent, no API keys required).
  - Live execution requires BOTH `--live` AND environment variable `OKX_LIVE_TRADING=true`,
    plus `OKX_API_KEY`, `OKX_API_SECRET`, and `OKX_API_PASSPHRASE` (Trade-only key, no withdraw).

Examples:
    # 1) Zero-key dry-run synced with latest $5M snapshot (bootstraps active ETH & SOL longs)
    PYTHONPATH=src python src/run_okx_5usd_spot_bot.py --from-snapshot --bootstrap-trend

    # 2) Preview converting existing DOGS/DOGE into $5.00 USDC (requires read/trade API key)
    PYTHONPATH=src python src/run_okx_5usd_spot_bot.py --plan-conversion --convert-sources DOGS,DOGE

    # 3) Execute live $5 Option-B spot cycle on OKX US
    OKX_LIVE_TRADING=true PYTHONPATH=src python src/run_okx_5usd_spot_bot.py --live --from-snapshot --bootstrap-trend
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from pypm import okx_live_spot
from run_okx_paper_monitor import (
    STATE_DIR as PAPER_5M_STATE_DIR,
    evaluate_live_radar,
    fetch_live_market_state,
    fit_purged_live_meta_model,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_STATE_DIR = os.path.join(REPO_ROOT, 'outputs', 'okx_5usd_spot')
DEFAULT_5M_SNAPSHOT = os.path.join(PAPER_5M_STATE_DIR, 'latest_snapshot.json')


def load_signals_from_5m_snapshot(
    snapshot_path: str,
    bootstrap_trend: bool = False,
    prob_threshold: float = 0.50,
) -> Tuple[List[Dict], List[str], Dict]:
    """
    Load the 6-pair signal radar and currently open LONG symbols from the $5M snapshot.
    When `bootstrap_trend=True`, promotes currently active BULL positions in the $5M sim
    (or active BULL trends passing `prob_threshold`) into actionable LONG entries.
    """
    with open(snapshot_path, 'r', encoding='utf-8') as f:
        snap = json.load(f)

    open_longs = [
        p['symbol']
        for p in (snap.get('open_positions') or [])
        if str(p.get('side', '')).upper() == 'LONG'
    ]
    open_long_probs = {
        p['symbol']: float(p.get('meta_prob') or 0.55)
        for p in (snap.get('open_positions') or [])
        if str(p.get('side', '')).upper() == 'LONG'
    }

    radar: List[Dict] = []
    for raw in snap.get('signal_radar') or []:
        item = dict(raw)
        if bootstrap_trend and int(item.get('actionable_signal', 0)) == 0:
            if item['symbol'] in open_longs:
                item['actionable_signal'] = 1
                item['meta_prob'] = max(float(item.get('meta_prob', 0.0)), open_long_probs[item['symbol']])
                item['meta_pass'] = item['meta_prob'] >= prob_threshold
                item['reason'] = 'BOOTSTRAP_5M_OPEN_LONG'
            elif item.get('trend_regime') == 'BULL' and float(item.get('meta_prob', 0.0)) >= prob_threshold:
                item['actionable_signal'] = 1
                item['meta_pass'] = True
                item['reason'] = 'BOOTSTRAP_ACTIVE_TREND'
        radar.append(item)

    meta = {
        'signal_source': '5M_SNAPSHOT',
        'snapshot_cycle': snap.get('cycle_number'),
        'snapshot_timestamp_utc': snap.get('timestamp_utc'),
        'open_5m_longs': open_longs,
    }
    return radar, open_longs, meta


def compute_fresh_live_signals(
    bootstrap_trend: bool = False,
    prob_threshold: float = 0.50,
) -> Tuple[List[Dict], None, Dict]:
    """Compute fresh 1H MACD 12/26 + purged RF meta-labeling radar directly from live OKX feeds."""
    live_books, candles_by_sym, funding_series_by_sym, _funding_events = fetch_live_market_state()
    clf, feature_cols, feats_by_sym, model_info = fit_purged_live_meta_model(
        candles_by_sym, funding_series_by_sym
    )
    radar = evaluate_live_radar(
        candles_by_sym=candles_by_sym,
        feats_by_sym=feats_by_sym,
        live_books=live_books,
        clf=clf,
        feature_cols=feature_cols,
        prob_threshold=prob_threshold,
        bootstrap_trend=bootstrap_trend,
    )
    meta = {'signal_source': 'FRESH_1H_LIVE', 'model_diagnostics': model_info}
    return radar, None, meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run one OKX US $5 Option-B Long-Only Spot trading cycle (dry-run by default).'
    )
    parser.add_argument('--state-dir', type=str, default=DEFAULT_STATE_DIR, help='Persistent state directory.')
    parser.add_argument('--budget-usd', type=float, default=5.0, help='Hard USD/USDC budget cap (default: 5.0).')
    parser.add_argument('--quote-ccy', type=str, default='USDC', help='OKX US spot quote currency (default: USDC).')
    parser.add_argument(
        '--max-positions',
        type=int,
        default=2,
        help='Max concurrent active LONG positions for Option B (default: 2 so every leg clears minSz).',
    )
    parser.add_argument(
        '--order-type',
        type=str,
        default='market',
        choices=['market', 'limit', 'ioc'],
        help='OKX spot order type (default: market).',
    )
    parser.add_argument('--prob-threshold', type=float, default=0.50, help='Meta-labeling P(win) gate.')
    parser.add_argument(
        '--from-snapshot',
        action='store_true',
        help='Read 1H radar from outputs/okx_paper/latest_snapshot.json instead of recomputing 900 bars.',
    )
    parser.add_argument('--snapshot-path', type=str, default=DEFAULT_5M_SNAPSHOT, help='Path to $5M snapshot JSON.')
    parser.add_argument(
        '--bootstrap-trend',
        action='store_true',
        help='If no managed spot positions are open yet, immediately enter active LONGs passing meta gate.',
    )
    parser.add_argument(
        '--sync-with-5m',
        action='store_true',
        help='When using --from-snapshot, also sell any managed LONG that the $5M sim has closed.',
    )
    parser.add_argument(
        '--live',
        action='store_true',
        help='Enable live OKX US order execution (also requires OKX_LIVE_TRADING=true in environment).',
    )
    parser.add_argument(
        '--plan-conversion',
        action='store_true',
        help='Inspect live balances and print exact DOGS/DOGE -> USDC sells needed to reach --budget-usd.',
    )
    parser.add_argument(
        '--execute-conversion',
        action='store_true',
        help='Execute the planned DOGS/DOGE -> USDC market sells (requires --live and OKX_LIVE_TRADING=true).',
    )
    parser.add_argument(
        '--convert-sources',
        type=str,
        default='DOGS,DOGE',
        help='Comma-separated coin tickers eligible for funding conversion (default: DOGS,DOGE).',
    )
    args = parser.parse_args()

    now_utc = datetime.now(timezone.utc)
    client = okx_live_spot.OKXUSSpotClient()
    quote = args.quote_ccy.upper()

    # Optional pre-funding conversion helper (DOGS/DOGE -> USDC)
    if args.plan_conversion or args.execute_conversion:
        sources = [s.strip().upper() for s in args.convert_sources.split(',') if s.strip()]
        if not client.has_credentials:
            raise RuntimeError(
                '--plan-conversion requires OKX_API_KEY, OKX_API_SECRET, and OKX_API_PASSPHRASE to read balances.'
            )
        balances = client.get_trading_balances()
        conv_insts = client.get_spot_instruments(quote_ccy=quote, bases=sources)
        conv_books = {inst_id: client.get_spot_order_book(inst_id, sz=5) for inst_id in conv_insts}
        plan = okx_live_spot.plan_holdings_conversion_to_quote(
            balances=balances,
            instruments=conv_insts,
            spot_books=conv_books,
            target_quote_usd=args.budget_usd,
            quote_ccy=quote,
            source_assets=sources,
        )
        print(f'=== OKX US FUNDING CONVERSION PLAN (Target: ${args.budget_usd:.2f} {quote}) ===')
        print(f"  Current {quote} Trading Balance: ${balances.get(quote, {}).get('avail_bal', 0.0):.4f}")
        if not plan:
            print(f'  No conversion needed (already funded or no eligible {sources} balance above minSz).')
        else:
            for step in plan:
                print(
                    f"  SELL {step['sell_qty']} {step['base_ccy']} on {step['inst_id']} "
                    f"@ ~${step['est_bid']:.6f} -> ~${step['est_proceeds_usd']:.2f} {quote}"
                )
            if args.execute_conversion:
                env_live = os.environ.get('OKX_LIVE_TRADING', '').strip().lower() == 'true'
                if not (args.live and env_live):
                    raise RuntimeError('Pass --live AND set OKX_LIVE_TRADING=true to execute conversion.')
                for step in plan:
                    resp = client.place_spot_order(
                        inst_id=step['inst_id'],
                        side='sell',
                        sz=step['sell_qty'],
                        ord_type='market',
                        tgt_ccy='base_ccy',
                    )
                    print(f"  [LIVE] Submitted conversion sell {step['inst_id']} -> ordId={resp.get('ordId')}")
        if args.plan_conversion and not args.execute_conversion:
            return

    portfolio = okx_live_spot.MicroSpotPortfolio(
        state_dir=args.state_dir,
        client=client,
        budget_usd=args.budget_usd,
        quote_ccy=quote,
        max_active_positions=args.max_positions,
        max_single_order_usd=args.budget_usd,
        order_type=args.order_type,
        live=args.live,
    )

    mode_banner = 'LIVE EXECUTION' if portfolio.live else 'DRY-RUN (NO ORDERS SENT)'
    print(f'=== OKX US ${args.budget_usd:.2f} OPTION-B SPOT BOT [{mode_banner}] ({now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")}) ===')
    print(f'  API Domain: {client.base_url} | Quote: {quote} | Max Positions: {args.max_positions}')

    # 1) Fetch live OKX US spot instrument specs & order books for the 6-pair universe
    instruments = client.get_spot_instruments(quote_ccy=quote, bases=okx_live_spot.SUPPORTED_BASES)
    spot_books = {inst_id: client.get_spot_order_book(inst_id, sz=5) for inst_id in instruments}

    # 2) Obtain live 1H MACD + meta-labeling signal radar
    use_bootstrap = args.bootstrap_trend and (len(portfolio.state['positions']) == 0)
    if args.from_snapshot:
        radar, open_5m_longs, source_meta = load_signals_from_5m_snapshot(
            snapshot_path=args.snapshot_path,
            bootstrap_trend=use_bootstrap,
            prob_threshold=args.prob_threshold,
        )
    else:
        radar, open_5m_longs, source_meta = compute_fresh_live_signals(
            bootstrap_trend=use_bootstrap,
            prob_threshold=args.prob_threshold,
        )

    # 3) Fetch live account balances only when running in LIVE mode
    live_balances: Optional[Dict] = None
    if portfolio.live:
        live_balances = client.get_trading_balances()
        print(f"  Live OKX US {quote} Trading Balance: ${live_balances.get(quote, {}).get('avail_bal', 0.0):.4f}")

    # 4) Execute exits & Option-B entries
    fills = portfolio.process_signals(
        signal_radar=radar,
        instruments=instruments,
        spot_books=spot_books,
        now_utc=now_utc,
        live_balances=live_balances,
        mirror_5m_open_longs=open_5m_longs if (args.sync_with_5m and args.from_snapshot) else None,
    )
    snap = portfolio.finalize_cycle(
        spot_books=spot_books,
        signal_radar=radar,
        cycle_fills=fills,
        now_utc=now_utc,
        source_meta=source_meta,
    )

    p = snap['portfolio']
    print(
        f"\nCycle #{snap['cycle_number']} [{snap['mode']}] | Equity: ${p['total_equity_usd']:.4f} "
        f"({p['total_return_pct']:+.2f}%) | Cash ({quote}): ${p['quote_cash_usd']:.4f} "
        f"| Invested: ${p['positions_value_usd']:.4f} | Fees: ${p['total_fees_usd']:.4f}"
    )

    print('\n--- OKX US SPOT INSTRUMENT MINIMUMS & LIVE RADAR ---')
    for r in radar:
        inst_id = okx_live_spot.map_signal_symbol_to_spot(r['symbol'], quote)
        spec = instruments.get(inst_id)
        book = spot_books.get(inst_id)
        if spec and book:
            min_usd = float(spec['min_sz']) * book['best_ask']
            sig_str = {1: 'BUY_LONG', -1: 'BEAR_EXIT', 0: 'HOLD'}[int(r['actionable_signal'])]
            gate = 'PASS' if r['meta_pass'] else 'REJECT'
            print(
                f"  {inst_id:<10} | Ask=${book['best_ask']:>10,.4f} | MinSz={str(spec['min_sz']):<8} "
                f"(~${min_usd:>4.2f}) | Trend={r['trend_regime']:<4} | Sig={sig_str:<9} "
                f"| P(win)={r['meta_prob']*100:5.1f}% [{gate}] | Vol={r['ann_vol']*100:4.1f}%"
            )

    if fills:
        print(f'\n--- EXECUTED FILLS ({len(fills)}) ---')
        for fl in fills:
            act = fl['action']
            if act == 'BUY_SPOT':
                print(
                    f"  [{fl['mode']}] BUY  {fl['inst_id']:<10} | Qty={fl['qty']:.6f} @ ${fl['fill_price']:,.4f} "
                    f"| Spent=${fl['notional_usd']:.2f} | Fee=${fl['fee_usd']:.4f} | P(win)={fl['meta_prob']*100:.1f}% ({fl['reason']})"
                )
            elif act == 'SELL_SPOT':
                print(
                    f"  [{fl['mode']}] SELL {fl['inst_id']:<10} | Qty={fl['qty']:.6f} @ ${fl['fill_price']:,.4f} "
                    f"| Proceeds=${fl['proceeds_usd']:.2f} | NetPnL=${fl['net_pnl_usd']:+.4f} ({fl['reason']})"
                )
            else:
                print(f"  [{fl['mode']}] {act} {fl['inst_id']}: {fl}")
    else:
        print('\n--- EXECUTED FILLS (0 — waiting for next confirmed 1H signal passing meta gate) ---')

    if snap['open_positions']:
        print(f"\n--- MANAGED SPOT POSITIONS ({len(snap['open_positions'])}) ---")
        for op in snap['open_positions']:
            print(
                f"  LONG {op['inst_id']:<10} | Qty={op['qty']:.6f} | Entry=${op['entry_price']:,.4f} "
                f"-> Mark=${op['mark_price']:,.4f} | Value=${op['market_value_usd']:.4f} "
                f"| uPnL=${op['unrealized_pnl_usd']:+.4f} ({op['return_pct']:+.2f}%)"
            )

    print(f'\nPersisted state & ledger -> {args.state_dir}')


if __name__ == '__main__':
    main()
