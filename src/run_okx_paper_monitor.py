"""
Zero-Key Live Forward OKX Paper-Trading & Signal Monitor CLI.

Pulls live OKX v5 public data (no API keys required) across the 6-pair liquid universe
(`BTC-USDT`, `ETH-USDT`, `SOL-USDT`, `XRP-USDT`, `DOGE-USDT`, `AVAX-USDT`):
  - Live L2 `books5` order books (mid, spread bps, top-5 depth USD)
  - Recent 900 hourly (`1H`) candles (~37.5 days) for feature warmup & purged meta-labeling fit
  - Recent 120 realized 8-hour SWAP funding settlements

Runs the 6-pair `1H` MACD `12/26` + Rolling Meta-Labeling classifier, updates the persistent
$5,000,000 forward paper portfolio (`outputs/okx_paper/`), and prints a live console radar.

Usage:
    # Standard strict-crossover cycle (idempotent within each confirmed 1H bar)
    python src/run_okx_paper_monitor.py

    # Optional initial seed on Cycle 1: allow entering active MACD trends with P(win) >= threshold
    python src/run_okx_paper_monitor.py --bootstrap-trend
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from pypm import capacity_sim, indicators, metrics, okx_data, paper_trader, signals
from run_okx_5m_perp_suite import compute_1h_meta_features

PAIRS = okx_data.OKX_MULTI_PAIRS
STATE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'outputs',
    'okx_paper',
)


def fetch_live_market_state(bars_1h: int = 900, funding_records: int = 120) -> Tuple[Dict, Dict, Dict, Dict]:
    """Fetch live OKX v5 L2 order books, 1H candles, and recent 8h SWAP funding settlements."""
    live_books: Dict[str, Dict] = {}
    candles_by_sym: Dict[str, pd.DataFrame] = {}
    funding_series_by_sym: Dict[str, pd.Series] = {}
    funding_events_by_sym: Dict[str, List[Dict]] = {}

    for sym in PAIRS:
        live_books[sym] = okx_data.fetch_okx_order_book(sym, sz=5)
        df_c = okx_data.fetch_okx_candles(inst_id=sym, bar='1H', total_bars=bars_1h)
        candles_by_sym[sym] = df_c

        df_f = okx_data.fetch_okx_funding_history(inst_id=f'{sym}-SWAP', total_records=funding_records)
        funding_series_by_sym[sym] = df_f['funding_rate']
        funding_events_by_sym[sym] = [
            {'time_utc': ts.tz_localize(timezone.utc).isoformat(), 'rate': float(val)}
            for ts, val in df_f['funding_rate'].items()
        ]

    return live_books, candles_by_sym, funding_series_by_sym, funding_events_by_sym


def fit_purged_live_meta_model(
    candles_by_sym: Dict[str, pd.DataFrame],
    funding_series_by_sym: Dict[str, pd.Series],
    label_horizon_hours: int = 24,
) -> Tuple[RandomForestClassifier, List[str], Dict[str, pd.DataFrame], Dict]:
    """Fit binary 1H meta-labeling RF strictly on completed historical MACD 12/26 trades."""
    feats_by_sym: Dict[str, pd.DataFrame] = {}
    rows = []

    for sym, df in candles_by_sym.items():
        # Drop the still-forming current hour (last bar) so features & signals use confirmed closes only
        confirmed = df.iloc[:-1]
        close = confirmed['close']
        qvol = confirmed['quote_volume']
        fund = funding_series_by_sym[sym].reindex(confirmed.index).fillna(0.0)

        feats = compute_1h_meta_features(close, qvol, fund)
        feats_by_sym[sym] = feats

        sig = signals.create_macd_signal(close, 12, 26).fillna(0.0)
        max_train_ts = close.index.max() - pd.Timedelta(hours=label_horizon_hours)
        entries = sig[sig.isin([-1.0, 1.0])].index
        entries = entries[entries <= max_train_ts]

        for dt in entries:
            side = int(sig.loc[dt])
            end_pos = close.index.searchsorted(dt + pd.Timedelta(hours=label_horizon_hours))
            if end_pos >= len(close.index):
                continue
            end_dt = close.index[end_pos]
            dir_ret = side * (float(close.loc[end_dt]) / float(close.loc[dt]) - 1.0)
            y_win = 1 if dir_ret > 0.0005 else 0
            rec = feats.loc[dt].to_dict()
            rec['side'] = float(side)
            rec['y'] = y_win
            rows.append(rec)

    train_df = pd.DataFrame(rows).dropna()
    feature_cols = [c for c in train_df.columns if c != 'y']
    X = train_df[feature_cols]
    y = train_df['y'].astype(int)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X, y)

    info = {
        'training_trades': int(len(train_df)),
        'positive_class_rate': round(float(y.mean()), 4),
        'label_horizon_hours': label_horizon_hours,
        'feature_count': len(feature_cols),
    }
    return clf, feature_cols, feats_by_sym, info


def evaluate_live_radar(
    candles_by_sym: Dict[str, pd.DataFrame],
    feats_by_sym: Dict[str, pd.DataFrame],
    live_books: Dict[str, Dict],
    clf: RandomForestClassifier,
    feature_cols: List[str],
    prob_threshold: float = 0.50,
    bootstrap_trend: bool = False,
) -> List[Dict]:
    """Compute live MACD trend, crossover signal, meta P(win), vol, and L2 TWAP impact per pair."""
    pos_idx = list(clf.classes_).index(1)
    radar: List[Dict] = []

    for sym in PAIRS:
        confirmed = candles_by_sym[sym].iloc[:-1]
        close = confirmed['close']
        last_ts = close.index[-1]
        last_bar_iso = last_ts.tz_localize(timezone.utc).isoformat()

        macd_series = indicators.calculate_macd_oscillator(close, 12, 26)
        macd_now = float(macd_series.iloc[-1])
        trend_side = 1 if macd_now > 0 else (-1 if macd_now < 0 else 0)

        sig_series = signals.create_macd_signal(close, 12, 26).fillna(0.0)
        raw_cross = int(sig_series.iloc[-1])

        # Trailing 72h annualized realized volatility
        log_ret = metrics.calculate_log_return_series(close)
        ann_vol = float(log_ret.rolling(72).std().iloc[-1] * np.sqrt(24.0 * 365.0))

        # Score the candidate direction (fresh crossover, or active trend direction for radar visibility)
        eval_side = raw_cross if raw_cross != 0 else trend_side
        row_feats = feats_by_sym[sym].loc[last_ts].to_dict()
        row_feats['side'] = float(eval_side)
        X_now = pd.DataFrame([row_feats])[feature_cols]
        meta_prob = float(clf.predict_proba(X_now)[0, pos_idx]) if not X_now.isna().any().any() else 0.5

        actionable = raw_cross
        reason = 'MACD_1H_CROSSOVER'
        if actionable == 0 and bootstrap_trend and trend_side != 0:
            actionable = trend_side
            reason = 'BOOTSTRAP_ACTIVE_TREND'

        meta_pass = meta_prob >= prob_threshold
        book = live_books[sym]
        est_impact_bps = capacity_sim.compute_sqrt_impact_bps(
            order_notional_usd=625_000.0,
            top5_depth_usd=float(book['top5_depth_usd']),
            twap_slices=10,
        )

        radar.append(
            {
                'symbol': sym,
                'bar_utc': last_bar_iso,
                'mid_price': round(float(book['mid_price']), 4),
                'spread_bps': round(float(book['spread_bps']), 3),
                'top5_depth_usd': round(float(book['top5_depth_usd']), 2),
                'est_twap10_impact_bps': round(est_impact_bps, 3),
                'macd_12_26': round(macd_now, 6),
                'trend_regime': 'BULL' if trend_side == 1 else ('BEAR' if trend_side == -1 else 'FLAT'),
                'fresh_crossover': raw_cross,
                'actionable_signal': actionable,
                'meta_prob': round(meta_prob, 4),
                'meta_pass': meta_pass,
                'ann_vol': round(ann_vol, 4),
                'reason': reason,
            }
        )

    return radar


def main() -> None:
    parser = argparse.ArgumentParser(description='Run one zero-key live OKX forward paper-trading cycle.')
    parser.add_argument('--state-dir', type=str, default=STATE_DIR, help='Directory for persistent paper state.')
    parser.add_argument('--prob-threshold', type=float, default=0.50, help='Meta-labeling P(win) gate.')
    parser.add_argument(
        '--bootstrap-trend',
        action='store_true',
        help='If no positions are open yet, allow entering active MACD trends that pass meta-labeling.',
    )
    args = parser.parse_args()

    now_utc = datetime.now(timezone.utc)
    portfolio = paper_trader.PaperPortfolio(state_dir=args.state_dir)

    print(f'=== LIVE OKX FORWARD PAPER-TRADING MONITOR ({now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")}) ===')
    live_books, candles_by_sym, funding_series_by_sym, funding_events_by_sym = fetch_live_market_state()

    # 1) Accrue wall-clock reserve yield & settle any newly realized 8h SWAP funding
    accrued_yield = portfolio.accrue_reserve_yield(now_utc)
    settled_funding = portfolio.settle_funding(funding_events_by_sym, live_books)

    # 2) Fit strictly purged 1H meta-labeling classifier & score live 6-pair radar
    clf, feature_cols, feats_by_sym, model_info = fit_purged_live_meta_model(
        candles_by_sym, funding_series_by_sym
    )
    use_bootstrap = args.bootstrap_trend and (len(portfolio.state['positions']) == 0)
    radar = evaluate_live_radar(
        candles_by_sym,
        feats_by_sym,
        live_books,
        clf,
        feature_cols,
        prob_threshold=args.prob_threshold,
        bootstrap_trend=use_bootstrap,
    )

    # 3) Execute simulated TWAP-10 L2 paper fills & persist cycle snapshot
    fills = portfolio.process_signals(radar, live_books, now_utc)
    snap = portfolio.finalize_cycle(live_books, radar, fills, model_info, now_utc)

    p = snap['portfolio']
    print(
        f"Cycle #{snap['cycle_number']} | Equity: ${p['total_equity_usd']:,.2f} ({p['total_return_pct']:+.3f}%) "
        f"| Active: ${p['active_equity_usd']:,.2f} | Reserve: ${p['reserve_cash_usd']:,.2f} "
        f"| Gross Exp: ${p['gross_exposure_usd']:,.0f} | Net Exp: ${p['net_exposure_usd']:+,.0f}"
    )
    print(
        f"  PnL Attribution -> Unrealized: ${p['unrealized_pnl_usd']:+,.2f} | Realized: ${p['realized_pnl_usd']:+,.2f} "
        f"| Funding: ${p['net_funding_pnl_usd']:+,.2f} (cycle ${settled_funding:+,.2f}) "
        f"| Reserve Yield: +${p['reserve_yield_usd']:,.2f} (cycle +${accrued_yield:,.2f}) | Exec Cost: ${p['execution_cost_usd']:,.2f}"
    )
    print(f"  Meta-Model: {model_info['training_trades']} purged 1H trades (base win rate {model_info['positive_class_rate']*100:.1f}%)\n")

    print('--- 6-PAIR LIVE SIGNAL & META-LABELING RADAR ---')
    for r in radar:
        status = 'PASS' if r['meta_pass'] else 'HOLD'
        cross_str = {1: 'BUY_CROSS', -1: 'SELL_CROSS', 0: 'NONE'}[r['fresh_crossover']]
        print(
            f"  {r['symbol']:<10} | Mid=${r['mid_price']:>10,.4f} | Trend={r['trend_regime']:<4} | Cross={cross_str:<10} "
            f"| P(win)={r['meta_prob']*100:5.1f}% [{status}] | Vol={r['ann_vol']*100:5.1f}% "
            f"| Top5=${r['top5_depth_usd']:>9,.0f} | TWAP10={r['est_twap10_impact_bps']:.2f}bps"
        )

    if fills:
        print(f'\n--- EXECUTED PAPER FILLS ({len(fills)}) ---')
        for fl in fills:
            print(
                f"  {fl['action']:<11} {fl['symbol']:<10} @ ${fl['fill_price']:,.4f} | "
                f"Notional=${fl['notional_usd']:,.0f} | Impact={fl['impact_bps']:.2f}bps | Cost=${fl['cost_usd']:,.2f} ({fl['reason']})"
            )
    else:
        print('\n--- EXECUTED PAPER FILLS (0 — waiting for next confirmed 1H crossover passing meta gate) ---')

    if snap['open_positions']:
        print(f"\n--- OPEN PAPER POSITIONS ({len(snap['open_positions'])}) ---")
        for op in snap['open_positions']:
            print(
                f"  {op['side']:<5} {op['symbol']:<10} | Entry=${op['entry_price']:,.4f} -> Mark=${op['mark_price']:,.4f} "
                f"| Notional=${op['notional_usd']:,.0f} | uPnL=${op['unrealized_pnl_usd']:+,.2f} ({op['return_pct']:+.2f}%) "
                f"| P(win)={op['meta_prob']*100:.1f}%"
            )

    print(f'\nPersisted state & telemetry -> {args.state_dir}')


if __name__ == '__main__':
    main()
