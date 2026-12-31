"""
$5,000,000 Multi-Pair OKX Long/Short Perpetual & 1H Meta-Labeling Suite.

Upgrades `pypm` across 6 liquid OKX pairs (`BTC-USDT`, `ETH-USDT`, `SOL-USDT`,
`XRP-USDT`, `DOGE-USDT`, `AVAX-USDT`) with:
  1. Real OKX v5 8-hour SWAP funding-rate history (`/api/v5/public/funding-rate-history`)
  2. Live OKX v5 `books5` L2 order-book depth + `fourthStateSim.js` square-root impact (TWAP-10)
  3. Long/Short Perpetuals + Inverse-Volatility Position Sizing + ATR Trailing Stops
  4. High-Sample-Size 1H Multi-Pair Rolling Walk-Forward Meta-Labeling (500+ trades)
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from pypm import indicators, metrics, okx_data, perp_sim, signals

INITIAL_CASH = 5_000_000.0
ACTIVE_ALLOC_PCT = 50.0
RESERVE_YIELD_APY = 4.25
ROUND_TRIP_FEE_BPS = 2.5
TWAP_SLICES = 10
MULTI_PAIRS = okx_data.OKX_MULTI_PAIRS
BASE_PAIRS = okx_data.OKX_DEFAULT_PAIRS
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'outputs',
    'okx_5m',
)


def load_ohlc_bundle(pairs: List[str], data_dir: str) -> Dict[str, pd.DataFrame]:
    bundle = {}
    for attr in ['close', 'high', 'low', 'quote_volume']:
        bundle[attr] = okx_data.load_okx_matrix(pairs, attr=attr, data_dir=data_dir)
    common_idx = bundle['close'].dropna().index
    for k in bundle:
        bundle[k] = bundle[k].reindex(common_idx)
    return bundle


def compute_vol_and_atr(
    bundle: Dict[str, pd.DataFrame],
    vol_window: int,
    atr_window: int,
    bars_per_year: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    close, high, low = bundle['close'], bundle['high'], bundle['low']
    log_rets = close.apply(metrics.calculate_log_return_series, axis=0)
    ann_vol = log_rets.rolling(vol_window).std() * np.sqrt(bars_per_year)
    atr_df = pd.DataFrame(
        {
            s: perp_sim.calculate_atr(high[s], low[s], close[s], n=atr_window)
            for s in close.columns
        },
        index=close.index,
    )
    return ann_vol, atr_df


def macd_signal_and_strength(
    close: pd.DataFrame,
    n1: int = 12,
    n2: int = 26,
    vol: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ternary MACD zero-cross signal (+1/-1/0) ranked by volatility-normalized MACD strength."""
    sig = close.apply(signals.create_macd_signal, args=(n1, n2), axis=0)
    macd_raw = close.apply(indicators.calculate_macd_oscillator, args=(n1, n2), axis=0)
    norm_strength = (macd_raw.abs() / close).fillna(0.0)
    if vol is not None:
        norm_strength = (norm_strength / vol.replace(0, np.nan)).fillna(0.0)
    return sig, norm_strength


def build_ew_index(close: pd.DataFrame) -> pd.Series:
    return 100.0 * (close / close.iloc[0]).mean(axis=1)


def compute_1h_meta_features(close: pd.Series, qvol: pd.Series, funding: pd.Series) -> pd.DataFrame:
    """Rich stationary intraday feature set for 1H multi-pair meta-labeling."""
    log_p = np.log(close)
    log_v = np.log(qvol.replace(0, np.nan))
    ret = metrics.calculate_log_return_series(close)
    feats: Dict[str, pd.Series] = {}

    for w in [6, 12, 24, 72, 168]:
        feats[f'ret_{w}h'] = log_p - log_p.shift(w)
        feats[f'vol_{w}h'] = ret.rolling(w).std() * np.sqrt(24.0 * 365.0)
        feats[f'vratio_{w}h'] = log_v.rolling(6).mean() - log_v.rolling(w).mean()

    sma24 = indicators.calculate_simple_moving_average(close, 24)
    sma72 = indicators.calculate_simple_moving_average(close, 72)
    sma168 = indicators.calculate_simple_moving_average(close, 168)
    bands = indicators.calculate_bollinger_bands(close, 24)
    macd12 = indicators.calculate_macd_oscillator(close, 12, 26)

    feats['dist_sma24'] = (close / sma24) - 1.0
    feats['dist_sma72'] = (close / sma72) - 1.0
    feats['dist_sma168'] = (close / sma168) - 1.0
    feats['trend_24_168'] = (sma24 / sma168) - 1.0
    feats['macd_norm'] = macd12 / close
    bw = (bands['upper'] - bands['lower']).replace(0, np.nan)
    feats['bb_z'] = (close - bands['middle']) / (bw / 4.0)
    # Trailing 24h cumulative funding rate (captures crowded perp positioning!)
    feats['funding_24h'] = funding.rolling(24).sum()
    feats['funding_72h'] = funding.rolling(72).sum()
    return pd.DataFrame(feats)


def run_1h_multipair_meta_labeling(
    bundle: Dict[str, pd.DataFrame],
    funding_1h: pd.DataFrame,
    vol_1h: pd.DataFrame,
    atr_1h: pd.DataFrame,
    spread_map: Dict[str, float],
    depth_map: Dict[str, float],
    oos_days: int = 60,
    retrain_days: int = 14,
    label_horizon_hours: int = 24,
    prob_threshold: float = 0.50,
) -> Tuple[Dict, Dict, Dict, Dict]:
    """
    High-sample-size 1H Multi-Pair Rolling Walk-Forward Meta-Labeling across all 6 OKX pairs:
      - Primary signal: MACD 12/26 (+1 long, -1 short)
      - Meta-label y=1 if forward `label_horizon_hours` directional return (net of 5 bps hurdle) > 0
      - Purged bi-weekly retraining (strictly using trades whose outcome finished BEFORE fold start)
      - Compares on the exact same 60-day OOS window:
          1) 6-Pair 1H Long-Only MACD 12/26
          2) 6-Pair 1H Long/Short Perp MACD 12/26 (Unfiltered)
          3) 6-Pair 1H Long/Short Perp MACD 12/26 + Rolling Meta-Labeling Filter
    """
    close, high, low, qvol = bundle['close'], bundle['high'], bundle['low'], bundle['quote_volume']
    sig_all, pref_all = macd_signal_and_strength(close, 12, 26, vol_1h)

    feats_by_sym = {
        s: compute_1h_meta_features(close[s], qvol[s], funding_1h[s]) for s in close.columns
    }
    feature_cols = list(feats_by_sym[close.columns[0]].columns)

    # Build full labeled table of every primary MACD (+1/-1) entry across all 6 pairs
    event_rows = []
    max_ts = close.index.max() - pd.Timedelta(hours=label_horizon_hours)
    for sym in close.columns:
        s_sig = sig_all[sym].fillna(0.0)
        entries = s_sig[s_sig.isin([-1.0, 1.0])].index
        entries = entries[entries <= max_ts]
        if len(entries) == 0:
            continue
        p = close[sym]
        f = feats_by_sym[sym]
        for dt in entries:
            side = int(s_sig.loc[dt])
            end_dt = dt + pd.Timedelta(hours=label_horizon_hours)
            end_pos = p.index.searchsorted(end_dt)
            if end_pos >= len(p.index):
                continue
            actual_end = p.index[end_pos]
            dir_ret = side * (float(p.loc[actual_end]) / float(p.loc[dt]) - 1.0)
            y_win = 1 if dir_ret > 0.0005 else 0  # Beat 5 bps round-trip hurdle
            row = f.loc[dt].to_dict()
            row['side'] = float(side)
            row['y'] = y_win
            row['end_date'] = actual_end
            row['symbol'] = sym
            row['date'] = dt
            event_rows.append(row)

    events_df = pd.DataFrame(event_rows).set_index('date').sort_index().dropna()
    model_cols = feature_cols + ['side']

    oos_start = close.index.max() - pd.Timedelta(days=oos_days)
    oos_close = close[close.index >= oos_start]
    oos_high = high.reindex(oos_close.index)
    oos_low = low.reindex(oos_close.index)
    oos_vol = vol_1h.reindex(oos_close.index)
    oos_atr = atr_1h.reindex(oos_close.index)
    oos_fund = funding_1h.reindex(oos_close.index)
    oos_bench = build_ew_index(oos_close)

    # Bi-weekly rolling folds
    folds = []
    cur = oos_start
    end_ts = close.index.max()
    while cur < end_ts:
        folds.append(cur)
        cur = cur + pd.Timedelta(days=retrain_days)

    meta_sig = sig_all.reindex(oos_close.index).fillna(0.0).copy()
    meta_pref = pref_all.reindex(oos_close.index).fillna(0.0).copy()

    total_seen = 0
    total_kept = 0
    eval_n = 0
    eval_ok = 0
    kept_win = 0
    kept_eval = 0
    raw_win = 0
    fold_logs = []

    for i, f_start in enumerate(folds):
        f_end = folds[i + 1] if i + 1 < len(folds) else end_ts + pd.Timedelta(hours=1)
        # Strictly purged: label end_date < f_start
        tr = events_df[events_df['end_date'] < f_start]
        if len(tr) < 40 or tr['y'].nunique() < 2:
            continue

        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=8,
            random_state=42 + i,
            n_jobs=-1,
        )
        clf.fit(tr[model_cols], tr['y'].astype(int))
        pos_idx = list(clf.classes_).index(1)

        fold_seen = 0
        fold_kept = 0
        fold_ok = 0
        fold_eval = 0

        for sym in close.columns:
            mask = (meta_sig.index >= f_start) & (meta_sig.index < f_end) & (meta_sig[sym].isin([-1.0, 1.0]))
            entry_dts = meta_sig.index[mask]
            if len(entry_dts) == 0:
                continue
            X_f = feats_by_sym[sym].loc[entry_dts, feature_cols].copy()
            X_f['side'] = meta_sig.loc[entry_dts, sym].astype(float)
            X_f = X_f.dropna()
            if X_f.empty:
                continue

            probs = clf.predict_proba(X_f[model_cols])[:, pos_idx]
            for dt, prob in zip(X_f.index, probs):
                fold_seen += 1
                total_seen += 1
                meta_pref.loc[dt, sym] = float(prob)
                keep = prob >= prob_threshold
                if not keep:
                    meta_sig.loc[dt, sym] = 0.0
                else:
                    fold_kept += 1
                    total_kept += 1

                gt = events_df[(events_df.index == dt) & (events_df['symbol'] == sym)]
                if not gt.empty:
                    y_true = int(gt['y'].iloc[0])
                    fold_eval += 1
                    eval_n += 1
                    raw_win += y_true
                    if (1 if keep else 0) == y_true:
                        fold_ok += 1
                        eval_ok += 1
                    if keep:
                        kept_eval += 1
                        kept_win += y_true

        fold_logs.append(
            {
                'fold': i + 1,
                'window': f'{f_start.date()} -> {min(f_end, end_ts).date()}',
                'train_trades': int(len(tr)),
                'seen': fold_seen,
                'kept': fold_kept,
                'fold_acc': round(fold_ok / fold_eval, 4) if fold_eval > 0 else None,
            }
        )

    common = dict(
        initial_cash=INITIAL_CASH,
        max_active_positions=4,
        active_allocation_pct=ACTIVE_ALLOC_PCT,
        reserve_yield_apy=RESERVE_YIELD_APY,
        use_vol_targeting=True,
        target_annual_vol=0.25,
        max_gross_leverage=1.0,
        max_single_weight=0.35,
        atr_stop_mult=None,
        round_trip_fee_bps=ROUND_TRIP_FEE_BPS,
        spread_bps_by_symbol=spread_map,
        top5_depth_by_symbol=depth_map,
        twap_slices=TWAP_SLICES,
    )

    sim_lo = perp_sim.PerpPortfolioSimulator(allow_shorts=False, **common)
    sim_lo.simulate(oos_close, sig_all.reindex(oos_close.index), pref_all.reindex(oos_close.index), oos_vol, oos_atr, oos_fund, oos_high, oos_low)

    sim_ls = perp_sim.PerpPortfolioSimulator(allow_shorts=True, **common)
    sim_ls.simulate(oos_close, sig_all.reindex(oos_close.index), pref_all.reindex(oos_close.index), oos_vol, oos_atr, oos_fund, oos_high, oos_low)

    sim_meta = perp_sim.PerpPortfolioSimulator(allow_shorts=True, **common)
    sim_meta.simulate(oos_close, meta_sig, meta_pref, oos_vol, oos_atr, oos_fund, oos_high, oos_low)

    diag = {
        'total_labeled_1h_trades': int(len(events_df)),
        'oos_window': f'{oos_close.index.min()} -> {oos_close.index.max()}',
        'retrain_days': retrain_days,
        'primary_signals_seen': total_seen,
        'meta_signals_kept': total_kept,
        'pass_rate': round(total_kept / max(1, total_seen), 4),
        'meta_oos_accuracy': round(eval_ok / max(1, eval_n), 4),
        'raw_primary_precision': round(raw_win / max(1, eval_n), 4),
        'filtered_precision': round(kept_win / max(1, kept_eval), 4),
        'folds': fold_logs,
    }

    return (
        (sim_lo.summary('6-Pair 1H Long-Only MACD 12/26', oos_bench), sim_lo.equity_series),
        (sim_ls.summary('6-Pair 1H Long/Short Perp MACD 12/26', oos_bench), sim_ls.equity_series),
        (sim_meta.summary('6-Pair 1H L/S Perp + Rolling Meta-Labeling', oos_bench), sim_meta.equity_series),
        diag,
    )


def plot_curves(curves: Dict[str, pd.Series], title: str, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={'height_ratios': [3, 1.3]}, sharex=True)
    palette = ['#2563eb', '#16a34a', '#9333ea', '#d97706', '#0ea5e9', '#64748b']

    for (label, eq), col in zip(curves.items(), palette):
        is_b = 'Buy & Hold' in label
        ax1.plot(eq.index, eq.values / 1e6, label=label, linewidth=1.4 if is_b else 2.2, linestyle='--' if is_b else '-', color=col)
        dd = -100.0 * metrics.calculate_drawdown_series(eq, method='percent')
        ax2.plot(dd.index, dd.values, linewidth=1.3, linestyle='--' if is_b else '-', color=col)

    ax1.axhline(INITIAL_CASH / 1e6, color='#94a3b8', linestyle=':', linewidth=1.0)
    ax1.set_title(title, fontsize=13, fontweight='bold')
    ax1.set_ylabel('Portfolio Equity ($ Millions)')
    ax1.yaxis.set_major_formatter(mtick.FormatStrFormatter('$%.2fM'))
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=8.5, framealpha=0.92)

    ax2.set_ylabel('Drawdown (%)')
    ax2.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f%%'))
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Live OKX L2 order books across all 6 pairs
    live_books = {p: okx_data.fetch_okx_order_book(p, sz=5) for p in MULTI_PAIRS}
    spread_map = {p: snap['spread_bps'] for p, snap in live_books.items()}
    depth_map = {p: snap['top5_depth_usd'] for p, snap in live_books.items()}

    print('=== LIVE OKX v5 L2 BOOKS5 (6-PAIR UNIVERSE) ===')
    for p, snap in live_books.items():
        print(f"  {p:<10}: mid=${snap['mid_price']:>10,.4f} | spread={snap['spread_bps']:.3f} bps | top5=${snap['top5_depth_usd']:>9,.0f}")

    # 2. Load Daily 6-pair OHLC + Real 2-Year OKX SWAP Funding Rates
    d_bundle = load_ohlc_bundle(MULTI_PAIRS, okx_data.OKX_DATA_DIR)
    d_vol, d_atr = compute_vol_and_atr(d_bundle, vol_window=30, atr_window=14, bars_per_year=365.0)
    d_funding = okx_data.load_okx_funding_matrix(
        MULTI_PAIRS, target_index=d_bundle['close'].index, freq='1D', backfill_mean=True
    )

    # Focus on exact 2-year window with real funding-rate coverage (2025-01-01 -> 2026-12-31)
    start_2y = pd.Timestamp('2025-01-01')
    mask_2y = d_bundle['close'].index >= start_2y
    c2y = d_bundle['close'].loc[mask_2y]
    h2y = d_bundle['high'].loc[mask_2y]
    l2y = d_bundle['low'].loc[mask_2y]
    v2y = d_vol.loc[mask_2y]
    a2y = d_atr.loc[mask_2y]
    f2y = d_funding.loc[mask_2y]
    bench_6_2y = build_ew_index(c2y)
    bench_btc_2y = c2y['BTC-USDT']

    sig12, pref12 = macd_signal_and_strength(d_bundle['close'], 12, 26, d_vol)
    sig5, pref5 = macd_signal_and_strength(d_bundle['close'], 5, 34, d_vol)
    sig12_2y, pref12_2y = sig12.loc[mask_2y], pref12.loc[mask_2y]
    sig5_2y, pref5_2y = sig5.loc[mask_2y], pref5.loc[mask_2y]

    def _run_2y(label, pairs, sig_df, pref_df, **kw):
        sim = perp_sim.PerpPortfolioSimulator(
            initial_cash=INITIAL_CASH,
            active_allocation_pct=ACTIVE_ALLOC_PCT,
            reserve_yield_apy=RESERVE_YIELD_APY,
            round_trip_fee_bps=ROUND_TRIP_FEE_BPS,
            spread_bps_by_symbol=spread_map,
            top5_depth_by_symbol=depth_map,
            twap_slices=TWAP_SLICES,
            **kw,
        )
        sim.simulate(c2y[pairs], sig_df[pairs], pref_df[pairs], v2y[pairs], a2y[pairs], f2y[pairs], h2y[pairs], l2y[pairs])
        return sim.summary(label, bench_6_2y), sim.equity_series

    r_base2, eq_base2 = _run_2y(
        '2-Pair Long-Only Baseline (Equal Slots)',
        BASE_PAIRS, sig12_2y, pref12_2y,
        max_active_positions=2, allow_shorts=False, use_vol_targeting=False, atr_stop_mult=None,
    )
    r_lo6, eq_lo6 = _run_2y(
        '6-Pair Long-Only (Vol-Target + 2.8x ATR)',
        MULTI_PAIRS, sig12_2y, pref12_2y,
        max_active_positions=4, allow_shorts=False, use_vol_targeting=True, target_annual_vol=0.25, max_gross_leverage=1.0, atr_stop_mult=2.8,
    )
    r_ls6_12, eq_ls6_12 = _run_2y(
        '6-Pair Long/Short Perp MACD 12/26 (Vol + ATR + Funding)',
        MULTI_PAIRS, sig12_2y, pref12_2y,
        max_active_positions=4, allow_shorts=True, use_vol_targeting=True, target_annual_vol=0.25, max_gross_leverage=1.0, atr_stop_mult=2.8,
    )
    r_ls6_5, eq_ls6_5 = _run_2y(
        '6-Pair Long/Short Perp MACD 5/34 (Vol + ATR + Funding)',
        MULTI_PAIRS, sig5_2y, pref5_2y,
        max_active_positions=4, allow_shorts=True, use_vol_targeting=True, target_annual_vol=0.25, max_gross_leverage=1.0, atr_stop_mult=2.8,
    )
    r_ls6_nostop, eq_ls6_nostop = _run_2y(
        '6-Pair Long/Short Perp MACD 12/26 (Vol + Funding, No Stop)',
        MULTI_PAIRS, sig12_2y, pref12_2y,
        max_active_positions=4, allow_shorts=True, use_vol_targeting=True, target_annual_vol=0.25, max_gross_leverage=1.0, atr_stop_mult=None,
    )

    # Also evaluate 2026 Bear Year (365d) specifically!
    start_1y = d_bundle['close'].index.max() - pd.Timedelta(days=365)
    mask_1y = d_bundle['close'].index >= start_1y
    c1y, h1y, l1y = d_bundle['close'].loc[mask_1y], d_bundle['high'].loc[mask_1y], d_bundle['low'].loc[mask_1y]
    v1y, a1y, f1y = d_vol.loc[mask_1y], d_atr.loc[mask_1y], d_funding.loc[mask_1y]
    bench_6_1y = build_ew_index(c1y)

    sim_ls_bear = perp_sim.PerpPortfolioSimulator(
        initial_cash=INITIAL_CASH, max_active_positions=4, active_allocation_pct=ACTIVE_ALLOC_PCT,
        reserve_yield_apy=RESERVE_YIELD_APY, allow_shorts=True, use_vol_targeting=True,
        target_annual_vol=0.25, max_gross_leverage=1.0, atr_stop_mult=None,
        round_trip_fee_bps=ROUND_TRIP_FEE_BPS, spread_bps_by_symbol=spread_map,
        top5_depth_by_symbol=depth_map, twap_slices=TWAP_SLICES,
    )
    sim_ls_bear.simulate(c1y, sig12.loc[mask_1y], pref12.loc[mask_1y], v1y, a1y, f1y, h1y, l1y)
    r_ls_bear = sim_ls_bear.summary('6-Pair L/S Perp MACD 12/26 (2026 Bear 365d, No Stop)', bench_6_1y)

    print('\n=== 2-YEAR MULTI-PAIR PERP SUITE ($5M | 2025-2026 | REAL OKX FUNDING) ===')
    for r in [r_base2, r_lo6, r_ls6_12, r_ls6_5, r_ls6_nostop]:
        print(
            f"  {r['strategy']:<58} | Eq=${r['final_equity']:>10,.0f} ({r['percent_return']*100:+6.2f}%) "
            f"| Sh={r['sharpe_ratio']:+5.2f} | DD={r['percent_max_drawdown']*100:5.2f}% "
            f"| L/S={r['long_trades']}/{r['short_trades']} | Fund=${r['net_funding_pnl_usd']:+,.0f} | Stops={r['atr_stops_hit']}"
        )
    print(f"  Benchmarks (2Y): 6-Pair EW=${INITIAL_CASH*(bench_6_2y.iloc[-1]/bench_6_2y.iloc[0]):,.0f} ({(bench_6_2y.iloc[-1]/bench_6_2y.iloc[0]-1)*100:+.2f}%) | BTC=${INITIAL_CASH*(bench_btc_2y.iloc[-1]/bench_btc_2y.iloc[0]):,.0f}")
    print(
        f"  2026 Bear 365d L/S Perp: Eq=${r_ls_bear['final_equity']:,.0f} ({r_ls_bear['percent_return']*100:+.2f}%) "
        f"| Sh={r_ls_bear['sharpe_ratio']:+.2f} | DD={r_ls_bear['percent_max_drawdown']*100:.2f}% "
        f"| LongPnL=${r_ls_bear['long_net_pnl_usd']:+,.0f} | ShortPnL=${r_ls_bear['short_net_pnl_usd']:+,.0f} "
        f"| Fund=${r_ls_bear['net_funding_pnl_usd']:+,.0f} | 6-Pair EW Bench={r_ls_bear['benchmark_return']*100:+.2f}%"
    )

    # 3. Intraday 1H 6-Pair Meta-Labeling Suite (90d dataset, trailing 60d strictly OOS)
    h1_dir = os.path.join(okx_data.OKX_DATA_DIR, '1H')
    h1_bundle = load_ohlc_bundle(MULTI_PAIRS, h1_dir)
    h1_vol, h1_atr = compute_vol_and_atr(h1_bundle, vol_window=72, atr_window=24, bars_per_year=24.0 * 365.0)
    h1_funding = okx_data.load_okx_funding_matrix(MULTI_PAIRS, target_index=h1_bundle['close'].index, freq='1H')

    (r_1h_lo, eq_1h_lo), (r_1h_ls, eq_1h_ls), (r_1h_meta, eq_1h_meta), diag_1h = run_1h_multipair_meta_labeling(
        h1_bundle, h1_funding, h1_vol, h1_atr, spread_map, depth_map
    )

    print('\n=== 1H MULTI-PAIR ROLLING META-LABELING (60D STRICT OOS | 6 PAIRS | REAL 8H FUNDING) ===')
    for r in [r_1h_lo, r_1h_ls, r_1h_meta]:
        print(
            f"  {r['strategy']:<48} | Eq=${r['final_equity']:>10,.0f} ({r['percent_return']*100:+6.2f}%) "
            f"| Sh={r['sharpe_ratio']:+5.2f} | DD={r['percent_max_drawdown']*100:5.2f}% "
            f"| L/S={r['long_trades']}/{r['short_trades']} | Fund=${r['net_funding_pnl_usd']:+,.0f} | Cost=${r['total_execution_cost_usd']:,.0f}"
        )
    print('  1H Meta-Labeling Diagnostics:', json.dumps({k: v for k, v in diag_1h.items() if k != 'folds'}))

    # 4. Plot charts
    plot_curves(
        {
            '6-Pair L/S Perp MACD 12/26 (Vol+Funding)': eq_ls6_nostop,
            '6-Pair L/S Perp MACD 12/26 (Vol+2.8xATR)': eq_ls6_12,
            '2-Pair Long-Only Baseline': eq_base2,
            '6-Pair Long-Only (Vol+2.8xATR)': eq_lo6,
            'Buy & Hold BTC-USDT': INITIAL_CASH * (bench_btc_2y / bench_btc_2y.iloc[0]),
            'Buy & Hold 6-Pair EW': INITIAL_CASH * (bench_6_2y / bench_6_2y.iloc[0]),
        },
        title='OKX 6-Pair $5M Perpetual Swap Suite (2025–2026 | Real OKX Funding + Vol Target)',
        out_path=os.path.join(OUTPUT_DIR, 'okx_5m_perp_2y_comparison.png'),
    )

    oos_1h_close = h1_bundle['close'].reindex(eq_1h_ls.index)
    oos_1h_bench = build_ew_index(oos_1h_close)
    plot_curves(
        {
            '6-Pair 1H L/S Perp + Meta-Labeling': eq_1h_meta,
            '6-Pair 1H L/S Perp (Unfiltered)': eq_1h_ls,
            '6-Pair 1H Long-Only': eq_1h_lo,
            'Buy & Hold 6-Pair EW (60d)': INITIAL_CASH * (oos_1h_bench / oos_1h_bench.iloc[0]),
        },
        title='OKX 6-Pair 1H Perpetuals & Rolling Meta-Labeling ($5M | 60-Day Strict OOS)',
        out_path=os.path.join(OUTPUT_DIR, 'okx_5m_perp_1h_meta_comparison.png'),
    )

    # 5. Export structured tear sheet JSON
    tear = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'initial_capital_usd': INITIAL_CASH,
        'active_allocation_pct': ACTIVE_ALLOC_PCT,
        'reserve_yield_apy': RESERVE_YIELD_APY,
        'pairs': MULTI_PAIRS,
        'okx_live_l2_books5': live_books,
        'daily_2y_perp_suite': [r_base2, r_lo6, r_ls6_12, r_ls6_5, r_ls6_nostop],
        'bear_2026_365d_ls_perp': r_ls_bear,
        'intraday_1h_60d_oos_suite': [r_1h_lo, r_1h_ls, r_1h_meta],
        'intraday_1h_meta_diagnostics': diag_1h,
    }
    out_json = os.path.join(OUTPUT_DIR, 'okx_5m_perp_tear_sheet.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(tear, f, indent=2)
    print(f'\nSaved perp suite tear sheet & charts -> {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
