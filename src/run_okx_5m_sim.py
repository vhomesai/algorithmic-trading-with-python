"""
$5,000,000 OKX Portfolio Simulation & Out-of-Sample ML Pipeline built on `pypm`.

Uses the exact OKX v5 zero-key instruments (`BTC-USDT`, `ETH-USDT`), capital ($5,000,000),
365-day default horizon, live L2 `books5` order-book telemetry, and institutional fee tiers
(2.5 bps / 5.0 bps / 15.0 bps) from `vhomesai/imqbd-frontend`.

Runs:
1. Live OKX L2 `books5` snapshot (mid price, spread bps, top-5 depth USD)
2. 4-year daily backtests (2023-2026) on $5,000,000 capital:
   - Bollinger Band Reversal
   - MACD Momentum
   - Custom Trend-Pullback + GridSearchOptimizer sweep
3. Fee-tier sensitivity stress test (VIP MM 2.5 bps, VIP Prime 5.0 bps, Institutional 15.0 bps)
4. Strictly Out-of-Sample Walk-Forward ML pipeline (CUSUM + Triple-Barrier + Uniqueness weights
   + RandomForest trained on 2023-2025, evaluated OOS on trailing 365 days)
5. Saves publication-grade comparison charts and a JSON tear sheet under `outputs/okx_5m/`.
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

from pypm import filters, indicators, labels, metrics, okx_data, optimization, signals, simulation, weights

INITIAL_CASH = 5_000_000.0
PAIRS = okx_data.OKX_DEFAULT_PAIRS  # ['BTC-USDT', 'ETH-USDT']
HORIZON_DAYS = 365
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'outputs',
    'okx_5m',
)

# Matching FEE_TIERS from imqbd-frontend/src/sim/fourthStateSim.js
FEE_TIERS = {
    'VIP_MM_2_5BPS': {'label': 'Co-Lo Maker/Taker (2.5 bps)', 'round_trip_bps': 2.5},
    'VIP_PRIME_5BPS': {'label': 'VIP Prime (5.0 bps)', 'round_trip_bps': 5.0},
    'INSTITUTIONAL_15BPS': {'label': 'Institutional Standard (15.0 bps)', 'round_trip_bps': 15.0},
}


def build_equal_weight_benchmark(prices: pd.DataFrame) -> pd.Series:
    """50/50 BTC-USDT + ETH-USDT buy-and-hold index starting at 100."""
    norm = prices / prices.iloc[0]
    return 100.0 * norm.mean(axis=1)


def bollinger_signals(
    prices: pd.DataFrame, bollinger_n: int = 20, sharpe_n: int = 60
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sig = prices.apply(signals.create_bollinger_band_signal, args=(bollinger_n,), axis=0)
    pref = prices.apply(metrics.calculate_rolling_sharpe_ratio, args=(sharpe_n,), axis=0)
    return sig, pref


def macd_signals(
    prices: pd.DataFrame, fast_n: int = 12, slow_n: int = 26, sharpe_n: int = 60
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sig = prices.apply(signals.create_macd_signal, args=(fast_n, slow_n), axis=0)
    pref = prices.apply(metrics.calculate_rolling_sharpe_ratio, args=(sharpe_n,), axis=0)
    return sig, pref


def trend_pullback_signals(
    prices: pd.DataFrame, trend_n: int = 50, band_n: int = 20, momentum_n: int = 60
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    def _sig(s: pd.Series) -> pd.Series:
        sma = indicators.calculate_simple_moving_average(s, trend_n)
        bands = indicators.calculate_bollinger_bands(s, band_n)
        buy = (s > sma) & (s < bands['lower'])
        sell = (s > bands['upper']) | (s < sma)
        return (1 * buy - 1 * sell).astype(float)

    def _pref(s: pd.Series) -> pd.Series:
        log_ret = metrics.calculate_log_return_series(s)
        mom = np.log(s / s.shift(momentum_n))
        vol = log_ret.rolling(momentum_n).std() * np.sqrt(momentum_n)
        return mom / vol.replace(0, np.nan)

    return prices.apply(_sig, axis=0), prices.apply(_pref, axis=0)


def run_sim(
    prices: pd.DataFrame,
    sig: pd.DataFrame,
    pref: pd.DataFrame,
    benchmark: pd.Series,
    benchmark_name: str,
    round_trip_bps: float = 2.5,
    live_spread_bps: float = 0.04,
    initial_cash: float = INITIAL_CASH,
    max_active_positions: int = 2,
) -> simulation.SimpleSimulator:
    # Each leg pays half the round-trip fee + half the live L2 spread
    per_side_slippage = ((round_trip_bps + live_spread_bps) / 2.0) / 10_000.0
    sim = simulation.SimpleSimulator(
        initial_cash=initial_cash,
        max_active_positions=max_active_positions,
        percent_slippage=per_side_slippage,
        trade_fee=0.0,
        benchmark=benchmark,
        benchmark_name=benchmark_name,
    )
    sim.simulate(prices, sig, pref)
    return sim


def extract_metrics(name: str, sim: simulation.SimpleSimulator) -> Dict[str, float]:
    h = sim.portfolio_history
    eq = h.equity_series
    mdd = metrics.calculate_max_drawdown_with_metadata(eq, method='percent')
    try:
        sortino = float(metrics.calculate_sortino_ratio(eq))
    except Exception:
        sortino = float('nan')
    return {
        'strategy': name,
        'final_equity': float(h.final_equity),
        'net_profit_usd': float(h.final_equity - sim.initial_cash),
        'percent_return': float(h.percent_return),
        'cagr': float(h.cagr),
        'benchmark_return': float(h.spy_percent_return),
        'benchmark_cagr': float(h.spy_cagr),
        'excess_cagr': float(h.excess_cagr),
        'volatility': float(h.volatility),
        'sharpe_ratio': float(h.sharpe_ratio),
        'sortino_ratio': sortino,
        'dollar_max_drawdown': float(h.dollar_max_drawdown),
        'percent_max_drawdown': float(h.percent_max_drawdown),
        'mdd_peak': str(mdd['peak_date'].date()),
        'mdd_trough': str(mdd['trough_date'].date()),
        'number_of_trades': int(h.number_of_trades),
        'avg_active_trades': float(h.average_active_trades),
    }


def compute_crypto_ml_features(price_series: pd.Series, quote_vol_series: pd.Series) -> pd.DataFrame:
    """Feature set mirroring `pypm.ml_model.features` using OKX USD quote volume as activity stream."""
    log_price = np.log(price_series)
    log_vol = np.log(quote_vol_series.replace(0, np.nan))
    log_price_ma = indicators.calculate_simple_moving_average(log_price, 5)
    log_vol_ma = indicators.calculate_simple_moving_average(log_vol, 5)
    log_ret = metrics.calculate_log_return_series(price_series)

    feats: Dict[str, pd.Series] = {}
    for w in [7, 14, 30, 60, 120]:
        feats[f'{w}d_return'] = filters.calculate_non_uniform_lagged_change(log_price_ma, w)
        feats[f'{w}d_vol_delta'] = filters.calculate_non_uniform_lagged_change(log_vol_ma, w)
        feats[f'{w}d_realized_vol'] = log_ret.rolling(w).std() * np.sqrt(365 / w)

    # Trend regime & Bollinger position
    sma50 = indicators.calculate_simple_moving_average(price_series, 50)
    bands20 = indicators.calculate_bollinger_bands(price_series, 20)
    feats['price_vs_sma50'] = (price_series / sma50) - 1.0
    band_width = (bands20['upper'] - bands20['lower']).replace(0, np.nan)
    feats['bb_zscore'] = (price_series - bands20['middle']) / (band_width / 4.0)
    return pd.DataFrame(feats)


def run_walk_forward_oos_ml(
    prices: pd.DataFrame,
    quote_vols: pd.DataFrame,
    oos_start: pd.Timestamp,
    benchmark: pd.Series,
    round_trip_bps: float,
    live_spread_bps: float,
) -> Tuple[simulation.SimpleSimulator, Dict]:
    """
    Train RandomForest strictly on events whose triple-barrier spans end BEFORE `oos_start`
    (purged chronological split — zero lookahead leakage), then trade strictly OOS on `>= oos_start`.
    """
    horizon_days_tb = 21
    train_frames = []
    oos_signal_by_sym: Dict[str, pd.Series] = {}
    oos_pref_by_sym: Dict[str, pd.Series] = {}

    per_sym_features: Dict[str, pd.DataFrame] = {}
    per_sym_events: Dict[str, pd.DatetimeIndex] = {}

    for sym in prices.columns:
        p = prices[sym].dropna()
        v = quote_vols[sym].dropna()
        log_ret = metrics.calculate_log_return_series(p).dropna()

        # Symmetric CUSUM filter on daily log returns (triggers on cumulative ~4% moves)
        ev_idx = filters.calculate_cusum_events(log_ret, filter_threshold=0.04)
        feats_df = compute_crypto_ml_features(p, v)
        per_sym_features[sym] = feats_df
        per_sym_events[sym] = ev_idx

        # Strictly purge training events so label span finishes before oos_start
        train_cutoff = oos_start - pd.Timedelta(days=horizon_days_tb + 1)
        train_ev = ev_idx[ev_idx <= train_cutoff]
        if len(train_ev) == 0:
            continue

        ev_labels, ev_spans = labels.compute_triple_barrier_labels(
            p,
            train_ev,
            time_delta_days=horizon_days_tb,
            upper_z=1.5,
            lower_z=-1.5,
            upper_label=1,
            lower_label=-1,
        )
        w = weights.calculate_uniqueness(ev_spans, p.index)

        df_sym = pd.concat(
            [
                feats_df.loc[train_ev],
                w.rename('weights'),
                ev_labels.rename('y'),
            ],
            axis=1,
        ).dropna()
        train_frames.append(df_sym)

    train_df = pd.concat(train_frames, axis=0).sort_index()
    feature_cols = [c for c in train_df.columns if c not in ('y', 'weights')]
    X_train = train_df[feature_cols]
    y_train = train_df['y'].astype(int)
    w_train = train_df['weights'].astype(float)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train, sample_weight=w_train)

    # Evaluate OOS event accuracy + build OOS signal & probability preference matrices
    oos_prices = prices[prices.index >= oos_start]
    oos_eval_rows = []

    for sym in prices.columns:
        p_full = prices[sym].dropna()
        p_oos = oos_prices[sym].dropna()
        feats_df = per_sym_features[sym]
        ev_oos = per_sym_events[sym]
        ev_oos = ev_oos[ev_oos >= oos_start]

        sig_s = pd.Series(0.0, index=p_oos.index)
        pref_s = pd.Series(0.5, index=p_oos.index)

        if len(ev_oos) > 0:
            X_oos = feats_df.loc[ev_oos, feature_cols].dropna()
            if not X_oos.empty:
                preds = clf.predict(X_oos)
                probs = clf.predict_proba(X_oos)
                classes = list(clf.classes_)
                buy_idx = classes.index(1) if 1 in classes else None
                buy_prob = probs[:, buy_idx] if buy_idx is not None else np.full(len(preds), 0.5)

                sig_s.loc[X_oos.index] = preds.astype(float)
                pref_s.loc[X_oos.index] = buy_prob
                pref_s = pref_s.ffill()

                # Compute true OOS triple-barrier labels for honest OOS accuracy reporting
                eval_cutoff = p_full.index.max() - pd.Timedelta(days=horizon_days_tb)
                eval_ev = X_oos.index[X_oos.index <= eval_cutoff]
                if len(eval_ev) > 0:
                    y_true, _ = labels.compute_triple_barrier_labels(
                        p_full,
                        eval_ev,
                        time_delta_days=horizon_days_tb,
                        upper_z=1.5,
                        lower_z=-1.5,
                        upper_label=1,
                        lower_label=-1,
                    )
                    y_pred = pd.Series(preds, index=X_oos.index).loc[eval_ev]
                    oos_eval_rows.append(pd.DataFrame({'y_true': y_true, 'y_pred': y_pred}))

        oos_signal_by_sym[sym] = sig_s
        oos_pref_by_sym[sym] = pref_s

    oos_sig_df = pd.DataFrame(oos_signal_by_sym).reindex(oos_prices.index).fillna(0.0)
    oos_pref_df = pd.DataFrame(oos_pref_by_sym).reindex(oos_prices.index).ffill().fillna(0.5)

    sim = run_sim(
        oos_prices,
        oos_sig_df,
        oos_pref_df,
        benchmark=benchmark,
        benchmark_name='50/50 BTC+ETH',
        round_trip_bps=round_trip_bps,
        live_spread_bps=live_spread_bps,
    )

    oos_eval = pd.concat(oos_eval_rows, axis=0) if oos_eval_rows else pd.DataFrame()
    oos_acc = float((oos_eval['y_true'] == oos_eval['y_pred']).mean()) if not oos_eval.empty else float('nan')
    oos_baseline = float(oos_eval['y_true'].value_counts(normalize=True).max()) if not oos_eval.empty else float('nan')
    top_feats = (
        pd.Series(clf.feature_importances_, index=feature_cols)
        .sort_values(ascending=False)
        .head(6)
        .to_dict()
    )

    diag = {
        'train_events': int(len(train_df)),
        'train_period': f'{train_df.index.min().date()} -> {train_df.index.max().date()}',
        'oos_period': f'{oos_prices.index.min().date()} -> {oos_prices.index.max().date()}',
        'oos_evaluated_events': int(len(oos_eval)),
        'oos_accuracy': oos_acc,
        'oos_baseline_accuracy': oos_baseline,
        'top_feature_importances': {k: round(float(v), 4) for k, v in top_feats.items()},
    }
    return sim, diag


def plot_comparison(
    curves: Dict[str, pd.Series],
    title: str,
    out_path: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={'height_ratios': [3, 1.3]}, sharex=True)
    colors = ['#2563eb', '#16a34a', '#d97706', '#9333ea', '#64748b', '#0f172a']

    for (label, eq), color in zip(curves.items(), colors):
        lw = 2.2 if 'Buy & Hold' not in label else 1.5
        ls = '--' if 'Buy & Hold' in label else '-'
        ax1.plot(eq.index, eq.values / 1e6, label=label, linewidth=lw, linestyle=ls, color=color)
        dd = -100.0 * metrics.calculate_drawdown_series(eq, method='percent')
        ax2.plot(dd.index, dd.values, label=label, linewidth=1.4, linestyle=ls, color=color)

    ax1.axhline(INITIAL_CASH / 1e6, color='#94a3b8', linestyle=':', linewidth=1.0)
    ax1.set_title(title, fontsize=13, fontweight='bold')
    ax1.set_ylabel('Portfolio Equity ($ Millions)')
    ax1.yaxis.set_major_formatter(mtick.FormatStrFormatter('$%.2fM'))
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=9, framealpha=0.9)

    ax2.set_ylabel('Drawdown (%)')
    ax2.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f%%'))
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Live OKX L2 order-book telemetry (same feed as imqbd-frontend/src/api/okxPublic.js)
    live_books = {}
    for pair in PAIRS:
        live_books[pair] = okx_data.fetch_okx_order_book(pair, sz=5)
    avg_spread_bps = float(np.mean([b['spread_bps'] for b in live_books.values()]))

    print('=== LIVE OKX v5 L2 ORDER BOOK (ZERO-KEY) ===')
    for pair, snap in live_books.items():
        print(
            f"  {pair}: mid=${snap['mid_price']:,.2f} | "
            f"spread={snap['spread_bps']:.3f} bps | "
            f"top5_depth=${snap['top5_depth_usd']:,.0f}"
        )

    # 2. Load 4-year daily OKX OHLCV dataset
    prices = okx_data.load_okx_matrix(PAIRS, attr='close').dropna()
    quote_vols = okx_data.load_okx_matrix(PAIRS, attr='quote_volume').reindex(prices.index)
    eq_bench = build_equal_weight_benchmark(prices)
    btc_bench = prices['BTC-USDT']
    print(f"\nLoaded OKX candles: {len(prices)} days ({prices.index.min().date()} -> {prices.index.max().date()})")

    # 3. Full 4-year $5M strategy comparison (VIP MM 2.5 bps + live spread)
    default_fee_bps = FEE_TIERS['VIP_MM_2_5BPS']['round_trip_bps']
    sim_bb_4y = run_sim(prices, *bollinger_signals(prices, 20, 60), eq_bench, '50/50 BTC+ETH', default_fee_bps, avg_spread_bps)
    sim_macd_4y = run_sim(prices, *macd_signals(prices, 12, 26, 60), eq_bench, '50/50 BTC+ETH', default_fee_bps, avg_spread_bps)
    sim_tp_4y = run_sim(prices, *trend_pullback_signals(prices, 50, 20, 60), eq_bench, '50/50 BTC+ETH', default_fee_bps, avg_spread_bps)

    # Grid search on MACD Momentum over 4-year data
    def _macd_grid_fn(fast_n: int, slow_n: int) -> Dict[str, float]:
        s = run_sim(prices, *macd_signals(prices, fast_n, slow_n, 60), eq_bench, '50/50 BTC+ETH', default_fee_bps, avg_spread_bps)
        return s.portfolio_history.get_performance_metric_data()

    opt = optimization.GridSearchOptimizer(_macd_grid_fn)
    opt.optimize(fast_n=[5, 8, 12, 16], slow_n=[21, 26, 34, 50])
    best_row = opt.get_best('sharpe_ratio').dropna().iloc[0]
    best_fast_n, best_slow_n = int(best_row['fast_n']), int(best_row['slow_n'])
    sim_macd_opt_4y = run_sim(prices, *macd_signals(prices, best_fast_n, best_slow_n, 60), eq_bench, '50/50 BTC+ETH', default_fee_bps, avg_spread_bps)

    # 4. Trailing 365-day horizon ($5M sim default horizon) including STRICT OOS Walk-Forward ML
    oos_start = prices.index.max() - pd.Timedelta(days=HORIZON_DAYS)
    prices_365 = prices[prices.index >= oos_start]
    eq_bench_365 = build_equal_weight_benchmark(prices_365)
    btc_bench_365 = prices_365['BTC-USDT']

    bb_sig_full, bb_pref_full = bollinger_signals(prices, 20, 60)
    sim_bb_365 = run_sim(prices_365, bb_sig_full.reindex(prices_365.index), bb_pref_full.reindex(prices_365.index), eq_bench_365, '50/50 BTC+ETH', default_fee_bps, avg_spread_bps)
    macd_sig_full, macd_pref_full = macd_signals(prices, 12, 26, 60)
    sim_macd_365 = run_sim(prices_365, macd_sig_full.reindex(prices_365.index), macd_pref_full.reindex(prices_365.index), eq_bench_365, '50/50 BTC+ETH', default_fee_bps, avg_spread_bps)
    macd_opt_sig_full, macd_opt_pref_full = macd_signals(prices, best_fast_n, best_slow_n, 60)
    sim_macd_opt_365 = run_sim(prices_365, macd_opt_sig_full.reindex(prices_365.index), macd_opt_pref_full.reindex(prices_365.index), eq_bench_365, '50/50 BTC+ETH', default_fee_bps, avg_spread_bps)

    sim_ml_oos_365, ml_diag = run_walk_forward_oos_ml(
        prices, quote_vols, oos_start, eq_bench_365, default_fee_bps, avg_spread_bps
    )

    # 5. Fee-tier sensitivity on MACD Momentum (12/26) across 2.5 / 5.0 / 15.0 bps
    fee_stress = []
    for tier_id, tier in FEE_TIERS.items():
        s = run_sim(prices, *macd_signals(prices, 12, 26, 60), eq_bench, '50/50 BTC+ETH', tier['round_trip_bps'], avg_spread_bps)
        m = extract_metrics(tier['label'], s)
        m['tier_id'] = tier_id
        m['round_trip_bps'] = tier['round_trip_bps']
        fee_stress.append(m)

    # Collect summaries
    results_4y = [
        extract_metrics('Bollinger Reversal (20/60)', sim_bb_4y),
        extract_metrics('MACD Momentum (12/26)', sim_macd_4y),
        extract_metrics(f'MACD Momentum Opt ({best_fast_n}/{best_slow_n})', sim_macd_opt_4y),
        extract_metrics('Trend-Pullback (50/20)', sim_tp_4y),
    ]
    results_365 = [
        extract_metrics('Bollinger Reversal (365d)', sim_bb_365),
        extract_metrics('MACD Momentum (12/26, 365d)', sim_macd_365),
        extract_metrics(f'MACD Momentum Opt ({best_fast_n}/{best_slow_n}, 365d)', sim_macd_opt_365),
        extract_metrics('Walk-Forward OOS ML (365d)', sim_ml_oos_365),
    ]

    print('\n=== 4-YEAR OKX $5M BACKTEST (2023-2026 | VIP MM 2.5 bps + Live Spread) ===')
    df_4y = pd.DataFrame(results_4y)
    print(df_4y[['strategy', 'final_equity', 'percent_return', 'cagr', 'sharpe_ratio', 'percent_max_drawdown', 'number_of_trades']].to_string(index=False))
    btc_4y_eq = INITIAL_CASH * (btc_bench.iloc[-1] / btc_bench.iloc[0])
    ew_4y_eq = INITIAL_CASH * (eq_bench.iloc[-1] / eq_bench.iloc[0])
    print(f'  Benchmarks (4Y): BTC-USDT Buy & Hold = ${btc_4y_eq:,.2f} ({(btc_4y_eq/INITIAL_CASH - 1)*100:.2f}%) | 50/50 BTC+ETH = ${ew_4y_eq:,.2f} ({(ew_4y_eq/INITIAL_CASH - 1)*100:.2f}%)')

    print('\n=== TRAILING 365-DAY $5M HORIZON (INCLUDING STRICT OOS WALK-FORWARD ML) ===')
    df_365 = pd.DataFrame(results_365)
    print(df_365[['strategy', 'final_equity', 'percent_return', 'cagr', 'sharpe_ratio', 'percent_max_drawdown', 'number_of_trades']].to_string(index=False))
    btc_365_eq = INITIAL_CASH * (btc_bench_365.iloc[-1] / btc_bench_365.iloc[0])
    ew_365_eq = INITIAL_CASH * (eq_bench_365.iloc[-1] / eq_bench_365.iloc[0])
    print(f'  Benchmarks (365d): BTC-USDT Buy & Hold = ${btc_365_eq:,.2f} ({(btc_365_eq/INITIAL_CASH - 1)*100:.2f}%) | 50/50 BTC+ETH = ${ew_365_eq:,.2f} ({(ew_365_eq/INITIAL_CASH - 1)*100:.2f}%)')

    print('\n=== WALK-FORWARD OOS ML DIAGNOSTICS (ZERO LOOKAHEAD) ===')
    print(json.dumps(ml_diag, indent=2))

    print('\n=== FEE-TIER SENSITIVITY (4Y MACD 12/26) ===')
    print(pd.DataFrame(fee_stress)[['strategy', 'round_trip_bps', 'final_equity', 'cagr', 'sharpe_ratio', 'percent_max_drawdown']].to_string(index=False))

    # 6. Plot comparison charts
    plot_4y_path = os.path.join(OUTPUT_DIR, 'okx_5m_4y_comparison.png')
    plot_comparison(
        {
            'MACD Momentum (12/26)': sim_macd_4y.portfolio_history.equity_series,
            f'MACD Momentum Opt ({best_fast_n}/{best_slow_n})': sim_macd_opt_4y.portfolio_history.equity_series,
            'Bollinger Reversal (20/60)': sim_bb_4y.portfolio_history.equity_series,
            'Buy & Hold BTC-USDT': INITIAL_CASH * (btc_bench / btc_bench.iloc[0]),
            'Buy & Hold 50/50 BTC+ETH': INITIAL_CASH * (eq_bench / eq_bench.iloc[0]),
        },
        title='OKX BTC-USDT & ETH-USDT — $5,000,000 Portfolio Simulation (4 Years, VIP MM 2.5 bps)',
        out_path=plot_4y_path,
    )

    plot_365_path = os.path.join(OUTPUT_DIR, 'okx_5m_365d_oos_comparison.png')
    plot_comparison(
        {
            'MACD Momentum (12/26)': sim_macd_365.portfolio_history.equity_series,
            f'MACD Momentum Opt ({best_fast_n}/{best_slow_n})': sim_macd_opt_365.portfolio_history.equity_series,
            'Walk-Forward OOS ML (Purged RF)': sim_ml_oos_365.portfolio_history.equity_series,
            'Bollinger Reversal (20/60)': sim_bb_365.portfolio_history.equity_series,
            'Buy & Hold BTC-USDT': INITIAL_CASH * (btc_bench_365 / btc_bench_365.iloc[0]),
            'Buy & Hold 50/50 BTC+ETH': INITIAL_CASH * (eq_bench_365 / eq_bench_365.iloc[0]),
        },
        title='OKX BTC-USDT & ETH-USDT — $5,000,000 Trailing 365-Day Horizon (Strict OOS ML)',
        out_path=plot_365_path,
    )

    # 7. Export JSON tear sheet
    tear_sheet = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'initial_capital_usd': INITIAL_CASH,
        'instruments': PAIRS,
        'okx_live_l2_books5': live_books,
        'data_window': {'start': str(prices.index.min().date()), 'end': str(prices.index.max().date()), 'bars': int(len(prices))},
        'grid_search_best_macd': {'fast_n': best_fast_n, 'slow_n': best_slow_n},
        'results_4y': results_4y,
        'benchmarks_4y': {
            'btc_usdt_final_equity': float(btc_4y_eq),
            'btc_usdt_return': float(btc_4y_eq / INITIAL_CASH - 1),
            'ew_50_50_final_equity': float(ew_4y_eq),
            'ew_50_50_return': float(ew_4y_eq / INITIAL_CASH - 1),
        },
        'results_365d_oos': results_365,
        'benchmarks_365d': {
            'btc_usdt_final_equity': float(btc_365_eq),
            'btc_usdt_return': float(btc_365_eq / INITIAL_CASH - 1),
            'ew_50_50_final_equity': float(ew_365_eq),
            'ew_50_50_return': float(ew_365_eq / INITIAL_CASH - 1),
        },
        'walk_forward_ml_diagnostics': ml_diag,
        'fee_tier_sensitivity_4y': fee_stress,
    }
    tear_sheet_path = os.path.join(OUTPUT_DIR, 'okx_5m_tear_sheet.json')
    with open(tear_sheet_path, 'w', encoding='utf-8') as f:
        json.dump(tear_sheet, f, indent=2)

    print(f'\nSaved charts & tear sheet to: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
