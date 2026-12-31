"""
Advanced $5,000,000 OKX Simulation Suite:
1. L2 Depth-Aware Intraday Backtests (1H 90d & 15m 30d) using `L2CapacitySimulator`
   (matching `imqbd-frontend/src/sim/fourthStateSim.js`: 50% active / 50% reserve @ 4.25% APY,
   square-root L2 market impact, TWAP slicing comparison, and 2.5/5.0/15.0 bps fee stress tests).
2. Rolling Walk-Forward ML Retraining + López de Prado Meta-Labeling on MACD 12/26
   (strictly purged chronological folds — zero lookahead leakage).
3. Exports full tear sheet JSON + drop-in ES module (`pypmOkxRuns.js`) for `imqbd-frontend`.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from pypm import capacity_sim, filters, indicators, labels, metrics, okx_data, signals, weights

INITIAL_CASH = 5_000_000.0
PAIRS = okx_data.OKX_DEFAULT_PAIRS  # ['BTC-USDT', 'ETH-USDT']
RESERVE_YIELD_APY = 4.25
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'outputs',
    'okx_5m',
)

FEE_TIERS = [
    {'id': 'VIP_MM_2_5BPS', 'label': 'Co-Lo Maker/Taker (2.5 bps)', 'round_trip_bps': 2.5},
    {'id': 'VIP_PRIME_5BPS', 'label': 'VIP Prime (5.0 bps)', 'round_trip_bps': 5.0},
    {'id': 'INSTITUTIONAL_15BPS', 'label': 'Institutional Standard (15.0 bps)', 'round_trip_bps': 15.0},
]


def build_ew_benchmark(prices: pd.DataFrame) -> pd.Series:
    return 100.0 * (prices / prices.iloc[0]).mean(axis=1)


def macd_sig_pref(prices: pd.DataFrame, n1: int = 12, n2: int = 26, sharpe_n: int = 48):
    sig = prices.apply(signals.create_macd_signal, args=(n1, n2), axis=0)
    pref = prices.apply(metrics.calculate_rolling_sharpe_ratio, args=(sharpe_n,), axis=0)
    return sig, pref


def bollinger_sig_pref(prices: pd.DataFrame, n: int = 20, sharpe_n: int = 48):
    sig = prices.apply(signals.create_bollinger_band_signal, args=(n,), axis=0)
    pref = prices.apply(metrics.calculate_rolling_sharpe_ratio, args=(sharpe_n,), axis=0)
    return sig, pref


def downsample_series(series: pd.Series, max_points: int = 160) -> List[Dict]:
    if len(series) <= max_points:
        sampled = series
    else:
        idx = np.linspace(0, len(series) - 1, max_points).astype(int)
        sampled = series.iloc[idx]
    return [{'t': str(ts), 'v': round(float(val), 2)} for ts, val in sampled.items()]


def summarize_l2_sim(name: str, sim: capacity_sim.L2CapacitySimulator) -> Dict:
    h = sim.portfolio_history
    eq = h.equity_series
    dd_series = metrics.calculate_drawdown_series(eq, method='percent')
    exec_stats = sim.get_execution_summary()
    return {
        'strategy': name,
        'initial_capital_usd': float(sim.total_initial_capital),
        'active_allocation_pct': float(sim.active_allocation_pct),
        'twap_slices': int(sim.twap_slices),
        'round_trip_fee_bps': float(sim.round_trip_fee_bps),
        'final_equity': round(float(h.final_equity), 2),
        'net_profit_usd': round(float(h.final_equity - sim.total_initial_capital), 2),
        'percent_return': round(float(h.percent_return), 6),
        'cagr': round(float(h.cagr), 6),
        'benchmark_return': round(float(h.spy_percent_return), 6),
        'volatility': round(float(h.volatility), 6),
        'sharpe_ratio': round(float(h.sharpe_ratio), 4),
        'sortino_ratio': round(float(metrics.calculate_sortino_ratio(eq)), 4),
        'percent_max_drawdown': round(float(h.percent_max_drawdown), 6),
        'dollar_max_drawdown': round(float(h.dollar_max_drawdown), 2),
        'number_of_trades': int(h.number_of_trades),
        'execution': exec_stats,
        'equity_curve': downsample_series(eq, 140),
        'drawdown_curve': downsample_series(-100.0 * dd_series, 140),
    }


def compute_regime_features(price: pd.Series, qvol: pd.Series, bars_per_year: float = 365.0) -> pd.DataFrame:
    """Stationary multi-horizon return, volatility, trend, and volume-impulse features."""
    log_p = np.log(price)
    log_v = np.log(qvol.replace(0, np.nan))
    ret = metrics.calculate_log_return_series(price)
    feats: Dict[str, pd.Series] = {}

    for w in [5, 14, 30, 60]:
        feats[f'ret_{w}'] = log_p - log_p.shift(w)
        feats[f'vol_{w}'] = ret.rolling(w).std() * np.sqrt(bars_per_year)
        feats[f'vchg_{w}'] = log_v.rolling(5).mean() - log_v.rolling(w).mean()

    sma20 = indicators.calculate_simple_moving_average(price, 20)
    sma50 = indicators.calculate_simple_moving_average(price, 50)
    bands = indicators.calculate_bollinger_bands(price, 20)
    macd_val = indicators.calculate_macd_oscillator(price, 12, 26)

    feats['dist_sma20'] = (price / sma20) - 1.0
    feats['dist_sma50'] = (price / sma50) - 1.0
    feats['trend_slope'] = (sma20 / sma50) - 1.0
    feats['macd_norm'] = macd_val / price
    bw = (bands['upper'] - bands['lower']).replace(0, np.nan)
    feats['bb_z'] = (price - bands['middle']) / (bw / 4.0)
    return pd.DataFrame(feats)


def run_rolling_meta_labeling_daily(
    prices: pd.DataFrame,
    qvols: pd.DataFrame,
    spread_map: Dict[str, float],
    depth_map: Dict[str, float],
    oos_start: pd.Timestamp,
    retrain_days: int = 90,
    train_lookback_days: int = 420,
    tb_horizon_days: int = 14,
    prob_threshold: float = 0.50,
    active_allocation_pct: float = 50.0,
) -> Tuple[Dict, Dict, Dict]:
    """
    Compare on identical OOS period (`oos_start` -> end) with ZERO lookahead:
      A) Unfiltered MACD 12/26 (baseline primary signal)
      B) Rolling Walk-Forward Retrained Directional RF (quarterly re-fit on CUSUM events)
      C) Rolling Walk-Forward Meta-Labeled MACD 12/26 (quarterly re-fit binary RF filtering MACD buys)
    """
    feats_by_sym = {s: compute_regime_features(prices[s], qvols[s], 365.0) for s in prices.columns}
    macd_sig_all, macd_pref_all = macd_sig_pref(prices, 12, 26, 60)

    # Pre-compute MACD buy events and CUSUM events + their true triple-barrier outcomes
    macd_events_df_list = []
    cusum_events_df_list = []

    for sym in prices.columns:
        p = prices[sym].dropna()
        f = feats_by_sym[sym]
        log_ret = metrics.calculate_log_return_series(p).dropna()

        # 1) Primary MACD +1 buy dates -> binary meta-label (1 if hits +1.2 sigma before -1.2 sigma / 14d, or positive 14d return)
        buy_dates = macd_sig_all[sym][macd_sig_all[sym] == 1].index
        max_valid = p.index.max() - pd.Timedelta(days=tb_horizon_days)
        valid_buys = buy_dates[buy_dates <= max_valid]
        if len(valid_buys) > 0:
            tb_y, tb_end = labels.compute_triple_barrier_labels(
                p, valid_buys, time_delta_days=tb_horizon_days, upper_z=1.2, lower_z=-1.2
            )
            # Also check actual forward return at tb_end for vertical barrier ties
            fwd_pos = pd.Series(
                [1 if p.loc[min(end, p.index[-1])] > p.loc[start] else 0 for start, end in tb_end.items()],
                index=valid_buys,
            )
            y_meta = ((tb_y == 1) | ((tb_y == 0) & (fwd_pos == 1))).astype(int)
            w_meta = weights.calculate_uniqueness(tb_end, p.index)
            df_m = pd.concat([f.loc[valid_buys], w_meta.rename('weights'), y_meta.rename('y'), tb_end.rename('end_date')], axis=1)
            df_m['symbol'] = sym
            macd_events_df_list.append(df_m.dropna())

        # 2) Directional CUSUM events for rolling directional RF
        c_idx = filters.calculate_cusum_events(log_ret, filter_threshold=0.04)
        valid_c = c_idx[c_idx <= max_valid]
        if len(valid_c) > 0:
            c_y, c_end = labels.compute_triple_barrier_labels(
                p, valid_c, time_delta_days=tb_horizon_days, upper_z=1.4, lower_z=-1.4
            )
            w_c = weights.calculate_uniqueness(c_end, p.index)
            df_c = pd.concat([f.loc[valid_c], w_c.rename('weights'), c_y.rename('y'), c_end.rename('end_date')], axis=1)
            df_c['symbol'] = sym
            cusum_events_df_list.append(df_c.dropna())

    all_macd_ev = pd.concat(macd_events_df_list, axis=0).sort_index()
    all_cusum_ev = pd.concat(cusum_events_df_list, axis=0).sort_index()
    feature_cols = [c for c in feats_by_sym[prices.columns[0]].columns]

    oos_prices = prices[prices.index >= oos_start]
    oos_bench = build_ew_benchmark(oos_prices)

    # Build rolling quarterly folds across OOS window
    fold_starts = []
    cur = oos_start
    end_dt = prices.index.max()
    while cur < end_dt:
        fold_starts.append(cur)
        cur = cur + pd.Timedelta(days=retrain_days)

    meta_sig = macd_sig_all.reindex(oos_prices.index).copy()
    meta_pref = macd_pref_all.reindex(oos_prices.index).copy()
    rolling_rf_sig = pd.DataFrame(0.0, index=oos_prices.index, columns=prices.columns)
    rolling_rf_pref = pd.DataFrame(0.5, index=oos_prices.index, columns=prices.columns)

    meta_fold_logs = []
    rf_fold_logs = []
    total_macd_buys_oos = 0
    total_meta_kept_oos = 0
    meta_correct = 0
    meta_eval_n = 0
    rf_correct = 0
    rf_eval_n = 0

    for i, f_start in enumerate(fold_starts):
        f_end = fold_starts[i + 1] if i + 1 < len(fold_starts) else end_dt + pd.Timedelta(days=1)
        train_min = f_start - pd.Timedelta(days=train_lookback_days)

        # --- Model C: Rolling Meta-Labeling on MACD buys (strictly purged: end_date < f_start) ---
        tr_m = all_macd_ev[(all_macd_ev.index >= train_min) & (all_macd_ev['end_date'] < f_start)]
        if len(tr_m) >= 12 and tr_m['y'].nunique() >= 2:
            clf_m = RandomForestClassifier(
                n_estimators=150, max_depth=4, min_samples_leaf=3, random_state=42 + i, n_jobs=-1
            )
            clf_m.fit(tr_m[feature_cols], tr_m['y'].astype(int), sample_weight=tr_m['weights'].astype(float))
            classes_m = list(clf_m.classes_)
            pos_col = classes_m.index(1)

            fold_kept = 0
            fold_seen = 0
            for sym in prices.columns:
                mask = (meta_sig.index >= f_start) & (meta_sig.index < f_end) & (meta_sig[sym] == 1)
                buy_dt = meta_sig.index[mask]
                if len(buy_dt) == 0:
                    continue
                X_b = feats_by_sym[sym].loc[buy_dt, feature_cols].dropna()
                if X_b.empty:
                    continue
                probs = clf_m.predict_proba(X_b)[:, pos_col]
                for dt, prob in zip(X_b.index, probs):
                    fold_seen += 1
                    total_macd_buys_oos += 1
                    meta_pref.loc[dt, sym] = float(prob)
                    if prob < prob_threshold:
                        meta_sig.loc[dt, sym] = 0.0  # Filter out low-confidence MACD breakout
                    else:
                        fold_kept += 1
                        total_meta_kept_oos += 1
                    # Evaluate accuracy if ground truth exists
                    gt = all_macd_ev[(all_macd_ev.index == dt) & (all_macd_ev['symbol'] == sym)]
                    if not gt.empty:
                        meta_eval_n += 1
                        pred_cls = 1 if prob >= prob_threshold else 0
                        if pred_cls == int(gt['y'].iloc[0]):
                            meta_correct += 1
            meta_fold_logs.append(
                {
                    'fold': i + 1,
                    'window': f'{f_start.date()} -> {min(f_end, end_dt).date()}',
                    'train_n': int(len(tr_m)),
                    'macd_buys_seen': fold_seen,
                    'meta_buys_kept': fold_kept,
                }
            )

        # --- Model B: Rolling Directional RF on CUSUM events (strictly purged: end_date < f_start) ---
        tr_c = all_cusum_ev[(all_cusum_ev.index >= train_min) & (all_cusum_ev['end_date'] < f_start)]
        if len(tr_c) >= 30 and tr_c['y'].nunique() >= 2:
            clf_c = RandomForestClassifier(
                n_estimators=150, max_depth=5, min_samples_leaf=6, random_state=100 + i, n_jobs=-1
            )
            clf_c.fit(tr_c[feature_cols], tr_c['y'].astype(int), sample_weight=tr_c['weights'].astype(float))
            classes_c = list(clf_c.classes_)
            buy_idx = classes_c.index(1) if 1 in classes_c else None

            fold_ev_n = 0
            fold_ev_ok = 0
            for sym in prices.columns:
                p_sym = prices[sym].dropna()
                log_ret = metrics.calculate_log_return_series(p_sym).dropna()
                c_idx = filters.calculate_cusum_events(log_ret, filter_threshold=0.04)
                c_fold = c_idx[(c_idx >= f_start) & (c_idx < f_end)]
                if len(c_fold) == 0:
                    continue
                X_c = feats_by_sym[sym].loc[c_fold, feature_cols].dropna()
                if X_c.empty:
                    continue
                preds = clf_c.predict(X_c)
                probs = clf_c.predict_proba(X_c)
                bprob = probs[:, buy_idx] if buy_idx is not None else np.full(len(preds), 0.5)
                rolling_rf_sig.loc[X_c.index, sym] = preds.astype(float)
                rolling_rf_pref.loc[X_c.index, sym] = bprob

                for dt, pr in zip(X_c.index, preds):
                    gt = all_cusum_ev[(all_cusum_ev.index == dt) & (all_cusum_ev['symbol'] == sym)]
                    if not gt.empty:
                        fold_ev_n += 1
                        rf_eval_n += 1
                        if int(pr) == int(gt['y'].iloc[0]):
                            fold_ev_ok += 1
                            rf_correct += 1
            rf_fold_logs.append(
                {
                    'fold': i + 1,
                    'window': f'{f_start.date()} -> {min(f_end, end_dt).date()}',
                    'train_n': int(len(tr_c)),
                    'oos_events': fold_ev_n,
                    'fold_acc': round(fold_ev_ok / fold_ev_n, 4) if fold_ev_n > 0 else None,
                }
            )

    rolling_rf_pref = rolling_rf_pref.ffill().fillna(0.5)

    common_kwargs = dict(
        initial_cash=INITIAL_CASH,
        max_active_positions=2,
        active_allocation_pct=active_allocation_pct,
        reserve_yield_apy=RESERVE_YIELD_APY,
        round_trip_fee_bps=2.5,
        spread_bps_by_symbol=spread_map,
        top5_depth_by_symbol=depth_map,
        twap_slices=10,
        benchmark=oos_bench,
        benchmark_name='50/50 BTC+ETH',
    )

    sim_macd = capacity_sim.L2CapacitySimulator(**common_kwargs)
    sim_macd.simulate(oos_prices, macd_sig_all.reindex(oos_prices.index), macd_pref_all.reindex(oos_prices.index))

    sim_meta = capacity_sim.L2CapacitySimulator(**common_kwargs)
    sim_meta.simulate(oos_prices, meta_sig, meta_pref)

    sim_rf = capacity_sim.L2CapacitySimulator(**common_kwargs)
    sim_rf.simulate(oos_prices, rolling_rf_sig, rolling_rf_pref)

    diagnostics = {
        'oos_window': f'{oos_prices.index.min().date()} -> {oos_prices.index.max().date()}',
        'retrain_cadence_days': retrain_days,
        'num_quarterly_folds': len(fold_starts),
        'meta_labeling': {
            'primary_macd_buys': total_macd_buys_oos,
            'meta_filtered_buys_kept': total_meta_kept_oos,
            'filter_pass_rate': round(total_meta_kept_oos / max(1, total_macd_buys_oos), 4),
            'meta_oos_accuracy': round(meta_correct / max(1, meta_eval_n), 4),
            'folds': meta_fold_logs,
        },
        'rolling_directional_rf': {
            'oos_evaluated_events': rf_eval_n,
            'rolling_oos_accuracy': round(rf_correct / max(1, rf_eval_n), 4),
            'folds': rf_fold_logs,
        },
    }

    return (
        summarize_l2_sim('MACD 12/26 Primary (Unfiltered, 50% Active + Reserve)', sim_macd),
        summarize_l2_sim('MACD 12/26 + Rolling Meta-Labeling (50% Active + Reserve)', sim_meta),
        summarize_l2_sim('Rolling Quarterly Walk-Forward RF (50% Active + Reserve)', sim_rf),
        diagnostics,
        {
            'btc_bh': downsample_series(INITIAL_CASH * (oos_prices['BTC-USDT'] / oos_prices['BTC-USDT'].iloc[0]), 140),
            'ew_bh': downsample_series(INITIAL_CASH * (oos_bench / oos_bench.iloc[0]), 140),
            'btc_final_equity': round(float(INITIAL_CASH * (oos_prices['BTC-USDT'].iloc[-1] / oos_prices['BTC-USDT'].iloc[0])), 2),
            'ew_final_equity': round(float(INITIAL_CASH * (oos_bench.iloc[-1] / oos_bench.iloc[0])), 2),
        },
    )


def run_intraday_suite(
    bar: str,
    spread_map: Dict[str, float],
    depth_map: Dict[str, float],
) -> Dict:
    data_dir = os.path.join(okx_data.OKX_DATA_DIR, bar)
    prices = okx_data.load_okx_matrix(PAIRS, attr='close', data_dir=data_dir).dropna()
    bench = build_ew_benchmark(prices)

    # Compute signals once
    m12_sig, m12_pref = macd_sig_pref(prices, 12, 26, 48)
    m5_sig, m5_pref = macd_sig_pref(prices, 5, 34, 48)
    bb_sig, bb_pref = bollinger_sig_pref(prices, 20, 48)

    configs = [
        # (name, sig, pref, active_pct, fee_bps, twap_slices)
        ('MACD 12/26 — 50% Active + TWAP(10) @ 2.5bps', m12_sig, m12_pref, 50.0, 2.5, 10),
        ('MACD 12/26 — 50% Active + Single-Shot Sweep @ 2.5bps', m12_sig, m12_pref, 50.0, 2.5, 1),
        ('MACD 12/26 — 100% Active + TWAP(10) @ 2.5bps', m12_sig, m12_pref, 100.0, 2.5, 10),
        ('MACD 5/34 — 50% Active + TWAP(10) @ 2.5bps', m5_sig, m5_pref, 50.0, 2.5, 10),
        ('Bollinger 20 — 50% Active + TWAP(10) @ 2.5bps', bb_sig, bb_pref, 50.0, 2.5, 10),
    ]

    runs = []
    for name, sig, pref, alloc, fee_bps, twap in configs:
        sim = capacity_sim.L2CapacitySimulator(
            initial_cash=INITIAL_CASH,
            max_active_positions=2,
            active_allocation_pct=alloc,
            reserve_yield_apy=RESERVE_YIELD_APY,
            round_trip_fee_bps=fee_bps,
            spread_bps_by_symbol=spread_map,
            top5_depth_by_symbol=depth_map,
            twap_slices=twap,
            benchmark=bench,
            benchmark_name='50/50 BTC+ETH',
        )
        sim.simulate(prices, sig, pref)
        runs.append(summarize_l2_sim(name, sim))

    # Fee-tier stress test on intraday MACD 12/26 (50% Active, TWAP 10 vs Single-Shot)
    fee_stress = []
    for tier in FEE_TIERS:
        for twap, mode_label in [(10, 'TWAP-10'), (1, 'Single-Shot')]:
            sim = capacity_sim.L2CapacitySimulator(
                initial_cash=INITIAL_CASH,
                max_active_positions=2,
                active_allocation_pct=50.0,
                reserve_yield_apy=RESERVE_YIELD_APY,
                round_trip_fee_bps=tier['round_trip_bps'],
                spread_bps_by_symbol=spread_map,
                top5_depth_by_symbol=depth_map,
                twap_slices=twap,
                benchmark=bench,
                benchmark_name='50/50 BTC+ETH',
            )
            sim.simulate(prices, m12_sig, m12_pref)
            s = summarize_l2_sim(f"{tier['label']} [{mode_label}]", sim)
            fee_stress.append(
                {
                    'tier_id': tier['id'],
                    'label': tier['label'],
                    'mode': mode_label,
                    'round_trip_bps': tier['round_trip_bps'],
                    'final_equity': s['final_equity'],
                    'percent_return': s['percent_return'],
                    'sharpe_ratio': s['sharpe_ratio'],
                    'avg_impact_bps': round(s['execution']['avg_impact_bps'], 3),
                    'total_execution_cost_usd': round(s['execution']['total_execution_cost_usd'], 2),
                }
            )

    btc_eq = INITIAL_CASH * (prices['BTC-USDT'] / prices['BTC-USDT'].iloc[0])
    ew_eq = INITIAL_CASH * (bench / bench.iloc[0])

    return {
        'bar': bar,
        'bars_count': int(len(prices)),
        'window': f'{prices.index.min()} -> {prices.index.max()}',
        'runs': runs,
        'fee_impact_matrix': fee_stress,
        'benchmarks': {
            'btc_final_equity': round(float(btc_eq.iloc[-1]), 2),
            'btc_return': round(float(btc_eq.iloc[-1] / INITIAL_CASH - 1.0), 6),
            'ew_final_equity': round(float(ew_eq.iloc[-1]), 2),
            'ew_return': round(float(ew_eq.iloc[-1] / INITIAL_CASH - 1.0), 6),
            'btc_curve': downsample_series(btc_eq, 140),
            'ew_curve': downsample_series(ew_eq, 140),
        },
    }


def export_imqbd_frontend_module(payload: Dict, out_path: str) -> None:
    """Write a clean drop-in ES module compatible with `vhomesai/imqbd-frontend/src/data/`."""
    summary_export = {
        'generatedUtc': payload['generated_utc'],
        'initialCapitalUsd': payload['initial_capital_usd'],
        'activeAllocationPct': 50,
        'reserveYieldApy': RESERVE_YIELD_APY,
        'okxLiveL2Books5': payload['okx_live_l2_books5'],
        'intraday1H': {
            'window': payload['intraday_1H']['window'],
            'bars': payload['intraday_1H']['bars_count'],
            'benchmarks': {
                'btcReturn': payload['intraday_1H']['benchmarks']['btc_return'],
                'ewReturn': payload['intraday_1H']['benchmarks']['ew_return'],
            },
            'runs': [{k: v for k, v in r.items() if k not in ('equity_curve', 'drawdown_curve')} for r in payload['intraday_1H']['runs']],
            'feeImpactMatrix': payload['intraday_1H']['fee_impact_matrix'],
        },
        'intraday15m': {
            'window': payload['intraday_15m']['window'],
            'bars': payload['intraday_15m']['bars_count'],
            'benchmarks': {
                'btcReturn': payload['intraday_15m']['benchmarks']['btc_return'],
                'ewReturn': payload['intraday_15m']['benchmarks']['ew_return'],
            },
            'runs': [{k: v for k, v in r.items() if k not in ('equity_curve', 'drawdown_curve')} for r in payload['intraday_15m']['runs']],
        },
        'rollingWalkForwardOos2Y': {
            'diagnostics': payload['rolling_walk_forward_2y']['diagnostics'],
            'runs': [{k: v for k, v in r.items() if k not in ('equity_curve', 'drawdown_curve')} for r in payload['rolling_walk_forward_2y']['runs']],
        },
    }

    js = (
        "// Auto-generated by pypm (`src/run_okx_5m_advanced.py`) using live OKX v5 public feeds.\n"
        "// Drop-in companion to `imqbd-frontend/src/data/realAlgoRuns.js`.\n\n"
        f"export const PYPM_OKX_5M_SIMULATION = {json.dumps(summary_export, indent=2)}\n"
    )
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(js)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Live OKX L2 order-book depth & spreads
    live_books = {pair: okx_data.fetch_okx_order_book(pair, sz=5) for pair in PAIRS}
    spread_map = {pair: snap['spread_bps'] for pair, snap in live_books.items()}
    depth_map = {pair: snap['top5_depth_usd'] for pair, snap in live_books.items()}

    print('=== LIVE OKX v5 L2 BOOKS5 TELEMETRY ===')
    for pair, snap in live_books.items():
        print(f"  {pair}: mid=${snap['mid_price']:,.2f} | spread={snap['spread_bps']:.3f} bps | top5=${snap['top5_depth_usd']:,.0f}")

    # 2. L2 Depth-Aware Intraday Simulations (1H 90d & 15m 30d)
    print('\n=== RUNNING INTRADAY 1H (90D) L2 CAPACITY SIM ===')
    intraday_1h = run_intraday_suite('1H', spread_map, depth_map)
    for r in intraday_1h['runs']:
        print(
            f"  {r['strategy']:<54} | Eq=${r['final_equity']:>11,.0f} ({r['percent_return']*100:+6.2f}%) "
            f"| Sharpe={r['sharpe_ratio']:+5.2f} | MaxDD={r['percent_max_drawdown']*100:5.2f}% "
            f"| Impact={r['execution']['avg_impact_bps']:.2f}bps | Cost=${r['execution']['total_execution_cost_usd']:,.0f} "
            f"| Trades={r['number_of_trades']}"
        )
    print(f"  Benchmarks (1H 90d): BTC={intraday_1h['benchmarks']['btc_return']*100:+.2f}% | 50/50={intraday_1h['benchmarks']['ew_return']*100:+.2f}%")

    print('\n=== RUNNING INTRADAY 15m (30D) L2 CAPACITY SIM ===')
    intraday_15m = run_intraday_suite('15m', spread_map, depth_map)
    for r in intraday_15m['runs']:
        print(
            f"  {r['strategy']:<54} | Eq=${r['final_equity']:>11,.0f} ({r['percent_return']*100:+6.2f}%) "
            f"| Sharpe={r['sharpe_ratio']:+5.2f} | MaxDD={r['percent_max_drawdown']*100:5.2f}% "
            f"| Impact={r['execution']['avg_impact_bps']:.2f}bps | Cost=${r['execution']['total_execution_cost_usd']:,.0f} "
            f"| Trades={r['number_of_trades']}"
        )
    print(f"  Benchmarks (15m 30d): BTC={intraday_15m['benchmarks']['btc_return']*100:+.2f}% | 50/50={intraday_15m['benchmarks']['ew_return']*100:+.2f}%")

    # 3. Rolling Quarterly Walk-Forward Retraining + MACD Meta-Labeling (2-Year OOS: 2025-2026)
    print('\n=== RUNNING ROLLING QUARTERLY WALK-FORWARD & MACD META-LABELING (2-YEAR OOS: 2025-2026) ===')
    daily_prices = okx_data.load_okx_matrix(PAIRS, attr='close').dropna()
    daily_qvols = okx_data.load_okx_matrix(PAIRS, attr='quote_volume').reindex(daily_prices.index)
    oos_2y_start = pd.Timestamp('2025-01-01')
    macd_2y, meta_2y, rf_2y, diag_2y, bench_2y = run_rolling_meta_labeling_daily(
        daily_prices, daily_qvols, spread_map, depth_map, oos_start=oos_2y_start, retrain_days=90, prob_threshold=0.50
    )
    for r in [macd_2y, meta_2y, rf_2y]:
        print(
            f"  {r['strategy']:<58} | Eq=${r['final_equity']:>11,.0f} ({r['percent_return']*100:+6.2f}%) "
            f"| Sharpe={r['sharpe_ratio']:+5.2f} | MaxDD={r['percent_max_drawdown']*100:5.2f}% | Trades={r['number_of_trades']}"
        )
    print(f"  Benchmarks (2Y OOS): BTC=${bench_2y['btc_final_equity']:,.0f} | 50/50=${bench_2y['ew_final_equity']:,.0f}")
    print(
        f"  Meta-Labeling Filter: kept {diag_2y['meta_labeling']['meta_filtered_buys_kept']}/{diag_2y['meta_labeling']['primary_macd_buys']} "
        f"MACD buys (OOS acc={diag_2y['meta_labeling']['meta_oos_accuracy']*100:.1f}%) | "
        f"Rolling Directional RF OOS acc={diag_2y['rolling_directional_rf']['rolling_oos_accuracy']*100:.1f}% "
        f"over {diag_2y['rolling_directional_rf']['oos_evaluated_events']} events"
    )

    # Also run trailing 365-day OOS (2026 bear year) with 60-day rolling retraining
    print('\n=== RUNNING ROLLING 60-DAY WALK-FORWARD & MACD META-LABELING (365D BEAR OOS: 2026) ===')
    oos_1y_start = daily_prices.index.max() - pd.Timedelta(days=365)
    macd_1y, meta_1y, rf_1y, diag_1y, bench_1y = run_rolling_meta_labeling_daily(
        daily_prices, daily_qvols, spread_map, depth_map, oos_start=oos_1y_start, retrain_days=60, prob_threshold=0.50
    )
    for r in [macd_1y, meta_1y, rf_1y]:
        print(
            f"  {r['strategy']:<58} | Eq=${r['final_equity']:>11,.0f} ({r['percent_return']*100:+6.2f}%) "
            f"| Sharpe={r['sharpe_ratio']:+5.2f} | MaxDD={r['percent_max_drawdown']*100:5.2f}% | Trades={r['number_of_trades']}"
        )
    print(f"  Benchmarks (365d OOS): BTC=${bench_1y['btc_final_equity']:,.0f} | 50/50=${bench_1y['ew_final_equity']:,.0f}")
    print(
        f"  Meta-Labeling Filter: kept {diag_1y['meta_labeling']['meta_filtered_buys_kept']}/{diag_1y['meta_labeling']['primary_macd_buys']} "
        f"MACD buys (OOS acc={diag_1y['meta_labeling']['meta_oos_accuracy']*100:.1f}%) | "
        f"Rolling Directional RF OOS acc={diag_1y['rolling_directional_rf']['rolling_oos_accuracy']*100:.1f}% "
        f"over {diag_1y['rolling_directional_rf']['oos_evaluated_events']} events"
    )

    payload = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'initial_capital_usd': INITIAL_CASH,
        'active_allocation_pct': 50.0,
        'reserve_yield_apy': RESERVE_YIELD_APY,
        'instruments': PAIRS,
        'okx_live_l2_books5': live_books,
        'intraday_1H': intraday_1h,
        'intraday_15m': intraday_15m,
        'rolling_walk_forward_2y': {
            'runs': [macd_2y, meta_2y, rf_2y],
            'diagnostics': diag_2y,
            'benchmarks': bench_2y,
        },
        'rolling_walk_forward_365d': {
            'runs': [macd_1y, meta_1y, rf_1y],
            'diagnostics': diag_1y,
            'benchmarks': bench_1y,
        },
    }

    json_path = os.path.join(OUTPUT_DIR, 'okx_5m_advanced_tear_sheet.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)

    js_path = os.path.join(OUTPUT_DIR, 'pypmOkxRuns.js')
    export_imqbd_frontend_module(payload, js_path)
    print(f'\nExported JSON tear sheet -> {json_path}')
    print(f'Exported imqbd-frontend ES module -> {js_path}')


if __name__ == '__main__':
    main()
