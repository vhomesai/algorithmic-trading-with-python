"""
Adaptable strategy template built on top of `pypm`.

Demonstrates how to plug custom indicators, ternary signals (-1, 0, +1),
preference rankings, and custom CSV datasets into `SimpleSimulator` and
`GridSearchOptimizer`, with headless chart export and full risk metrics.

Examples:
    # Run built-in Bollinger reversal strategy on the bundled 100-stock dataset
    python src/custom_strategy_template.py --strategy bollinger

    # Run MACD momentum strategy
    python src/custom_strategy_template.py --strategy macd

    # Run custom dual-filter strategy (trend + mean-reversion + risk-adjusted preference)
    python src/custom_strategy_template.py --strategy custom

    # Run a quick grid search over the custom strategy's parameters
    python src/custom_strategy_template.py --strategy custom --optimize

    # Run on your own folder of `<TICKER>.csv` files (columns: date, close, ...)
    python src/custom_strategy_template.py --strategy custom --data-dir /path/to/csvs
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pypm import data_io, indicators, metrics, optimization, signals, simulation


def load_price_matrix(
    data_dir: Optional[str] = None,
    symbols: Optional[List[str]] = None,
    price_col: str = 'close',
) -> pd.DataFrame:
    """Load a date-indexed DataFrame of close prices from bundled or custom CSVs."""
    target_dir = data_dir or data_io.EOD_DATA_DIR
    if symbols is None:
        symbols = sorted(
            f.removesuffix('.csv')
            for f in os.listdir(target_dir)
            if f.endswith('.csv')
        )
    if not symbols:
        raise ValueError(f'No .csv files found in {target_dir}')

    frames = []
    for sym in symbols:
        path = os.path.join(target_dir, f'{sym}.csv')
        df = pd.read_csv(path, parse_dates=['date'], index_col='date')
        frames.append(df[[price_col]].rename(columns={price_col: sym}))

    return pd.concat(frames, axis=1, sort=True)


# ---------------------------------------------------------------------------
# Strategy definitions (return `(signal_df, preference_df)` aligned to `prices`)
# ---------------------------------------------------------------------------

def bollinger_strategy(
    prices: pd.DataFrame,
    bollinger_n: int = 20,
    sharpe_n: int = 100,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Book baseline: Bollinger Band mean-reversion + rolling Sharpe preference."""
    signal = prices.apply(signals.create_bollinger_band_signal, args=(bollinger_n,), axis=0)
    preference = prices.apply(metrics.calculate_rolling_sharpe_ratio, args=(sharpe_n,), axis=0)
    return signal, preference


def macd_strategy(
    prices: pd.DataFrame,
    fast_n: int = 12,
    slow_n: int = 26,
    sharpe_n: int = 60,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Momentum crossover: MACD zero-cross signals + rolling Sharpe preference."""
    signal = prices.apply(signals.create_macd_signal, args=(fast_n, slow_n), axis=0)
    preference = prices.apply(metrics.calculate_rolling_sharpe_ratio, args=(sharpe_n,), axis=0)
    return signal, preference


def custom_trend_pullback_strategy(
    prices: pd.DataFrame,
    trend_n: int = 100,
    band_n: int = 20,
    momentum_n: int = 60,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Adaptable custom strategy example:
    - Entry (+1): Pullback below lower Bollinger Band WHILE in a longer-term uptrend
      (price above `trend_n`-day SMA), avoiding falling knives.
    - Exit (-1): Price closes above upper Bollinger Band OR drops below `trend_n`-day SMA.
    - Preference: Risk-adjusted momentum (`momentum_n`-day return / rolling volatility).

    Edit this function to test your own entry/exit rules and ranking logic.
    """
    def _signal_for_series(series: pd.Series) -> pd.Series:
        trend_sma = indicators.calculate_simple_moving_average(series, trend_n)
        bands = indicators.calculate_bollinger_bands(series, band_n)
        in_uptrend = series > trend_sma

        buy = in_uptrend & (series < bands['lower'])
        sell = (series > bands['upper']) | (series < trend_sma)
        return (1 * buy - 1 * sell).astype(float)

    def _preference_for_series(series: pd.Series) -> pd.Series:
        log_ret = metrics.calculate_log_return_series(series)
        rolling_mom = np.log(series / series.shift(momentum_n))
        rolling_vol = log_ret.rolling(momentum_n).std() * np.sqrt(momentum_n)
        return (rolling_mom / rolling_vol.replace(0, np.nan))

    signal = prices.apply(_signal_for_series, axis=0)
    preference = prices.apply(_preference_for_series, axis=0)
    return signal, preference


def run_backtest(
    prices: pd.DataFrame,
    strategy: str = 'custom',
    initial_cash: float = 10_000.0,
    max_active_positions: int = 5,
    percent_slippage: float = 0.0005,
    trade_fee: float = 1.0,
    strategy_kwargs: Optional[Dict] = None,
) -> simulation.SimpleSimulator:
    """Execute a single backtest and return the finished SimpleSimulator."""
    kwargs = strategy_kwargs or {}
    if strategy == 'bollinger':
        signal, preference = bollinger_strategy(prices, **kwargs)
    elif strategy == 'macd':
        signal, preference = macd_strategy(prices, **kwargs)
    elif strategy == 'custom':
        signal, preference = custom_trend_pullback_strategy(prices, **kwargs)
    else:
        raise ValueError(f'Unknown strategy: {strategy}')

    sim = simulation.SimpleSimulator(
        initial_cash=initial_cash,
        max_active_positions=max_active_positions,
        percent_slippage=percent_slippage,
        trade_fee=trade_fee,
    )
    sim.simulate(prices, signal, preference)
    return sim


def summarize_extended_metrics(sim: simulation.SimpleSimulator) -> Dict[str, float]:
    """Combine PortfolioHistory metrics with Sortino, Calmar, Pure Profit Score, and MDD dates."""
    hist = sim.portfolio_history
    equity = hist.equity_series
    mdd_meta = metrics.calculate_max_drawdown_with_metadata(equity, method='percent')

    summary = hist.get_performance_metric_data()
    summary['sortino_ratio'] = metrics.calculate_sortino_ratio(equity)
    summary['calmar_ratio_3y'] = metrics.calculate_calmar_ratio(equity, years_past=3)
    summary['pure_profit_score'] = metrics.calculate_pure_profit_score(equity)
    summary['mdd_peak_date'] = str(mdd_meta['peak_date'].date())
    summary['mdd_trough_date'] = str(mdd_meta['trough_date'].date())
    return summary


def save_plots(sim: simulation.SimpleSimulator, output_dir: str, prefix: str) -> List[str]:
    """Save equity/cash/portfolio and SPY comparison plots to disk."""
    os.makedirs(output_dir, exist_ok=True)
    saved = []

    fig1 = sim.portfolio_history.plot(show=False)
    p1 = os.path.join(output_dir, f'{prefix}_portfolio.png')
    fig1.savefig(p1, dpi=150, bbox_inches='tight')
    plt.close(fig1)
    saved.append(p1)

    fig2 = sim.portfolio_history.plot_benchmark_comparison(show=False)
    p2 = os.path.join(output_dir, f'{prefix}_vs_spy.png')
    fig2.savefig(p2, dpi=150, bbox_inches='tight')
    plt.close(fig2)
    saved.append(p2)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description='Run or optimize a pypm trading strategy.')
    parser.add_argument(
        '--strategy',
        choices=['bollinger', 'macd', 'custom'],
        default='custom',
        help='Strategy preset to run.',
    )
    parser.add_argument('--data-dir', type=str, default=None, help='Optional custom CSV directory.')
    parser.add_argument('--cash', type=float, default=10_000.0, help='Initial cash.')
    parser.add_argument('--max-positions', type=int, default=5, help='Max concurrent holdings.')
    parser.add_argument('--optimize', action='store_true', help='Run a small GridSearchOptimizer sweep.')
    parser.add_argument('--plot-dir', type=str, default='outputs', help='Directory to save PNG plots.')
    args = parser.parse_args()

    prices = load_price_matrix(data_dir=args.data_dir)
    print(f'Loaded {prices.shape[1]} symbols ({prices.index.min().date()} to {prices.index.max().date()})')

    if args.optimize and args.strategy == 'custom':
        def _sim(trend_n: int, band_n: int, momentum_n: int):
            sim = run_backtest(
                prices,
                strategy='custom',
                initial_cash=args.cash,
                max_active_positions=args.max_positions,
                strategy_kwargs={'trend_n': trend_n, 'band_n': band_n, 'momentum_n': momentum_n},
            )
            return sim.portfolio_history.get_performance_metric_data()

        opt = optimization.GridSearchOptimizer(_sim)
        opt.optimize(trend_n=[50, 100, 150], band_n=[15, 20], momentum_n=[60])
        print('\nTop configurations by Sharpe Ratio:')
        print(opt.get_best('sharpe_ratio').head(5).to_string(index=False))
        return

    sim = run_backtest(
        prices,
        strategy=args.strategy,
        initial_cash=args.cash,
        max_active_positions=args.max_positions,
    )
    sim.print_initial_parameters()
    sim.portfolio_history.print_summary()

    ext = summarize_extended_metrics(sim)
    print(f"Sortino Ratio:       {ext['sortino_ratio']:.2f}")
    print(f"Calmar Ratio (3y):   {ext['calmar_ratio_3y']:.2f}")
    print(f"Pure Profit Score:   {ext['pure_profit_score']:.4f}")
    print(f"Max Drawdown Window: {ext['mdd_peak_date']} -> {ext['mdd_trough_date']}")

    saved = save_plots(sim, args.plot_dir, args.strategy)
    print('Saved plots:', ', '.join(saved))


if __name__ == '__main__':
    main()
