"""
L2 Depth-Aware Capacity & Square-Root Market Impact Simulator for `pypm`.

Extends `pypm.simulation.SimpleSimulator` with the institutional execution economics from
`vhomesai/imqbd-frontend/src/sim/fourthStateSim.js`:
  - Active trading sleeve (`active_allocation_pct`) + idle reserve sleeve earning
    `reserve_yield_apy` (default 4.25% APY)
  - Square-root L2 order-book market impact calibrated to live OKX `books5` top-5 depth:
        ref_depth = clamp(top5_depth_usd * 0.10, 15_000, 100_000)
        impact_bps = 0.45 * sqrt((order_notional / twap_slices) / ref_depth) * slippage_sensitivity
  - Live top-of-book half-spread + round-trip institutional fee tier (2.5 / 5.0 / 15.0 bps)
  - Full per-trade execution cost & impact telemetry
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from pypm import data_io, metrics
from pypm.portfolio import Position
from pypm.simulation import SimpleSimulator


def compute_sqrt_impact_bps(
    order_notional_usd: float,
    top5_depth_usd: float = 100_000.0,
    twap_slices: int = 1,
    slippage_sensitivity: float = 1.0,
) -> float:
    """Square-root L2 market impact model matching fourthStateSim.js."""
    if order_notional_usd <= 0:
        return 0.0
    ref_depth = (
        max(15_000.0, min(100_000.0, top5_depth_usd * 0.10))
        if top5_depth_usd > 0
        else 25_000.0
    )
    tranche_notional = order_notional_usd / max(1, twap_slices)
    depth_ratio = tranche_notional / ref_depth
    return 0.45 * math.sqrt(depth_ratio) * slippage_sensitivity


class L2CapacitySimulator(SimpleSimulator):
    """
    Capacity-aware portfolio simulator incorporating square-root L2 market impact,
    institutional fee tiers, live top-of-book spread, and reserve sleeve yield.
    """

    def __init__(
        self,
        initial_cash: float = 5_000_000.0,
        max_active_positions: int = 2,
        active_allocation_pct: float = 50.0,
        reserve_yield_apy: float = 4.25,
        round_trip_fee_bps: float = 2.5,
        spread_bps_by_symbol: Optional[Dict[str, float]] = None,
        top5_depth_by_symbol: Optional[Dict[str, float]] = None,
        twap_slices: int = 1,
        slippage_sensitivity: float = 1.0,
        benchmark: Optional[pd.Series] = None,
        benchmark_name: str = '50/50 BTC+ETH',
    ):
        self.total_initial_capital = float(initial_cash)
        self.active_allocation_pct = float(active_allocation_pct)
        self.reserve_yield_apy = float(reserve_yield_apy)
        self.round_trip_fee_bps = float(round_trip_fee_bps)
        self.spread_bps_by_symbol = spread_bps_by_symbol or {}
        self.top5_depth_by_symbol = top5_depth_by_symbol or {}
        self.twap_slices = max(1, int(twap_slices))
        self.slippage_sensitivity = float(slippage_sensitivity)

        active_cash = self.total_initial_capital * (self.active_allocation_pct / 100.0)
        self.reserve_cash = self.total_initial_capital - active_cash
        self.initial_reserve_cash = self.reserve_cash
        self.total_reserve_yield_usd = 0.0
        self.reserve_history: Dict[pd.Timestamp, float] = {}

        super().__init__(
            initial_cash=active_cash,
            max_active_positions=max_active_positions,
            percent_slippage=0.0,
            trade_fee=0.0,
            benchmark=benchmark,
            benchmark_name=benchmark_name,
        )

        self.execution_log: List[Dict[str, float]] = []

    def _leg_cost_breakdown(self, symbol: str, notional_usd: float) -> Dict[str, float]:
        spread_bps = self.spread_bps_by_symbol.get(symbol, 0.05)
        depth_usd = self.top5_depth_by_symbol.get(symbol, 100_000.0)
        impact_bps = compute_sqrt_impact_bps(
            order_notional_usd=notional_usd,
            top5_depth_usd=depth_usd,
            twap_slices=self.twap_slices,
            slippage_sensitivity=self.slippage_sensitivity,
        )
        fee_bps_leg = self.round_trip_fee_bps / 2.0
        spread_bps_leg = spread_bps / 2.0
        total_bps_leg = fee_bps_leg + spread_bps_leg + impact_bps
        return {
            'fee_bps': fee_bps_leg,
            'spread_bps': spread_bps_leg,
            'impact_bps': impact_bps,
            'total_bps': total_bps_leg,
        }

    def buy_to_open(self, symbol, date, price):
        cash_to_spend = self.cash / self.free_position_slots
        if cash_to_spend <= 0:
            return
        costs = self._leg_cost_breakdown(symbol, cash_to_spend)
        slip_frac = costs['total_bps'] / 10_000.0
        purchase_price = price * (1.0 + slip_frac)
        shares = cash_to_spend / purchase_price

        self.cash -= cash_to_spend
        if self.cash < 0 and abs(self.cash) < 1e-6:
            self.cash = 0.0
        assert self.cash >= 0, 'Spent cash you do not have.'
        self.portfolio_history.record_cash(date, self.cash + self.reserve_cash)

        assert symbol not in self.active_positions_by_symbol, 'Symbol already in portfolio.'
        position = Position(symbol, date, purchase_price, shares)
        self.active_positions_by_symbol[symbol] = position

        self.execution_log.append(
            {
                'date': str(date),
                'symbol': symbol,
                'side': 'BUY',
                'notional_usd': float(cash_to_spend),
                'fee_bps': costs['fee_bps'],
                'spread_bps': costs['spread_bps'],
                'impact_bps': costs['impact_bps'],
                'total_bps': costs['total_bps'],
                'cost_usd': float(cash_to_spend * slip_frac),
            }
        )

    def sell_to_close(self, symbol, date, price):
        position = self.active_positions_by_symbol[symbol]
        gross_value = position.shares * price
        costs = self._leg_cost_breakdown(symbol, gross_value)
        slip_frac = costs['total_bps'] / 10_000.0

        position.exit(date, price)
        sale_value = position.last_value * (1.0 - slip_frac)
        self.cash += sale_value
        self.portfolio_history.record_cash(date, self.cash + self.reserve_cash)

        self.portfolio_history.add_to_history(position)
        del self.active_positions_by_symbol[symbol]

        self.execution_log.append(
            {
                'date': str(date),
                'symbol': symbol,
                'side': 'SELL',
                'notional_usd': float(gross_value),
                'fee_bps': costs['fee_bps'],
                'spread_bps': costs['spread_bps'],
                'impact_bps': costs['impact_bps'],
                'total_bps': costs['total_bps'],
                'cost_usd': float(gross_value * slip_frac),
            }
        )

    def simulate(self, price: pd.DataFrame, signal: pd.DataFrame, preference: pd.DataFrame):
        self._assert_equal_columns(price, signal, preference)
        df = data_io.concatenate_metrics(
            {
                'price': price,
                'signal': signal,
                'pref': preference,
            }
        )
        all_symbols = sorted(set(price.columns.values))
        _idx = self.make_tuple_lookup(df.columns)
        _all_valid = self.make_all_valid_lookup(_idx)

        active_positions_by_symbol = self.active_positions_by_symbol
        max_active_positions = self.max_active_positions
        last_date = df.index[-1]
        prev_date: Optional[pd.Timestamp] = None

        for row in df.itertuples():
            date = row[0]

            # Accrue reserve sleeve yield proportionally to elapsed calendar time
            if prev_date is not None and self.reserve_cash > 0 and self.reserve_yield_apy > 0:
                dt_years = (date - prev_date).total_seconds() / (365.25 * 86400.0)
                if dt_years > 0:
                    accrued = self.reserve_cash * ((1.0 + self.reserve_yield_apy / 100.0) ** dt_years - 1.0)
                    self.reserve_cash += accrued
                    self.total_reserve_yield_usd += accrued
            prev_date = date

            symbols = [s for s in all_symbols if _all_valid(row, s)]

            # Sell active positions on sell signal
            to_exit = [s for s in self.active_symbols if row[_idx(s, 'signal')] == -1]
            for s in to_exit:
                self.sell_to_close(s, date, row[_idx(s, 'price')])

            if date == last_date:
                for s in self.active_symbols:
                    active_positions_by_symbol[s].record_price_update(date, row[_idx(s, 'price')])
                self.reserve_history[date] = self.reserve_cash
                self.portfolio_history.record_cash(date, self.cash + self.reserve_cash)
                continue

            to_buy = [
                s
                for s in symbols
                if row[_idx(s, 'signal')] == 1 and s not in active_positions_by_symbol
            ]
            to_buy.sort(key=lambda s: row[_idx(s, 'pref')], reverse=True)
            to_buy = to_buy[:max_active_positions]

            for s in to_buy:
                buy_price = row[_idx(s, 'price')]
                buy_pref = row[_idx(s, 'pref')]

                if self.active_positions_count < max_active_positions:
                    self.buy_to_open(s, date, buy_price)
                    continue

                active_prefs = [(asym, row[_idx(asym, 'pref')]) for asym in self.active_symbols]
                min_sym, min_pref = min(active_prefs, key=lambda k: k[1])
                if min_pref < buy_pref:
                    self.sell_to_close(min_sym, date, row[_idx(min_sym, 'price')])
                    self.buy_to_open(s, date, buy_price)

            for s in self.active_symbols:
                active_positions_by_symbol[s].record_price_update(date, row[_idx(s, 'price')])

            self.reserve_history[date] = self.reserve_cash
            self.portfolio_history.record_cash(date, self.cash + self.reserve_cash)

        for s in self.active_symbols:
            self.sell_to_close(s, date, row[_idx(s, 'price')])
        self.portfolio_history.finish()

    def get_execution_summary(self) -> Dict[str, float]:
        if not self.execution_log:
            return {
                'legs': 0,
                'total_turnover_usd': 0.0,
                'avg_impact_bps': 0.0,
                'avg_total_cost_bps': 0.0,
                'total_execution_cost_usd': 0.0,
                'total_reserve_yield_usd': float(self.total_reserve_yield_usd),
            }
        log_df = pd.DataFrame(self.execution_log)
        return {
            'legs': int(len(log_df)),
            'total_turnover_usd': float(log_df['notional_usd'].sum()),
            'avg_impact_bps': float(log_df['impact_bps'].mean()),
            'avg_total_cost_bps': float(log_df['total_bps'].mean()),
            'total_execution_cost_usd': float(log_df['cost_usd'].sum()),
            'total_reserve_yield_usd': float(self.total_reserve_yield_usd),
        }
