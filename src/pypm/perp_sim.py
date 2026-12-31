"""
Long/Short Perpetual Swap Portfolio Simulator with:
  - Inverse-volatility position sizing (`target_annual_vol`, `max_gross_leverage`)
  - ATR trailing stop-losses for both longs and shorts
  - Real OKX 8-hour perpetual swap funding-rate accrual
  - Exact `fourthStateSim.js` square-root L2 market impact, TWAP slicing, fee tiers,
    and reserve sleeve yield (default 4.25% APY)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from pypm import capacity_sim, metrics


def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """Average True Range (ATR) over `n` bars."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n).mean()


@dataclass
class PerpPosition:
    symbol: str
    side: int  # +1 for long, -1 for short
    entry_date: pd.Timestamp
    entry_price: float
    qty: float
    entry_notional: float
    extreme_price: float
    atr_at_entry: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: str = ''
    funding_pnl_usd: float = 0.0
    fees_and_impact_usd: float = 0.0

    def unrealized_pnl(self, mark_price: float) -> float:
        return self.side * self.qty * (mark_price - self.entry_price)

    def net_pnl(self) -> float:
        assert self.exit_price is not None
        gross = self.side * self.qty * (self.exit_price - self.entry_price)
        return gross + self.funding_pnl_usd - self.fees_and_impact_usd


class PerpPortfolioSimulator:
    """
    Multi-asset Long/Short Perpetual Swap simulator with volatility-targeted sizing,
    ATR trailing stops, real OKX funding rates, L2 square-root market impact, and
    reserve sleeve yield.
    """

    def __init__(
        self,
        initial_cash: float = 5_000_000.0,
        max_active_positions: int = 4,
        active_allocation_pct: float = 50.0,
        reserve_yield_apy: float = 4.25,
        allow_shorts: bool = True,
        use_vol_targeting: bool = True,
        target_annual_vol: float = 0.25,
        max_gross_leverage: float = 1.0,
        max_single_weight: float = 0.40,
        atr_stop_mult: Optional[float] = 2.8,
        round_trip_fee_bps: float = 2.5,
        spread_bps_by_symbol: Optional[Dict[str, float]] = None,
        top5_depth_by_symbol: Optional[Dict[str, float]] = None,
        twap_slices: int = 10,
        slippage_sensitivity: float = 1.0,
    ):
        self.initial_cash = float(initial_cash)
        self.max_active_positions = int(max_active_positions)
        self.active_allocation_pct = float(active_allocation_pct)
        self.reserve_yield_apy = float(reserve_yield_apy)
        self.allow_shorts = bool(allow_shorts)
        self.use_vol_targeting = bool(use_vol_targeting)
        self.target_annual_vol = float(target_annual_vol)
        self.max_gross_leverage = float(max_gross_leverage)
        self.max_single_weight = float(max_single_weight)
        self.atr_stop_mult = atr_stop_mult
        self.round_trip_fee_bps = float(round_trip_fee_bps)
        self.spread_bps_by_symbol = spread_bps_by_symbol or {}
        self.top5_depth_by_symbol = top5_depth_by_symbol or {}
        self.twap_slices = max(1, int(twap_slices))
        self.slippage_sensitivity = float(slippage_sensitivity)

        self.active_collateral = self.initial_cash * (self.active_allocation_pct / 100.0)
        self.reserve_cash = self.initial_cash - self.active_collateral
        self.active_positions: Dict[str, PerpPosition] = {}
        self.closed_positions: List[PerpPosition] = []

        self.total_reserve_yield_usd = 0.0
        self.total_funding_pnl_usd = 0.0
        self.total_execution_cost_usd = 0.0
        self.impact_bps_samples: List[float] = []
        self.equity_series: pd.Series = pd.Series(dtype=float)

    def _leg_cost(self, symbol: str, notional_usd: float) -> tuple[float, float]:
        spread_bps = self.spread_bps_by_symbol.get(symbol, 0.08)
        depth_usd = self.top5_depth_by_symbol.get(symbol, 60_000.0)
        impact_bps = capacity_sim.compute_sqrt_impact_bps(
            order_notional_usd=notional_usd,
            top5_depth_usd=depth_usd,
            twap_slices=self.twap_slices,
            slippage_sensitivity=self.slippage_sensitivity,
        )
        total_bps = (self.round_trip_fee_bps / 2.0) + (spread_bps / 2.0) + impact_bps
        self.impact_bps_samples.append(impact_bps)
        cost_usd = notional_usd * (total_bps / 10_000.0)
        return cost_usd, impact_bps

    def _current_active_equity(self, prices_row: Dict[str, float]) -> float:
        upnl = sum(
            pos.unrealized_pnl(prices_row[sym])
            for sym, pos in self.active_positions.items()
            if not math.isnan(prices_row.get(sym, math.nan))
        )
        return self.active_collateral + upnl

    def _current_gross_notional(self, prices_row: Dict[str, float]) -> float:
        return sum(
            abs(pos.qty * prices_row[sym])
            for sym, pos in self.active_positions.items()
            if not math.isnan(prices_row.get(sym, math.nan))
        )

    def _size_notional(self, active_equity: float, gross_used: float, asset_vol: float) -> float:
        if active_equity <= 0:
            return 0.0
        max_gross = active_equity * self.max_gross_leverage
        remaining_budget = max(0.0, max_gross - gross_used)
        if remaining_budget <= 0:
            return 0.0

        if self.use_vol_targeting and asset_vol > 0 and not math.isnan(asset_vol):
            # Target equal risk contribution per slot assuming modest cross-asset correlation
            slot_vol = self.target_annual_vol / math.sqrt(max(1, self.max_active_positions))
            weight = slot_vol / asset_vol
            weight = max(0.05, min(self.max_single_weight, weight))
            desired = active_equity * weight
        else:
            desired = active_equity / max(1, self.max_active_positions)

        return min(desired, remaining_budget)

    def _open_position(
        self,
        symbol: str,
        side: int,
        date: pd.Timestamp,
        price: float,
        notional_usd: float,
        atr_val: float,
    ) -> None:
        if notional_usd <= 0 or price <= 0:
            return
        cost_usd, _ = self._leg_cost(symbol, notional_usd)
        self.active_collateral -= cost_usd
        self.total_execution_cost_usd += cost_usd

        qty = notional_usd / price
        pos = PerpPosition(
            symbol=symbol,
            side=side,
            entry_date=date,
            entry_price=price,
            qty=qty,
            entry_notional=notional_usd,
            extreme_price=price,
            atr_at_entry=atr_val if (atr_val is not None and not math.isnan(atr_val)) else 0.0,
            fees_and_impact_usd=cost_usd,
        )
        self.active_positions[symbol] = pos

    def _close_position(
        self,
        symbol: str,
        date: pd.Timestamp,
        price: float,
        reason: str = 'SIGNAL',
    ) -> None:
        pos = self.active_positions.pop(symbol)
        exit_notional = abs(pos.qty * price)
        cost_usd, _ = self._leg_cost(symbol, exit_notional)
        gross_pnl = pos.side * pos.qty * (price - pos.entry_price)

        self.active_collateral += gross_pnl - cost_usd
        self.total_execution_cost_usd += cost_usd

        pos.exit_date = date
        pos.exit_price = price
        pos.exit_reason = reason
        pos.fees_and_impact_usd += cost_usd
        self.closed_positions.append(pos)

    def simulate(
        self,
        close: pd.DataFrame,
        signal: pd.DataFrame,
        preference: pd.DataFrame,
        volatility: Optional[pd.DataFrame] = None,
        atr: Optional[pd.DataFrame] = None,
        funding_rates: Optional[pd.DataFrame] = None,
        high: Optional[pd.DataFrame] = None,
        low: Optional[pd.DataFrame] = None,
    ) -> pd.Series:
        """
        Run bar-by-bar simulation.
        `signal` values:
          +1 => enter/hold long (closes any active short)
          -1 => if `allow_shorts`: enter/hold short (closes any active long);
                else: exit active long to cash
           0 => hold current position unless ATR trailing stop triggers
        """
        symbols = list(close.columns)
        idx = close.index
        last_date = idx[-1]

        sig_aligned = signal.reindex(idx).fillna(0.0)
        pref_aligned = preference.reindex(idx).fillna(0.0)
        vol_aligned = volatility.reindex(idx) if volatility is not None else pd.DataFrame(np.nan, index=idx, columns=symbols)
        atr_aligned = atr.reindex(idx) if atr is not None else pd.DataFrame(np.nan, index=idx, columns=symbols)
        fund_aligned = funding_rates.reindex(idx).fillna(0.0) if funding_rates is not None else pd.DataFrame(0.0, index=idx, columns=symbols)
        high_aligned = high.reindex(idx) if high is not None else close
        low_aligned = low.reindex(idx) if low is not None else close

        equity_records: Dict[pd.Timestamp, float] = {}
        prev_date: Optional[pd.Timestamp] = None

        close_vals = close.to_numpy()
        sig_vals = sig_aligned.to_numpy()
        pref_vals = pref_aligned.to_numpy()
        vol_vals = vol_aligned.to_numpy()
        atr_vals = atr_aligned.to_numpy()
        fund_vals = fund_aligned.to_numpy()
        high_vals = high_aligned.to_numpy()
        low_vals = low_aligned.to_numpy()
        sym_to_col = {s: i for i, s in enumerate(symbols)}

        for row_i, date in enumerate(idx):
            # 1) Accrue reserve sleeve yield
            if prev_date is not None and self.reserve_cash > 0 and self.reserve_yield_apy > 0:
                dt_years = (date - prev_date).total_seconds() / (365.25 * 86400.0)
                if dt_years > 0:
                    accrued = self.reserve_cash * ((1.0 + self.reserve_yield_apy / 100.0) ** dt_years - 1.0)
                    self.reserve_cash += accrued
                    self.total_reserve_yield_usd += accrued
            prev_date = date

            prices_row = {s: float(close_vals[row_i, c]) for s, c in sym_to_col.items()}

            # 2) Settle perpetual swap funding on open positions
            for sym, pos in list(self.active_positions.items()):
                c = sym_to_col[sym]
                px = float(close_vals[row_i, c])
                fr = float(fund_vals[row_i, c])
                if not math.isnan(px) and fr != 0.0:
                    # Positive funding => longs pay, shorts receive
                    cashflow = -pos.side * (pos.qty * px) * fr
                    self.active_collateral += cashflow
                    pos.funding_pnl_usd += cashflow
                    self.total_funding_pnl_usd += cashflow

            # 3) Check ATR trailing stops on open positions
            if self.atr_stop_mult is not None:
                for sym, pos in list(self.active_positions.items()):
                    c = sym_to_col[sym]
                    px = float(close_vals[row_i, c])
                    hi = float(high_vals[row_i, c])
                    lo = float(low_vals[row_i, c])
                    cur_atr = float(atr_vals[row_i, c])
                    if math.isnan(px):
                        continue
                    use_atr = cur_atr if not math.isnan(cur_atr) and cur_atr > 0 else pos.atr_at_entry
                    if use_atr <= 0:
                        continue

                    if pos.side == 1:
                        pos.extreme_price = max(pos.extreme_price, hi if not math.isnan(hi) else px)
                        stop_px = pos.extreme_price - self.atr_stop_mult * use_atr
                        if (lo if not math.isnan(lo) else px) <= stop_px:
                            fill_px = min(px, stop_px)
                            self._close_position(sym, date, max(fill_px, 1e-8), reason='ATR_STOP')
                    else:
                        pos.extreme_price = min(pos.extreme_price, lo if not math.isnan(lo) else px)
                        stop_px = pos.extreme_price + self.atr_stop_mult * use_atr
                        if (hi if not math.isnan(hi) else px) >= stop_px:
                            fill_px = max(px, stop_px)
                            self._close_position(sym, date, fill_px, reason='ATR_STOP')

            # 4) Signal exits / flips on active positions
            for sym, pos in list(self.active_positions.items()):
                c = sym_to_col[sym]
                px = float(close_vals[row_i, c])
                sg = float(sig_vals[row_i, c])
                if math.isnan(px):
                    continue
                if pos.side == 1 and sg == -1:
                    self._close_position(sym, date, px, reason='SIGNAL_EXIT')
                elif pos.side == -1 and sg == 1:
                    self._close_position(sym, date, px, reason='SIGNAL_EXIT')

            # 5) Open new positions (skip final bar)
            if date != last_date:
                candidates = []
                for s, c in sym_to_col.items():
                    if s in self.active_positions:
                        continue
                    px = float(close_vals[row_i, c])
                    sg = float(sig_vals[row_i, c])
                    pf = float(pref_vals[row_i, c])
                    if math.isnan(px) or math.isnan(pf):
                        continue
                    if sg == 1:
                        candidates.append((s, 1, pf))
                    elif sg == -1 and self.allow_shorts:
                        candidates.append((s, -1, pf))

                # Rank by highest preference score (strength/quality of signal)
                candidates.sort(key=lambda item: item[2], reverse=True)
                for sym, side, _ in candidates:
                    if len(self.active_positions) >= self.max_active_positions:
                        break
                    c = sym_to_col[sym]
                    px = float(close_vals[row_i, c])
                    av = float(vol_vals[row_i, c])
                    cur_atr = float(atr_vals[row_i, c])
                    act_eq = self._current_active_equity(prices_row)
                    gross = self._current_gross_notional(prices_row)
                    notional = self._size_notional(act_eq, gross, av)
                    if notional > 0:
                        self._open_position(sym, side, date, px, notional, cur_atr)

            # 6) Record mark-to-market total equity
            act_eq = self._current_active_equity(prices_row)
            equity_records[date] = self.reserve_cash + act_eq

        # Liquidate remaining open positions at final close
        final_prices = {s: float(close_vals[-1, c]) for s, c in sym_to_col.items()}
        for sym in list(self.active_positions.keys()):
            if not math.isnan(final_prices[sym]):
                self._close_position(sym, last_date, final_prices[sym], reason='END_OF_SIM')
        equity_records[last_date] = self.reserve_cash + self.active_collateral

        self.equity_series = pd.Series(equity_records).sort_index()
        return self.equity_series

    def summary(self, name: str, benchmark: Optional[pd.Series] = None) -> Dict:
        eq = self.equity_series
        ret = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
        cagr = float(metrics.calculate_cagr(eq))
        vol = float(metrics.calculate_annualized_volatility(metrics.calculate_log_return_series(eq)))
        sharpe = float(metrics.calculate_sharpe_ratio(eq))
        sortino = float(metrics.calculate_sortino_ratio(eq))
        mdd = float(metrics.calculate_max_drawdown(eq, method='percent'))
        dd_usd = float(metrics.calculate_max_drawdown(eq, method='dollar'))

        longs = [p for p in self.closed_positions if p.side == 1]
        shorts = [p for p in self.closed_positions if p.side == -1]
        stops = [p for p in self.closed_positions if p.exit_reason == 'ATR_STOP']
        wins = [p for p in self.closed_positions if p.net_pnl() > 0]

        bench_ret = float('nan')
        if benchmark is not None and not benchmark.empty:
            b = benchmark.reindex(eq.index).ffill().dropna()
            if len(b) >= 2:
                bench_ret = float(b.iloc[-1] / b.iloc[0] - 1.0)

        return {
            'strategy': name,
            'final_equity': round(float(eq.iloc[-1]), 2),
            'net_profit_usd': round(float(eq.iloc[-1] - self.initial_cash), 2),
            'percent_return': round(ret, 6),
            'cagr': round(cagr, 6),
            'benchmark_return': round(bench_ret, 6) if not math.isnan(bench_ret) else None,
            'volatility': round(vol, 6),
            'sharpe_ratio': round(sharpe, 4),
            'sortino_ratio': round(sortino, 4),
            'percent_max_drawdown': round(mdd, 6),
            'dollar_max_drawdown': round(dd_usd, 2),
            'total_trades': len(self.closed_positions),
            'long_trades': len(longs),
            'short_trades': len(shorts),
            'atr_stops_hit': len(stops),
            'win_rate': round(len(wins) / len(self.closed_positions), 4) if self.closed_positions else 0.0,
            'long_net_pnl_usd': round(sum(p.net_pnl() for p in longs), 2),
            'short_net_pnl_usd': round(sum(p.net_pnl() for p in shorts), 2),
            'net_funding_pnl_usd': round(self.total_funding_pnl_usd, 2),
            'total_execution_cost_usd': round(self.total_execution_cost_usd, 2),
            'avg_impact_bps': round(float(np.mean(self.impact_bps_samples)), 3) if self.impact_bps_samples else 0.0,
            'reserve_yield_usd': round(self.total_reserve_yield_usd, 2),
        }
