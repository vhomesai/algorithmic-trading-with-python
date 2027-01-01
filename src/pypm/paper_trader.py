"""
Zero-key Stateful Forward Paper-Trading Portfolio for OKX 6-Pair Perpetual Swaps.

Persists state across runs (`paper_state.json`), records every simulated TWAP-10 L2
fill to an append-only ledger (`trade_ledger.jsonl`), tracks live mark-to-market equity
(`equity_history.jsonl`), deduplicates 8-hour OKX SWAP funding settlements, accrues
real wall-clock 4.25% APY reserve sleeve yield, and exports a drop-in ES module
(`livePaperTelemetry.js`) for `imqbd-frontend`.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

from pypm import capacity_sim


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class PaperPortfolio:
    """Persistent forward paper-trading portfolio with L2 impact, funding, and reserve yield."""

    def __init__(
        self,
        state_dir: str,
        initial_cash: float = 5_000_000.0,
        active_allocation_pct: float = 50.0,
        reserve_yield_apy: float = 4.25,
        max_active_positions: int = 4,
        target_annual_vol: float = 0.25,
        max_gross_leverage: float = 1.0,
        max_single_weight: float = 0.35,
        round_trip_fee_bps: float = 2.5,
        twap_slices: int = 10,
        allow_shorts: bool = True,
    ):
        self.state_dir = state_dir
        os.makedirs(self.state_dir, exist_ok=True)
        self.state_path = os.path.join(self.state_dir, 'paper_state.json')
        self.ledger_path = os.path.join(self.state_dir, 'trade_ledger.jsonl')
        self.equity_path = os.path.join(self.state_dir, 'equity_history.jsonl')
        self.snapshot_path = os.path.join(self.state_dir, 'latest_snapshot.json')
        self.js_export_path = os.path.join(self.state_dir, 'livePaperTelemetry.js')

        if os.path.isfile(self.state_path):
            with open(self.state_path, 'r', encoding='utf-8') as f:
                self.state = json.load(f)
        else:
            now_iso = datetime.now(timezone.utc).isoformat()
            active_cash = float(initial_cash) * (float(active_allocation_pct) / 100.0)
            reserve_cash = float(initial_cash) - active_cash
            self.state = {
                'created_utc': now_iso,
                'last_updated_utc': now_iso,
                'cycles_completed': 0,
                'config': {
                    'initial_cash': float(initial_cash),
                    'active_allocation_pct': float(active_allocation_pct),
                    'reserve_yield_apy': float(reserve_yield_apy),
                    'max_active_positions': int(max_active_positions),
                    'target_annual_vol': float(target_annual_vol),
                    'max_gross_leverage': float(max_gross_leverage),
                    'max_single_weight': float(max_single_weight),
                    'round_trip_fee_bps': float(round_trip_fee_bps),
                    'twap_slices': int(twap_slices),
                    'allow_shorts': bool(allow_shorts),
                },
                'active_collateral': active_cash,
                'reserve_cash': reserve_cash,
                'peak_equity_usd': float(initial_cash),
                'max_drawdown_pct': 0.0,
                'total_realized_pnl_usd': 0.0,
                'total_funding_pnl_usd': 0.0,
                'total_execution_cost_usd': 0.0,
                'total_reserve_yield_usd': 0.0,
                'closed_trades': 0,
                'winning_trades': 0,
                'positions': {},
                'last_processed_bar_utc': {},
                'settled_funding_keys': [],
            }

    @property
    def cfg(self) -> Dict:
        return self.state['config']

    def _append_jsonl(self, path: str, record: Dict) -> None:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + '\n')

    def accrue_reserve_yield(self, now_utc: datetime) -> float:
        """Accrue continuous reserve sleeve yield since `last_updated_utc`."""
        prev = _parse_iso(self.state['last_updated_utc'])
        dt_sec = max(0.0, (now_utc - prev).total_seconds())
        apy = self.cfg['reserve_yield_apy']
        reserve = self.state['reserve_cash']
        if dt_sec <= 0 or apy <= 0 or reserve <= 0:
            return 0.0
        dt_years = dt_sec / (365.25 * 86400.0)
        accrued = reserve * ((1.0 + apy / 100.0) ** dt_years - 1.0)
        self.state['reserve_cash'] += accrued
        self.state['total_reserve_yield_usd'] += accrued
        return accrued

    def _leg_cost(self, notional_usd: float, book: Dict) -> Dict[str, float]:
        spread_bps = float(book.get('spread_bps', 0.5))
        depth_usd = float(book.get('top5_depth_usd', 60_000.0))
        impact_bps = capacity_sim.compute_sqrt_impact_bps(
            order_notional_usd=notional_usd,
            top5_depth_usd=depth_usd,
            twap_slices=self.cfg['twap_slices'],
        )
        fee_bps = self.cfg['round_trip_fee_bps'] / 2.0
        total_bps = fee_bps + (spread_bps / 2.0) + impact_bps
        return {
            'fee_bps': round(fee_bps, 4),
            'spread_bps': round(spread_bps / 2.0, 4),
            'impact_bps': round(impact_bps, 4),
            'total_bps': round(total_bps, 4),
            'cost_usd': float(notional_usd * (total_bps / 10_000.0)),
        }

    def mark_to_market(self, live_books: Dict[str, Dict]) -> Dict[str, float]:
        unrealized = 0.0
        gross_notional = 0.0
        net_notional = 0.0
        for sym, pos in self.state['positions'].items():
            mid = float(live_books.get(sym, {}).get('mid_price', pos['entry_price']))
            upnl = pos['side'] * pos['qty'] * (mid - pos['entry_price'])
            notional = pos['qty'] * mid
            unrealized += upnl
            gross_notional += abs(notional)
            net_notional += pos['side'] * notional

        active_eq = self.state['active_collateral'] + unrealized
        total_eq = self.state['reserve_cash'] + active_eq

        if total_eq > self.state['peak_equity_usd']:
            self.state['peak_equity_usd'] = total_eq
        dd_pct = max(0.0, 1.0 - (total_eq / self.state['peak_equity_usd'])) if self.state['peak_equity_usd'] > 0 else 0.0
        if dd_pct > self.state['max_drawdown_pct']:
            self.state['max_drawdown_pct'] = dd_pct

        return {
            'active_equity_usd': active_eq,
            'reserve_cash_usd': self.state['reserve_cash'],
            'total_equity_usd': total_eq,
            'unrealized_pnl_usd': unrealized,
            'gross_notional_usd': gross_notional,
            'net_notional_usd': net_notional,
            'current_drawdown_pct': dd_pct,
            'max_drawdown_pct': self.state['max_drawdown_pct'],
        }

    def settle_funding(
        self,
        funding_events_by_symbol: Dict[str, List[Dict]],
        live_books: Dict[str, Dict],
    ) -> float:
        """
        Idempotently settle newly realized OKX 8-hour SWAP funding payments on open positions.
        Each event dict: `{'time_utc': iso_str, 'rate': float}`.
        """
        settled_set = set(self.state['settled_funding_keys'])
        total_cf = 0.0

        for sym, pos in self.state['positions'].items():
            entry_dt = _parse_iso(pos['entry_utc'])
            mark = float(live_books.get(sym, {}).get('mid_price', pos['entry_price']))
            for ev in funding_events_by_symbol.get(sym, []):
                key = f"{sym}|{ev['time_utc']}"
                if key in settled_set:
                    continue
                ev_dt = _parse_iso(ev['time_utc'])
                if ev_dt <= entry_dt:
                    continue
                rate = float(ev['rate'])
                cf = -pos['side'] * (pos['qty'] * mark) * rate
                self.state['active_collateral'] += cf
                self.state['total_funding_pnl_usd'] += cf
                pos['funding_pnl_usd'] = float(pos.get('funding_pnl_usd', 0.0)) + cf
                settled_set.add(key)
                total_cf += cf

        # Keep most recent 500 keys to prevent unbounded growth
        self.state['settled_funding_keys'] = sorted(settled_set)[-500:]
        return total_cf

    def _size_notional(self, active_equity: float, gross_used: float, asset_vol: float) -> float:
        if active_equity <= 0:
            return 0.0
        max_gross = active_equity * self.cfg['max_gross_leverage']
        remaining = max(0.0, max_gross - gross_used)
        if remaining <= 0:
            return 0.0
        slot_vol = self.cfg['target_annual_vol'] / math.sqrt(max(1, self.cfg['max_active_positions']))
        if asset_vol > 0 and not math.isnan(asset_vol):
            weight = max(0.05, min(self.cfg['max_single_weight'], slot_vol / asset_vol))
        else:
            weight = 1.0 / max(1, self.cfg['max_active_positions'])
        return min(active_equity * weight, remaining)

    def _close_position(
        self,
        symbol: str,
        book: Dict,
        now_utc: datetime,
        reason: str,
    ) -> Dict:
        pos = self.state['positions'].pop(symbol)
        exit_px = float(book['mid_price'])
        exit_notional = abs(pos['qty'] * exit_px)
        cost = self._leg_cost(exit_notional, book)
        gross_pnl = pos['side'] * pos['qty'] * (exit_px - pos['entry_price'])
        net_pnl = gross_pnl + float(pos.get('funding_pnl_usd', 0.0)) - float(pos.get('entry_cost_usd', 0.0)) - cost['cost_usd']

        self.state['active_collateral'] += gross_pnl - cost['cost_usd']
        self.state['total_realized_pnl_usd'] += net_pnl
        self.state['total_execution_cost_usd'] += cost['cost_usd']
        self.state['closed_trades'] += 1
        if net_pnl > 0:
            self.state['winning_trades'] += 1

        fill = {
            'timestamp_utc': now_utc.isoformat(),
            'symbol': symbol,
            'action': 'CLOSE_LONG' if pos['side'] == 1 else 'CLOSE_SHORT',
            'side': pos['side'],
            'entry_price': pos['entry_price'],
            'fill_price': exit_px,
            'qty': pos['qty'],
            'notional_usd': round(exit_notional, 2),
            'gross_pnl_usd': round(gross_pnl, 2),
            'funding_pnl_usd': round(float(pos.get('funding_pnl_usd', 0.0)), 2),
            'net_pnl_usd': round(net_pnl, 2),
            'impact_bps': cost['impact_bps'],
            'cost_usd': round(cost['cost_usd'], 2),
            'reason': reason,
        }
        self._append_jsonl(self.ledger_path, fill)
        return fill

    def _open_position(
        self,
        symbol: str,
        side: int,
        notional_usd: float,
        book: Dict,
        now_utc: datetime,
        meta_prob: float,
        reason: str,
    ) -> Dict:
        entry_px = float(book['mid_price'])
        cost = self._leg_cost(notional_usd, book)
        self.state['active_collateral'] -= cost['cost_usd']
        self.state['total_execution_cost_usd'] += cost['cost_usd']

        qty = notional_usd / entry_px
        self.state['positions'][symbol] = {
            'symbol': symbol,
            'side': side,
            'entry_utc': now_utc.isoformat(),
            'entry_price': entry_px,
            'qty': qty,
            'entry_notional_usd': round(notional_usd, 2),
            'entry_cost_usd': round(cost['cost_usd'], 2),
            'funding_pnl_usd': 0.0,
            'meta_prob': round(meta_prob, 4),
            'reason': reason,
        }

        fill = {
            'timestamp_utc': now_utc.isoformat(),
            'symbol': symbol,
            'action': 'OPEN_LONG' if side == 1 else 'OPEN_SHORT',
            'side': side,
            'fill_price': entry_px,
            'qty': qty,
            'notional_usd': round(notional_usd, 2),
            'meta_prob': round(meta_prob, 4),
            'impact_bps': cost['impact_bps'],
            'cost_usd': round(cost['cost_usd'], 2),
            'reason': reason,
        }
        self._append_jsonl(self.ledger_path, fill)
        return fill

    def process_signals(
        self,
        signal_radar: List[Dict],
        live_books: Dict[str, Dict],
        now_utc: datetime,
    ) -> List[Dict]:
        """
        Execute paper fills for unseen confirmed bar signals passing the meta-labeling filter.
        Each item in `signal_radar`:
          {
            'symbol': str, 'bar_utc': iso_str, 'actionable_signal': -1|0|1,
            'meta_prob': float, 'meta_pass': bool, 'ann_vol': float, 'reason': str
          }
        """
        fills: List[Dict] = []
        last_bars = self.state['last_processed_bar_utc']

        # 1) Exits / flips on open positions
        for item in signal_radar:
            sym = item['symbol']
            bar_iso = item['bar_utc']
            if last_bars.get(sym) == bar_iso:
                continue
            sig = int(item['actionable_signal'])
            if sym in self.state['positions'] and sig != 0 and item['meta_pass']:
                pos = self.state['positions'][sym]
                if (pos['side'] == 1 and sig == -1) or (pos['side'] == -1 and sig == 1):
                    fills.append(self._close_position(sym, live_books[sym], now_utc, reason=item['reason']))

        # 2) New entries ranked by highest meta-labeling probability P(win)
        candidates = []
        for item in signal_radar:
            sym = item['symbol']
            bar_iso = item['bar_utc']
            if last_bars.get(sym) == bar_iso:
                continue
            sig = int(item['actionable_signal'])
            if sym in self.state['positions'] or sig == 0 or not item['meta_pass']:
                continue
            if sig == -1 and not self.cfg['allow_shorts']:
                continue
            candidates.append(item)

        candidates.sort(key=lambda x: float(x['meta_prob']), reverse=True)
        for item in candidates:
            if len(self.state['positions']) >= self.cfg['max_active_positions']:
                break
            sym = item['symbol']
            mtm = self.mark_to_market(live_books)
            notional = self._size_notional(
                active_equity=mtm['active_equity_usd'],
                gross_used=mtm['gross_notional_usd'],
                asset_vol=float(item['ann_vol']),
            )
            if notional > 0:
                fills.append(
                    self._open_position(
                        symbol=sym,
                        side=int(item['actionable_signal']),
                        notional_usd=notional,
                        book=live_books[sym],
                        now_utc=now_utc,
                        meta_prob=float(item['meta_prob']),
                        reason=item['reason'],
                    )
                )

        # Mark bars as processed so repeated calls in the same hour remain idempotent
        for item in signal_radar:
            last_bars[item['symbol']] = item['bar_utc']

        return fills

    def finalize_cycle(
        self,
        live_books: Dict[str, Dict],
        signal_radar: List[Dict],
        cycle_fills: List[Dict],
        model_info: Dict,
        now_utc: datetime,
    ) -> Dict:
        self.state['last_updated_utc'] = now_utc.isoformat()
        self.state['cycles_completed'] += 1
        mtm = self.mark_to_market(live_books)

        initial = self.cfg['initial_cash']
        total_ret_pct = (mtm['total_equity_usd'] / initial - 1.0) * 100.0
        win_rate = (
            self.state['winning_trades'] / self.state['closed_trades']
            if self.state['closed_trades'] > 0
            else None
        )

        open_positions_view = []
        for sym, pos in self.state['positions'].items():
            mid = float(live_books.get(sym, {}).get('mid_price', pos['entry_price']))
            upnl = pos['side'] * pos['qty'] * (mid - pos['entry_price'])
            ret_pct = pos['side'] * (mid / pos['entry_price'] - 1.0) * 100.0
            open_positions_view.append(
                {
                    'symbol': sym,
                    'side': 'LONG' if pos['side'] == 1 else 'SHORT',
                    'entry_utc': pos['entry_utc'],
                    'entry_price': round(pos['entry_price'], 4),
                    'mark_price': round(mid, 4),
                    'notional_usd': round(pos['qty'] * mid, 2),
                    'unrealized_pnl_usd': round(upnl, 2),
                    'return_pct': round(ret_pct, 3),
                    'funding_pnl_usd': round(float(pos.get('funding_pnl_usd', 0.0)), 2),
                    'meta_prob': pos.get('meta_prob'),
                }
            )

        snapshot = {
            'timestamp_utc': now_utc.isoformat(),
            'cycle_number': self.state['cycles_completed'],
            'portfolio': {
                'initial_capital_usd': initial,
                'total_equity_usd': round(mtm['total_equity_usd'], 2),
                'active_equity_usd': round(mtm['active_equity_usd'], 2),
                'reserve_cash_usd': round(mtm['reserve_cash_usd'], 2),
                'total_return_pct': round(total_ret_pct, 4),
                'unrealized_pnl_usd': round(mtm['unrealized_pnl_usd'], 2),
                'realized_pnl_usd': round(self.state['total_realized_pnl_usd'], 2),
                'net_funding_pnl_usd': round(self.state['total_funding_pnl_usd'], 2),
                'reserve_yield_usd': round(self.state['total_reserve_yield_usd'], 2),
                'execution_cost_usd': round(self.state['total_execution_cost_usd'], 2),
                'max_drawdown_pct': round(mtm['max_drawdown_pct'] * 100.0, 4),
                'gross_exposure_usd': round(mtm['gross_notional_usd'], 2),
                'net_exposure_usd': round(mtm['net_notional_usd'], 2),
                'open_positions_count': len(open_positions_view),
                'closed_trades': self.state['closed_trades'],
                'win_rate': round(win_rate, 4) if win_rate is not None else None,
            },
            'open_positions': open_positions_view,
            'cycle_fills': cycle_fills,
            'model_diagnostics': model_info,
            'signal_radar': signal_radar,
        }

        with open(self.state_path, 'w', encoding='utf-8') as f:
            json.dump(self.state, f, indent=2)
        with open(self.snapshot_path, 'w', encoding='utf-8') as f:
            json.dump(snapshot, f, indent=2)
        self._append_jsonl(
            self.equity_path,
            {
                'timestamp_utc': snapshot['timestamp_utc'],
                'cycle': snapshot['cycle_number'],
                'total_equity_usd': snapshot['portfolio']['total_equity_usd'],
                'active_equity_usd': snapshot['portfolio']['active_equity_usd'],
                'reserve_cash_usd': snapshot['portfolio']['reserve_cash_usd'],
                'gross_exposure_usd': snapshot['portfolio']['gross_exposure_usd'],
                'open_positions': snapshot['portfolio']['open_positions_count'],
            },
        )
        with open(self.js_export_path, 'w', encoding='utf-8') as f:
            f.write(
                "// Auto-generated by `src/run_okx_paper_monitor.py` (Zero-Key Live OKX Forward Paper Trader).\n\n"
                f"export const LIVE_OKX_PAPER_TELEMETRY = {json.dumps(snapshot, indent=2)}\n"
            )

        return snapshot
