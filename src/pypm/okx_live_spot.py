"""
OKX US v5 Live Spot Client & $5 Option-B Micro-Execution Engine.

Mirrors the 6-pair `1H` MACD 12/26 + Purged RandomForest Meta-Labeling algorithm used in
the $5,000,000 forward paper simulator (`src/run_okx_paper_monitor.py`), adapted for an
OKX US retail Spot-only account (`https://us.okx.com`, `tdMode="cash"`, `allow_shorts=False`):

- **Option B (100% Active Sleeve):** Deploys up to `budget_usd` (default `$5.00`) across up
  to `max_active_positions` (default `2`) inverse-volatility-weighted Spot LONGs so each
  position clears OKX US `minSz` limits (e.g., `ETH-USDC` min `0.001 ETH` ~= $1.62,
  `SOL-USDC` min `0.01 SOL` ~= $0.61).
- **Strict Safety Guardrails:**
  - Defaults to `dry_run=True` (zero live orders unless BOTH `live=True` AND env
    `OKX_LIVE_TRADING=true` are set).
  - Hard notional cap (`budget_usd`, `max_single_order_usd`).
  - Only trades `tdMode="cash"` (Spot Cash — never margin, leverage, or perpetual swaps).
  - Tracks managed positions in `spot_state.json` and NEVER sells untracked user coins
    (such as leftover `DOGS` or `DOGE`) unless explicitly requested via conversion helper.
  - Quantizes every order quantity with `Decimal(..., ROUND_DOWN)` against live `lotSz`
    and validates `>= minSz` before submission.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Any, Dict, List, Optional, Tuple

OKX_US_BASE_URL = 'https://us.okx.com'
SUPPORTED_BASES = ['BTC', 'ETH', 'SOL', 'XRP', 'DOGE', 'AVAX']


def quantize_down(value: float | Decimal, step: str | Decimal) -> Decimal:
    """Round `value` down to an exact integer multiple of `step` using Decimal arithmetic."""
    d_val = Decimal(str(value))
    d_step = Decimal(str(step))
    if d_step <= 0 or d_val <= 0:
        return Decimal('0')
    units = (d_val / d_step).to_integral_value(rounding=ROUND_DOWN)
    return (units * d_step).normalize()


def format_decimal(value: Decimal) -> str:
    """Format Decimal cleanly without scientific notation or trailing zeros."""
    if value == 0:
        return '0'
    txt = format(value, 'f')
    if '.' in txt:
        txt = txt.rstrip('0').rstrip('.')
    return txt or '0'


def map_signal_symbol_to_spot(signal_symbol: str, quote_ccy: str = 'USDC') -> str:
    """Map signal symbol (`ETH-USDT`) to OKX US spot instrument (`ETH-USDC`)."""
    base = signal_symbol.split('-')[0].upper()
    return f'{base}-{quote_ccy.upper()}'


def _utc_iso_ms() -> str:
    now = datetime.now(timezone.utc)
    return now.strftime('%Y-%m-%dT%H:%M:%S.') + f'{now.microsecond // 1000:03d}Z'


class OKXUSSpotClient:
    """
    Stdlib-only OKX v5 REST client targeting OKX US (`https://us.okx.com`).

    Public methods require no API keys. Private methods sign requests with HMAC-SHA256
    using `OKX_API_KEY`, `OKX_API_SECRET`, and `OKX_API_PASSPHRASE`.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        passphrase: Optional[str] = None,
        base_url: Optional[str] = None,
        simulated_trading: bool = False,
        timeout: int = 15,
    ):
        self.api_key = api_key or os.environ.get('OKX_API_KEY', '').strip()
        self.api_secret = api_secret or os.environ.get('OKX_API_SECRET', '').strip()
        self.passphrase = passphrase or os.environ.get('OKX_API_PASSPHRASE', '').strip()
        self.base_url = (base_url or os.environ.get('OKX_API_BASE_URL') or OKX_US_BASE_URL).rstrip('/')
        self.simulated_trading = simulated_trading or (
            os.environ.get('OKX_SIMULATED_TRADING', '').strip().lower() in ('1', 'true', 'yes')
        )
        self.timeout = timeout

    @property
    def has_credentials(self) -> bool:
        return bool(self.api_key and self.api_secret and self.passphrase)

    def _sign(self, timestamp: str, method: str, request_path: str, body: str = '') -> str:
        prehash = f'{timestamp}{method.upper()}{request_path}{body}'
        mac = hmac.new(self.api_secret.encode('utf-8'), prehash.encode('utf-8'), hashlib.sha256)
        return base64.b64encode(mac.digest()).decode('utf-8')

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, str]] = None,
        body_dict: Optional[Dict[str, Any]] = None,
        private: bool = False,
    ) -> Dict[str, Any]:
        method = method.upper()
        query = f'?{urllib.parse.urlencode(params)}' if params else ''
        request_path = f'{path}{query}'
        body_str = json.dumps(body_dict, separators=(',', ':')) if body_dict is not None else ''
        url = f'{self.base_url}{request_path}'

        headers = {
            'User-Agent': 'pypm-okx-us-spot/1.0',
            'Accept': 'application/json',
            'Content-Type': 'application/json',
        }
        if self.simulated_trading:
            headers['x-simulated-trading'] = '1'

        if private:
            if not self.has_credentials:
                raise RuntimeError(
                    'Missing OKX API credentials. Set OKX_API_KEY, OKX_API_SECRET, and OKX_API_PASSPHRASE.'
                )
            ts = _utc_iso_ms()
            headers['OK-ACCESS-KEY'] = self.api_key
            headers['OK-ACCESS-SIGN'] = self._sign(ts, method, request_path, body_str)
            headers['OK-ACCESS-TIMESTAMP'] = ts
            headers['OK-ACCESS-PASSPHRASE'] = self.passphrase

        data_bytes = body_str.encode('utf-8') if body_str else None
        req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode('utf-8', errors='replace')
            raise RuntimeError(f'OKX HTTP {exc.code} on {method} {request_path}: {err_body}') from exc

        if str(payload.get('code')) != '0':
            raise RuntimeError(
                f"OKX API error {payload.get('code')}: {payload.get('msg')} ({payload.get('data')})"
            )
        return payload

    # ---- Public Endpoints ----

    def get_server_time_ms(self) -> int:
        payload = self._request('GET', '/api/v5/public/time')
        return int(payload['data'][0]['ts'])

    def get_spot_instruments(
        self,
        quote_ccy: str = 'USDC',
        bases: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Fetch live Spot instrument specifications (`minSz`, `lotSz`, `tickSz`, `state`)."""
        payload = self._request('GET', '/api/v5/public/instruments', params={'instType': 'SPOT'})
        wanted_quote = quote_ccy.upper()
        wanted_bases = {b.upper() for b in bases} if bases else None
        result: Dict[str, Dict[str, Any]] = {}
        for item in payload.get('data') or []:
            if item.get('quoteCcy', '').upper() != wanted_quote:
                continue
            base = item.get('baseCcy', '').upper()
            if wanted_bases is not None and base not in wanted_bases:
                continue
            if item.get('state') != 'live':
                continue
            inst_id = item['instId']
            result[inst_id] = {
                'inst_id': inst_id,
                'base_ccy': base,
                'quote_ccy': wanted_quote,
                'min_sz': Decimal(str(item['minSz'])),
                'lot_sz': Decimal(str(item['lotSz'])),
                'tick_sz': Decimal(str(item['tickSz'])),
                'state': item['state'],
            }
        return result

    def get_spot_order_book(self, inst_id: str, sz: int = 5) -> Dict[str, float]:
        """Fetch top-of-book bid/ask/mid for a Spot pair."""
        payload = self._request('GET', '/api/v5/market/books', params={'instId': inst_id, 'sz': str(sz)})
        data = payload.get('data') or []
        if not data:
            raise RuntimeError(f'Empty order book for {inst_id}')
        book = data[0]
        best_bid = float(book['bids'][0][0])
        best_ask = float(book['asks'][0][0])
        mid = (best_bid + best_ask) / 2.0
        spread_bps = ((best_ask - best_bid) / mid) * 10_000.0 if mid > 0 else 0.0
        return {
            'inst_id': inst_id,
            'best_bid': best_bid,
            'best_ask': best_ask,
            'mid_price': mid,
            'spread_bps': spread_bps,
        }

    # ---- Private Endpoints ----

    def get_trading_balances(self, currencies: Optional[List[str]] = None) -> Dict[str, Dict[str, float]]:
        """Fetch available & total Trading Account balances (`GET /api/v5/account/balance`)."""
        params = {'ccy': ','.join(c.upper() for c in currencies)} if currencies else None
        payload = self._request('GET', '/api/v5/account/balance', params=params, private=True)
        balances: Dict[str, Dict[str, float]] = {}
        for acct in payload.get('data') or []:
            for det in acct.get('details') or []:
                ccy = det.get('ccy', '').upper()
                if not ccy:
                    continue
                balances[ccy] = {
                    'avail_bal': float(det.get('availBal') or 0.0),
                    'cash_bal': float(det.get('cashBal') or 0.0),
                    'eq': float(det.get('eq') or 0.0),
                    'eq_usd': float(det.get('eqUsd') or 0.0),
                }
        return balances

    def get_funding_balances(self, currencies: Optional[List[str]] = None) -> Dict[str, float]:
        """Fetch available Funding Account balances (`GET /api/v5/asset/balances`)."""
        params = {'ccy': ','.join(c.upper() for c in currencies)} if currencies else None
        payload = self._request('GET', '/api/v5/asset/balances', params=params, private=True)
        result: Dict[str, float] = {}
        for item in payload.get('data') or []:
            ccy = item.get('ccy', '').upper()
            if ccy:
                result[ccy] = float(item.get('availBal') or 0.0)
        return result

    def transfer_funding_to_trading(self, ccy: str, amt: float) -> Dict[str, Any]:
        """Internal zero-fee transfer from Funding Account (6) to Trading Account (18)."""
        body = {
            'ccy': ccy.upper(),
            'amt': format_decimal(quantize_down(amt, '0.00000001')),
            'from': '6',
            'to': '18',
            'type': '0',
        }
        payload = self._request('POST', '/api/v5/asset/transfer', body_dict=body, private=True)
        return (payload.get('data') or [{}])[0]

    def place_spot_order(
        self,
        inst_id: str,
        side: str,
        sz: str,
        ord_type: str = 'market',
        px: Optional[str] = None,
        tgt_ccy: Optional[str] = None,
        cl_ord_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Place a strict Spot Cash order (`tdMode="cash"` — zero margin/leverage).
        For `ord_type="market"`:
          - BUY with `tgt_ccy="quote_ccy"`: `sz` is quote amount (e.g. `"2.75"` USDC).
          - SELL with `tgt_ccy="base_ccy"`: `sz` is base coin quantity (quantized to `lotSz`).
        """
        side_l = side.lower()
        if side_l not in ('buy', 'sell'):
            raise ValueError(f'Invalid side: {side}')
        if ord_type not in ('market', 'limit', 'ioc'):
            raise ValueError(f'Unsupported ord_type for spot bot: {ord_type}')

        body: Dict[str, Any] = {
            'instId': inst_id,
            'tdMode': 'cash',
            'side': side_l,
            'ordType': ord_type,
            'sz': str(sz),
        }
        if ord_type in ('limit', 'ioc'):
            if px is None:
                raise ValueError(f'px is required for ord_type={ord_type}')
            body['px'] = str(px)
        elif tgt_ccy:
            body['tgtCcy'] = tgt_ccy
        if cl_ord_id:
            body['clOrdId'] = cl_ord_id[:32]

        payload = self._request('POST', '/api/v5/trade/order', body_dict=body, private=True)
        data = (payload.get('data') or [{}])[0]
        if str(data.get('sCode', '0')) != '0':
            raise RuntimeError(
                f"OKX order rejected ({inst_id} {side_l} sz={sz}): "
                f"sCode={data.get('sCode')} sMsg={data.get('sMsg')}"
            )
        return data

    def get_order_details(self, inst_id: str, ord_id: str) -> Dict[str, Any]:
        """Query exact filled quantity, average price, and fee for an order."""
        payload = self._request(
            'GET',
            '/api/v5/trade/order',
            params={'instId': inst_id, 'ordId': ord_id},
            private=True,
        )
        return (payload.get('data') or [{}])[0]

    def wait_for_fill(
        self,
        inst_id: str,
        ord_id: str,
        max_attempts: int = 6,
        sleep_sec: float = 0.5,
    ) -> Dict[str, Any]:
        """Poll briefly for a market/IOC spot fill to capture exact `accFillSz`, `avgPx`, and `fee`."""
        last: Dict[str, Any] = {}
        for idx in range(max_attempts):
            last = self.get_order_details(inst_id, ord_id)
            if last.get('state') in ('filled', 'canceled'):
                return last
            if idx + 1 < max_attempts:
                time.sleep(sleep_sec)
        return last


class MicroSpotPortfolio:
    """
    Stateful Option-B ($5 Full-Active Long-Only Spot) executor mirroring the $5M algorithm.

    - Strictly caps total deployed budget at `budget_usd` (default `$5.00`).
    - Manages up to `max_active_positions` (default `2`) inverse-volatility-weighted LONGs.
    - Tracks only its own managed lots in `spot_state.json`, leaving unrelated account coins
      (like `DOGS` or unconverted `DOGE`) untouched.
    - Safe by default (`dry_run=True`); live execution requires `live=True` AND
      `OKX_LIVE_TRADING=true`.
    """

    def __init__(
        self,
        state_dir: str,
        client: OKXUSSpotClient,
        budget_usd: float = 5.0,
        quote_ccy: str = 'USDC',
        max_active_positions: int = 2,
        max_single_weight: float = 0.65,
        single_slot_cap_weight: float = 0.60,
        max_single_order_usd: float = 5.0,
        order_type: str = 'market',
        min_notional_buffer: float = 1.04,
        estimated_fee_bps: float = 20.0,
        live: bool = False,
    ):
        self.state_dir = state_dir
        self.client = client
        os.makedirs(self.state_dir, exist_ok=True)
        self.state_path = os.path.join(self.state_dir, 'spot_state.json')
        self.ledger_path = os.path.join(self.state_dir, 'live_trade_ledger.jsonl')
        self.equity_path = os.path.join(self.state_dir, 'equity_history.jsonl')
        self.snapshot_path = os.path.join(self.state_dir, 'latest_snapshot.json')

        # Double opt-in live kill-switch
        env_live = os.environ.get('OKX_LIVE_TRADING', '').strip().lower() == 'true'
        if live and not env_live:
            raise RuntimeError(
                'Live execution blocked by safety kill-switch: pass --live AND set OKX_LIVE_TRADING=true.'
            )
        self.live = bool(live and env_live)

        if os.path.isfile(self.state_path):
            with open(self.state_path, 'r', encoding='utf-8') as f:
                self.state = json.load(f)
        else:
            now_iso = datetime.now(timezone.utc).isoformat()
            self.state = {
                'created_utc': now_iso,
                'last_updated_utc': now_iso,
                'cycles_completed': 0,
                'mode': 'LIVE' if self.live else 'DRY_RUN',
                'config': {
                    'strategy_variant': 'OPTION_B_FULL_ACTIVE_LONG_ONLY',
                    'budget_usd': float(budget_usd),
                    'quote_ccy': quote_ccy.upper(),
                    'max_active_positions': int(max_active_positions),
                    'max_single_weight': float(max_single_weight),
                    'single_slot_cap_weight': float(single_slot_cap_weight),
                    'max_single_order_usd': float(max_single_order_usd),
                    'order_type': order_type,
                    'min_notional_buffer': float(min_notional_buffer),
                    'estimated_fee_bps': float(estimated_fee_bps),
                },
                'managed_quote_cash': float(budget_usd),
                'peak_equity_usd': float(budget_usd),
                'max_drawdown_pct': 0.0,
                'total_realized_pnl_usd': 0.0,
                'total_fees_usd': 0.0,
                'closed_trades': 0,
                'winning_trades': 0,
                'positions': {},
                'last_processed_bar_utc': {},
            }
        self.state['mode'] = 'LIVE' if self.live else 'DRY_RUN'

    @property
    def cfg(self) -> Dict[str, Any]:
        return self.state['config']

    def _append_jsonl(self, path: str, record: Dict[str, Any]) -> None:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + '\n')

    def _available_quote_for_buy(self, live_balances: Optional[Dict[str, Dict[str, float]]]) -> float:
        managed = max(0.0, float(self.state['managed_quote_cash']))
        if not self.live or live_balances is None:
            return managed
        quote = self.cfg['quote_ccy']
        acct_avail = float(live_balances.get(quote, {}).get('avail_bal', 0.0))
        # Leave a tiny 1-cent cushion against rounding/fee dust on OKX
        return max(0.0, min(managed, max(0.0, acct_avail - 0.01)))

    def compute_batch_allocations(
        self,
        candidates: List[Dict[str, Any]],
        avail_cash: float,
        slots_free: int,
        instruments: Dict[str, Dict[str, Any]],
        spot_books: Dict[str, Dict[str, float]],
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Compute Option-B inverse-volatility USD allocations for incoming LONG candidates.

        - If 2+ candidates enter simultaneously (e.g., Cycle 1 bootstrap of ETH + SOL),
          splits `avail_cash` by exact inverse volatility `w_i = (1 / ann_vol_i) / sum(1 / ann_vol)`,
          capped at `max_single_weight`.
        - If 1 candidate enters with 2+ slots still free, caps it at `single_slot_cap_weight`
          of total managed equity (default 60%, i.e., ~$3.00) so room remains for a 2nd signal.
        - Enforces OKX US `minSz * ask * min_notional_buffer` on every candidate; drops or
          re-allocates cleanly if a candidate cannot meet `minSz`.
        """
        if slots_free <= 0 or avail_cash <= 0 or not candidates:
            return []

        selected = candidates[:slots_free]
        quote = self.cfg['quote_ccy']
        min_notional_buf = float(self.cfg['min_notional_buffer'])
        max_order = float(self.cfg['max_single_order_usd'])

        # Filter out pairs missing live instruments or books
        viable = []
        for item in selected:
            inst_id = map_signal_symbol_to_spot(item['symbol'], quote)
            if inst_id not in instruments or inst_id not in spot_books:
                continue
            spec = instruments[inst_id]
            ask = float(spot_books[inst_id]['best_ask'])
            min_usd = float(spec['min_sz']) * ask * min_notional_buf
            viable.append((item, inst_id, min_usd))

        if not viable:
            return []

        # Single candidate while multiple slots remain free -> preserve cash for a 2nd slot
        if len(viable) == 1:
            item, _inst_id, min_usd = viable[0]
            if slots_free > 1:
                target = min(avail_cash, float(self.cfg['budget_usd']) * float(self.cfg['single_slot_cap_weight']))
                target = max(target, min(avail_cash, min_usd))
            else:
                target = avail_cash
            target = min(target, avail_cash, max_order)
            if target < min_usd:
                return []
            return [(item, round(target, 2))]

        # Multi-candidate batch: inverse-volatility weighted (exact mirror of $5M relative weights)
        inv_vols = []
        for item, _inst_id, _min_usd in viable:
            vol = float(item.get('ann_vol') or 0.5)
            inv_vols.append(1.0 / max(vol, 0.05))
        total_inv = sum(inv_vols)
        raw_weights = [w / total_inv for w in inv_vols]

        # Apply max_single_weight cap and renormalize
        cap = float(self.cfg['max_single_weight'])
        capped = [min(w, cap) for w in raw_weights]
        sum_capped = sum(capped)
        weights = [w / sum_capped for w in capped]

        allocs: List[Tuple[Dict[str, Any], float]] = []
        remaining = avail_cash
        for idx, (item, _inst_id, min_usd) in enumerate(viable):
            amt = min(remaining, avail_cash * weights[idx], max_order)
            # If slightly below min_usd but remaining cash can cover min_usd, bump to min_usd
            if amt < min_usd <= remaining:
                amt = min(min_usd, max_order)
            if amt >= min_usd:
                amt_rounded = round(amt, 2)
                if amt_rounded > remaining:
                    amt_rounded = math.floor(remaining * 100.0) / 100.0
                if amt_rounded >= min_usd:
                    allocs.append((item, amt_rounded))
                    remaining = max(0.0, remaining - amt_rounded)

        return allocs

    def _execute_sell(
        self,
        signal_symbol: str,
        inst_spec: Dict[str, Any],
        book: Dict[str, float],
        live_balances: Optional[Dict[str, Dict[str, float]]],
        now_utc: datetime,
        reason: str,
    ) -> Optional[Dict[str, Any]]:
        pos = self.state['positions'].get(signal_symbol)
        if not pos:
            return None

        inst_id = pos['inst_id']
        base_ccy = inst_spec['base_ccy']
        tracked_qty = float(pos['qty'])
        sell_qty_raw = tracked_qty
        if self.live and live_balances is not None:
            avail_base = float(live_balances.get(base_ccy, {}).get('avail_bal', 0.0))
            sell_qty_raw = min(tracked_qty, avail_base)

        sell_qty_dec = quantize_down(sell_qty_raw, inst_spec['lot_sz'])
        if sell_qty_dec < inst_spec['min_sz']:
            # Dust below OKX minimum sell size -> record skipped event and leave state clean
            return {
                'timestamp_utc': now_utc.isoformat(),
                'mode': 'LIVE' if self.live else 'DRY_RUN',
                'symbol': signal_symbol,
                'inst_id': inst_id,
                'action': 'SKIP_SELL_DUST',
                'tracked_qty': tracked_qty,
                'quantized_qty': float(sell_qty_dec),
                'min_sz': float(inst_spec['min_sz']),
                'reason': reason,
            }

        cl_ord_id = f"pypm5s{int(now_utc.timestamp())}{base_ccy.lower()}"[:32]
        ord_id = None
        if self.live:
            ord_type = self.cfg['order_type']
            px_str = None
            tgt_ccy = 'base_ccy' if ord_type == 'market' else None
            if ord_type in ('limit', 'ioc'):
                px_str = format_decimal(quantize_down(book['best_bid'], inst_spec['tick_sz']))
            resp = self.client.place_spot_order(
                inst_id=inst_id,
                side='sell',
                sz=format_decimal(sell_qty_dec),
                ord_type=ord_type,
                px=px_str,
                tgt_ccy=tgt_ccy,
                cl_ord_id=cl_ord_id,
            )
            ord_id = resp.get('ordId')
            details = self.client.wait_for_fill(inst_id, ord_id) if ord_id else {}
            filled_qty = float(details.get('accFillSz') or sell_qty_dec)
            fill_px = float(details.get('avgPx') or book['best_bid'])
            raw_fee = abs(float(details.get('fee') or 0.0))
            fee_ccy = (details.get('feeCcy') or self.cfg['quote_ccy']).upper()
            fee_usd = raw_fee if fee_ccy in ('USD', 'USDC', 'USDT') else raw_fee * fill_px
            gross_proceeds = filled_qty * fill_px
            net_proceeds = max(0.0, gross_proceeds - (raw_fee if fee_ccy == self.cfg['quote_ccy'] else 0.0))
        else:
            filled_qty = float(sell_qty_dec)
            fill_px = float(book['best_bid'])
            gross_proceeds = filled_qty * fill_px
            fee_usd = gross_proceeds * (float(self.cfg['estimated_fee_bps']) / 10_000.0)
            net_proceeds = max(0.0, gross_proceeds - fee_usd)

        self.state['positions'].pop(signal_symbol, None)
        entry_cost = float(pos['cost_basis_usd'])
        net_pnl = net_proceeds - entry_cost
        self.state['managed_quote_cash'] = float(self.state['managed_quote_cash']) + net_proceeds
        self.state['total_realized_pnl_usd'] = float(self.state['total_realized_pnl_usd']) + net_pnl
        self.state['total_fees_usd'] = float(self.state['total_fees_usd']) + fee_usd
        self.state['closed_trades'] += 1
        if net_pnl > 0:
            self.state['winning_trades'] += 1

        fill = {
            'timestamp_utc': now_utc.isoformat(),
            'mode': 'LIVE' if self.live else 'DRY_RUN',
            'symbol': signal_symbol,
            'inst_id': inst_id,
            'action': 'SELL_SPOT',
            'ord_id': ord_id,
            'entry_price': pos['entry_price'],
            'fill_price': round(fill_px, 6),
            'qty': filled_qty,
            'proceeds_usd': round(net_proceeds, 4),
            'fee_usd': round(fee_usd, 4),
            'net_pnl_usd': round(net_pnl, 4),
            'reason': reason,
        }
        self._append_jsonl(self.ledger_path, fill)
        return fill

    def _execute_buy(
        self,
        signal_symbol: str,
        notional_usd: float,
        inst_spec: Dict[str, Any],
        book: Dict[str, float],
        now_utc: datetime,
        meta_prob: float,
        reason: str,
    ) -> Optional[Dict[str, Any]]:
        inst_id = inst_spec['inst_id']
        ask = float(book['best_ask'])
        if ask <= 0 or notional_usd <= 0:
            return None

        est_base_dec = quantize_down(notional_usd / ask, inst_spec['lot_sz'])
        if est_base_dec < inst_spec['min_sz']:
            return {
                'timestamp_utc': now_utc.isoformat(),
                'mode': 'LIVE' if self.live else 'DRY_RUN',
                'symbol': signal_symbol,
                'inst_id': inst_id,
                'action': 'SKIP_BUY_BELOW_MIN_SZ',
                'requested_usd': round(notional_usd, 2),
                'est_qty': float(est_base_dec),
                'min_sz': float(inst_spec['min_sz']),
                'reason': reason,
            }

        cl_ord_id = f"pypm5b{int(now_utc.timestamp())}{inst_spec['base_ccy'].lower()}"[:32]
        ord_id = None
        if self.live:
            ord_type = self.cfg['order_type']
            if ord_type == 'market':
                resp = self.client.place_spot_order(
                    inst_id=inst_id,
                    side='buy',
                    sz=f'{notional_usd:.2f}',
                    ord_type='market',
                    tgt_ccy='quote_ccy',
                    cl_ord_id=cl_ord_id,
                )
            else:
                px_dec = quantize_down(ask, inst_spec['tick_sz'])
                resp = self.client.place_spot_order(
                    inst_id=inst_id,
                    side='buy',
                    sz=format_decimal(est_base_dec),
                    ord_type=ord_type,
                    px=format_decimal(px_dec),
                    cl_ord_id=cl_ord_id,
                )
            ord_id = resp.get('ordId')
            details = self.client.wait_for_fill(inst_id, ord_id) if ord_id else {}
            acc_fill_sz = float(details.get('accFillSz') or est_base_dec)
            fill_px = float(details.get('avgPx') or ask)
            raw_fee = abs(float(details.get('fee') or 0.0))
            fee_ccy = (details.get('feeCcy') or inst_spec['base_ccy']).upper()
            # OKX charges spot BUY fee in base currency -> subtract from net spendable coin balance
            net_qty = max(0.0, acc_fill_sz - (raw_fee if fee_ccy == inst_spec['base_ccy'] else 0.0))
            fee_usd = raw_fee * fill_px if fee_ccy == inst_spec['base_ccy'] else raw_fee
            spent_usd = acc_fill_sz * fill_px + (raw_fee if fee_ccy == self.cfg['quote_ccy'] else 0.0)
        else:
            fill_px = ask
            fee_rate = float(self.cfg['estimated_fee_bps']) / 10_000.0
            gross_qty = notional_usd / fill_px
            net_qty = float(quantize_down(gross_qty * (1.0 - fee_rate), inst_spec['lot_sz']))
            fee_usd = notional_usd * fee_rate
            spent_usd = notional_usd

        if net_qty <= 0:
            return None

        self.state['managed_quote_cash'] = max(0.0, float(self.state['managed_quote_cash']) - spent_usd)
        self.state['total_fees_usd'] = float(self.state['total_fees_usd']) + fee_usd
        self.state['positions'][signal_symbol] = {
            'symbol': signal_symbol,
            'inst_id': inst_id,
            'base_ccy': inst_spec['base_ccy'],
            'entry_utc': now_utc.isoformat(),
            'entry_price': round(fill_px, 6),
            'qty': net_qty,
            'cost_basis_usd': round(spent_usd, 4),
            'entry_fee_usd': round(fee_usd, 4),
            'meta_prob': round(meta_prob, 4),
            'reason': reason,
        }

        fill = {
            'timestamp_utc': now_utc.isoformat(),
            'mode': 'LIVE' if self.live else 'DRY_RUN',
            'symbol': signal_symbol,
            'inst_id': inst_id,
            'action': 'BUY_SPOT',
            'ord_id': ord_id,
            'fill_price': round(fill_px, 6),
            'qty': net_qty,
            'notional_usd': round(spent_usd, 4),
            'fee_usd': round(fee_usd, 4),
            'meta_prob': round(meta_prob, 4),
            'reason': reason,
        }
        self._append_jsonl(self.ledger_path, fill)
        return fill

    def process_signals(
        self,
        signal_radar: List[Dict[str, Any]],
        instruments: Dict[str, Dict[str, Any]],
        spot_books: Dict[str, Dict[str, float]],
        now_utc: datetime,
        live_balances: Optional[Dict[str, Dict[str, float]]] = None,
        mirror_5m_open_longs: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute long-only Spot exits and entries for unseen confirmed 1H bars.

        If `mirror_5m_open_longs` is provided (from `--sync-with-5m`), any managed spot
        position no longer LONG in the $5M simulator is also sold cleanly back to USDC.
        """
        fills: List[Dict[str, Any]] = []
        last_bars = self.state['last_processed_bar_utc']
        quote = self.cfg['quote_ccy']

        # 1) Exits first (frees USDC for any fresh entries on the same hour)
        for item in signal_radar:
            sym = item['symbol']
            bar_iso = item['bar_utc']
            if sym not in self.state['positions']:
                continue

            should_exit = False
            exit_reason = item['reason']
            if last_bars.get(sym) != bar_iso:
                sig = int(item['actionable_signal'])
                if sig == -1 and item['meta_pass']:
                    should_exit = True
                    exit_reason = f"BEAR_FLIP_{item['reason']}"

            if not should_exit and mirror_5m_open_longs is not None and sym not in mirror_5m_open_longs:
                should_exit = True
                exit_reason = 'SYNC_5M_LONG_CLOSED'

            if should_exit:
                inst_id = map_signal_symbol_to_spot(sym, quote)
                if inst_id in instruments and inst_id in spot_books:
                    fl = self._execute_sell(
                        signal_symbol=sym,
                        inst_spec=instruments[inst_id],
                        book=spot_books[inst_id],
                        live_balances=live_balances,
                        now_utc=now_utc,
                        reason=exit_reason,
                    )
                    if fl:
                        fills.append(fl)

        # Refresh live quote balance if any sell occurred in LIVE mode
        if self.live and any(f.get('action') == 'SELL_SPOT' for f in fills):
            live_balances = self.client.get_trading_balances()

        # 2) New LONG entries ranked by highest meta-labeling P(win)
        candidates = []
        for item in signal_radar:
            sym = item['symbol']
            bar_iso = item['bar_utc']
            if last_bars.get(sym) == bar_iso:
                continue
            if sym in self.state['positions']:
                continue
            sig = int(item['actionable_signal'])
            if sig == 1 and item['meta_pass']:
                candidates.append(item)

        candidates.sort(key=lambda x: float(x['meta_prob']), reverse=True)
        slots_free = max(0, int(self.cfg['max_active_positions']) - len(self.state['positions']))
        avail_cash = self._available_quote_for_buy(live_balances)

        allocs = self.compute_batch_allocations(
            candidates=candidates,
            avail_cash=avail_cash,
            slots_free=slots_free,
            instruments=instruments,
            spot_books=spot_books,
        )
        for item, notional_usd in allocs:
            sym = item['symbol']
            inst_id = map_signal_symbol_to_spot(sym, quote)
            fl = self._execute_buy(
                signal_symbol=sym,
                notional_usd=notional_usd,
                inst_spec=instruments[inst_id],
                book=spot_books[inst_id],
                now_utc=now_utc,
                meta_prob=float(item['meta_prob']),
                reason=item['reason'],
            )
            if fl:
                fills.append(fl)

        # Mark bars processed for idempotency
        for item in signal_radar:
            last_bars[item['symbol']] = item['bar_utc']

        return fills

    def mark_to_market(self, spot_books: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        quote = self.cfg['quote_ccy']
        positions_view = []
        market_value = 0.0
        unrealized = 0.0

        for sym, pos in self.state['positions'].items():
            inst_id = pos.get('inst_id') or map_signal_symbol_to_spot(sym, quote)
            mid = float(spot_books.get(inst_id, {}).get('mid_price', pos['entry_price']))
            val = float(pos['qty']) * mid
            upnl = val - float(pos['cost_basis_usd'])
            ret_pct = ((val / float(pos['cost_basis_usd'])) - 1.0) * 100.0 if pos['cost_basis_usd'] > 0 else 0.0
            market_value += val
            unrealized += upnl
            positions_view.append(
                {
                    'symbol': sym,
                    'inst_id': inst_id,
                    'side': 'LONG',
                    'entry_utc': pos['entry_utc'],
                    'entry_price': round(float(pos['entry_price']), 6),
                    'mark_price': round(mid, 6),
                    'qty': round(float(pos['qty']), 8),
                    'cost_basis_usd': round(float(pos['cost_basis_usd']), 4),
                    'market_value_usd': round(val, 4),
                    'unrealized_pnl_usd': round(upnl, 4),
                    'return_pct': round(ret_pct, 3),
                    'meta_prob': pos.get('meta_prob'),
                }
            )

        cash = float(self.state['managed_quote_cash'])
        total_eq = cash + market_value
        if total_eq > float(self.state['peak_equity_usd']):
            self.state['peak_equity_usd'] = total_eq
        peak = float(self.state['peak_equity_usd'])
        dd_pct = max(0.0, 1.0 - (total_eq / peak)) if peak > 0 else 0.0
        if dd_pct > float(self.state['max_drawdown_pct']):
            self.state['max_drawdown_pct'] = dd_pct

        return {
            'total_equity_usd': total_eq,
            'quote_cash_usd': cash,
            'positions_value_usd': market_value,
            'unrealized_pnl_usd': unrealized,
            'current_drawdown_pct': dd_pct,
            'max_drawdown_pct': float(self.state['max_drawdown_pct']),
            'open_positions': positions_view,
        }

    def finalize_cycle(
        self,
        spot_books: Dict[str, Dict[str, float]],
        signal_radar: List[Dict[str, Any]],
        cycle_fills: List[Dict[str, Any]],
        now_utc: datetime,
        source_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.state['last_updated_utc'] = now_utc.isoformat()
        self.state['cycles_completed'] += 1
        mtm = self.mark_to_market(spot_books)

        initial = float(self.cfg['budget_usd'])
        ret_pct = ((mtm['total_equity_usd'] / initial) - 1.0) * 100.0 if initial > 0 else 0.0
        win_rate = (
            self.state['winning_trades'] / self.state['closed_trades']
            if self.state['closed_trades'] > 0
            else None
        )

        snapshot = {
            'timestamp_utc': now_utc.isoformat(),
            'mode': 'LIVE' if self.live else 'DRY_RUN',
            'cycle_number': self.state['cycles_completed'],
            'config': self.cfg,
            'portfolio': {
                'initial_budget_usd': initial,
                'total_equity_usd': round(mtm['total_equity_usd'], 4),
                'quote_cash_usd': round(mtm['quote_cash_usd'], 4),
                'positions_value_usd': round(mtm['positions_value_usd'], 4),
                'total_return_pct': round(ret_pct, 4),
                'unrealized_pnl_usd': round(mtm['unrealized_pnl_usd'], 4),
                'realized_pnl_usd': round(float(self.state['total_realized_pnl_usd']), 4),
                'total_fees_usd': round(float(self.state['total_fees_usd']), 4),
                'max_drawdown_pct': round(mtm['max_drawdown_pct'] * 100.0, 4),
                'open_positions_count': len(mtm['open_positions']),
                'closed_trades': self.state['closed_trades'],
                'win_rate': round(win_rate, 4) if win_rate is not None else None,
            },
            'open_positions': mtm['open_positions'],
            'cycle_fills': cycle_fills,
            'source_meta': source_meta or {},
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
                'mode': snapshot['mode'],
                'cycle': snapshot['cycle_number'],
                'total_equity_usd': snapshot['portfolio']['total_equity_usd'],
                'quote_cash_usd': snapshot['portfolio']['quote_cash_usd'],
                'positions_value_usd': snapshot['portfolio']['positions_value_usd'],
                'open_positions': snapshot['portfolio']['open_positions_count'],
            },
        )
        return snapshot


def plan_holdings_conversion_to_quote(
    balances: Dict[str, Dict[str, float]],
    instruments: Dict[str, Dict[str, Any]],
    spot_books: Dict[str, Dict[str, float]],
    target_quote_usd: float = 5.0,
    quote_ccy: str = 'USDC',
    source_assets: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Plan exact Spot market sells from existing holdings (e.g. `DOGS`, `DOGE`) to reach
    `target_quote_usd` in `quote_ccy` without touching coins not listed in `source_assets`.
    """
    quote = quote_ccy.upper()
    current_quote = float(balances.get(quote, {}).get('avail_bal', 0.0))
    shortfall = max(0.0, float(target_quote_usd) - current_quote)
    if shortfall <= 0.01:
        return []

    sources = [s.upper() for s in (source_assets or ['DOGS', 'DOGE'])]
    plan: List[Dict[str, Any]] = []
    remaining = shortfall * 1.01  # 1% buffer for spread/fees

    for base in sources:
        if remaining <= 0.05:
            break
        inst_id = f'{base}-{quote}'
        if inst_id not in instruments or inst_id not in spot_books:
            continue
        avail = float(balances.get(base, {}).get('avail_bal', 0.0))
        bid = float(spot_books[inst_id]['best_bid'])
        if avail <= 0 or bid <= 0:
            continue
        spec = instruments[inst_id]
        desired_qty = min(avail, remaining / bid)
        qty_dec = quantize_down(desired_qty, spec['lot_sz'])
        if qty_dec < spec['min_sz']:
            continue
        est_usd = float(qty_dec) * bid
        plan.append(
            {
                'inst_id': inst_id,
                'base_ccy': base,
                'quote_ccy': quote,
                'side': 'sell',
                'sell_qty': format_decimal(qty_dec),
                'est_bid': bid,
                'est_proceeds_usd': round(est_usd, 4),
            }
        )
        remaining = max(0.0, remaining - est_usd)

    return plan
