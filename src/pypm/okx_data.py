"""
Zero-key OKX v5 public market data client mirroring `vhomesai/imqbd-frontend/src/api/okxPublic.js`.

Supports:
- Live L2 order book snapshots (`/api/v5/market/books?sz=5`) for mid price, spread (bps),
  and top-5 depth (USD)
- Paginated OHLCV historical candles (`/api/v5/market/candles` & `/api/v5/market/history-candles`)
  saved in `pypm`-compatible CSV format (`date,open,close,low,high,volume`)
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

import pandas as pd

from pypm import data_io

OKX_BASE_URL = 'https://www.okx.com'
OKX_DEFAULT_PAIRS = ['BTC-USDT', 'ETH-USDT']
OKX_MULTI_PAIRS = ['BTC-USDT', 'ETH-USDT', 'SOL-USDT', 'XRP-USDT', 'DOGE-USDT', 'AVAX-USDT']
OKX_DATA_DIR = os.path.join(data_io.DATA_DIR, 'okx')
OKX_FUNDING_DIR = os.path.join(OKX_DATA_DIR, 'funding')


def _okx_get(path: str, params: Dict[str, str], timeout: int = 15) -> dict:
    query = urllib.parse.urlencode(params)
    url = f'{OKX_BASE_URL}{path}?{query}'
    req = urllib.request.Request(
        url,
        headers={'User-Agent': 'pypm-okx-client/1.0', 'Accept': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode('utf-8'))
    if payload.get('code') != '0':
        raise RuntimeError(f"OKX API error {payload.get('code')}: {payload.get('msg')}")
    return payload


def fetch_okx_order_book(inst_id: str = 'BTC-USDT', sz: int = 5) -> Dict[str, float]:
    """Fetch live OKX v5 L2 order book snapshot (identical metrics to okxPublic.js)."""
    payload = _okx_get('/api/v5/market/books', {'instId': inst_id, 'sz': str(sz)})
    data = payload.get('data') or []
    if not data:
        raise RuntimeError(f'Empty order book returned for {inst_id}')
    book = data[0]
    bids = [(float(px), float(qty)) for px, qty, *_ in book.get('bids', [])]
    asks = [(float(px), float(qty)) for px, qty, *_ in book.get('asks', [])]
    if not bids or not asks:
        raise RuntimeError(f'Missing bids/asks for {inst_id}')

    best_bid = bids[0][0]
    best_ask = asks[0][0]
    mid_price = (best_bid + best_ask) / 2.0
    spread_usd = max(0.0, best_ask - best_bid)
    spread_bps = (spread_usd / mid_price) * 10_000.0 if mid_price > 0 else 0.0
    bid_depth_usd = sum(px * qty for px, qty in bids)
    ask_depth_usd = sum(px * qty for px, qty in asks)

    return {
        'inst_id': inst_id,
        'best_bid': best_bid,
        'best_ask': best_ask,
        'mid_price': mid_price,
        'spread_usd': spread_usd,
        'spread_bps': spread_bps,
        'bid_depth_usd': bid_depth_usd,
        'ask_depth_usd': ask_depth_usd,
        'top5_depth_usd': bid_depth_usd + ask_depth_usd,
        'timestamp_ms': int(book.get('ts', int(time.time() * 1000))),
    }


def fetch_okx_candles(
    inst_id: str = 'BTC-USDT',
    bar: str = '1D',
    total_bars: int = 1200,
) -> pd.DataFrame:
    """
    Fetch paginated historical OHLCV candles from OKX v5 public API.
    Returns a date-indexed DataFrame with columns: open, high, low, close, volume, vol_ccy_quote.
    """
    rows: List[List[str]] = []
    seen_ts = set()
    after: Optional[str] = None

    # First batch from /market/candles (most recent), then /market/history-candles backwards
    while len(rows) < total_bars:
        batch_limit = min(100, total_bars - len(rows))
        endpoint = '/api/v5/market/candles' if after is None else '/api/v5/market/history-candles'
        params = {'instId': inst_id, 'bar': bar, 'limit': str(batch_limit)}
        if after is not None:
            params['after'] = after

        payload = _okx_get(endpoint, params)
        batch = payload.get('data') or []
        if not batch:
            break

        added = 0
        for row in batch:
            ts = row[0]
            if ts not in seen_ts:
                seen_ts.add(ts)
                rows.append(row)
                added += 1

        if added == 0:
            break
        after = batch[-1][0]
        time.sleep(0.12)

    if not rows:
        raise RuntimeError(f'No candles returned for {inst_id} ({bar})')

    records = []
    for r in rows:
        # OKX candle schema: [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
        ts_ms = int(r[0])
        records.append(
            {
                'date': pd.to_datetime(ts_ms, unit='ms', utc=True).tz_localize(None),
                'open': float(r[1]),
                'high': float(r[2]),
                'low': float(r[3]),
                'close': float(r[4]),
                'volume': float(r[5]),
                'quote_volume': float(r[7]) if len(r) > 7 else float(r[5]) * float(r[4]),
            }
        )

    df = pd.DataFrame(records).set_index('date').sort_index()
    df = df[~df.index.duplicated(keep='last')]
    return df


def download_okx_dataset(
    pairs: Optional[List[str]] = None,
    bar: str = '1D',
    total_bars: int = 1200,
    output_dir: str = OKX_DATA_DIR,
) -> Dict[str, pd.DataFrame]:
    """Download OKX OHLCV CSVs in `pypm` format (`date,open,close,low,high,volume,quote_volume`)."""
    pairs = pairs or OKX_DEFAULT_PAIRS
    os.makedirs(output_dir, exist_ok=True)
    result: Dict[str, pd.DataFrame] = {}

    for inst_id in pairs:
        df = fetch_okx_candles(inst_id=inst_id, bar=bar, total_bars=total_bars)
        out_path = os.path.join(output_dir, f'{inst_id}.csv')
        df[['open', 'close', 'low', 'high', 'volume', 'quote_volume']].to_csv(out_path)
        result[inst_id] = df

    return result


def load_okx_matrix(
    pairs: Optional[List[str]] = None,
    attr: str = 'close',
    data_dir: str = OKX_DATA_DIR,
) -> pd.DataFrame:
    """Load downloaded OKX CSVs into a symbol-columned DataFrame aligned on date."""
    pairs = pairs or OKX_DEFAULT_PAIRS
    frames = []
    for sym in pairs:
        path = os.path.join(data_dir, f'{sym}.csv')
        if not os.path.isfile(path):
            raise FileNotFoundError(f'Missing OKX CSV: {path}. Run download_okx_dataset() first.')
        df = pd.read_csv(path, parse_dates=['date'], index_col='date')
        frames.append(df[[attr]].rename(columns={attr: sym}))
    return pd.concat(frames, axis=1, sort=True)


def fetch_okx_funding_history(
    inst_id: str = 'BTC-USDT-SWAP',
    total_records: int = 2200,
) -> pd.DataFrame:
    """
    Fetch paginated 8-hour realized perpetual swap funding rates from OKX v5 public API
    (`/api/v5/public/funding-rate-history`). Positive rate => longs pay shorts.
    """
    rows: List[dict] = []
    seen_ts = set()
    after: Optional[str] = None

    while len(rows) < total_records:
        batch_limit = min(100, total_records - len(rows))
        params = {'instId': inst_id, 'limit': str(batch_limit)}
        if after is not None:
            params['after'] = after

        payload = _okx_get('/api/v5/public/funding-rate-history', params)
        batch = payload.get('data') or []
        if not batch:
            break

        added = 0
        for item in batch:
            ts = item.get('fundingTime')
            if ts and ts not in seen_ts:
                seen_ts.add(ts)
                rate_str = item.get('realizedRate') or item.get('fundingRate') or '0'
                rows.append(
                    {
                        'date': pd.to_datetime(int(ts), unit='ms', utc=True).tz_localize(None),
                        'funding_rate': float(rate_str),
                    }
                )
                added += 1

        if added == 0:
            break
        after = batch[-1]['fundingTime']
        time.sleep(0.11)

    if not rows:
        raise RuntimeError(f'No funding history returned for {inst_id}')

    df = pd.DataFrame(rows).set_index('date').sort_index()
    return df[~df.index.duplicated(keep='last')]


def download_okx_funding_dataset(
    pairs: Optional[List[str]] = None,
    total_records: int = 2200,
    output_dir: str = OKX_FUNDING_DIR,
) -> Dict[str, pd.DataFrame]:
    """Download 8-hour realized SWAP funding rates for spot/perp pairs (`BTC-USDT` -> `BTC-USDT-SWAP`)."""
    pairs = pairs or OKX_MULTI_PAIRS
    os.makedirs(output_dir, exist_ok=True)
    result: Dict[str, pd.DataFrame] = {}

    for pair in pairs:
        swap_id = pair if pair.endswith('-SWAP') else f'{pair}-SWAP'
        df = fetch_okx_funding_history(inst_id=swap_id, total_records=total_records)
        out_path = os.path.join(output_dir, f'{pair}.csv')
        df[['funding_rate']].to_csv(out_path)
        result[pair] = df

    return result


def load_okx_funding_matrix(
    pairs: Optional[List[str]] = None,
    target_index: Optional[pd.DatetimeIndex] = None,
    freq: str = '1D',
    data_dir: str = OKX_FUNDING_DIR,
    backfill_mean: bool = False,
) -> pd.DataFrame:
    """
    Load OKX 8-hour funding rates aligned to `target_index`:
    - `freq='1D'`: sums the three 8-hour settlements per calendar day and aligns by calendar date
    - `freq='1H'`: aligns exact 8-hour settlement timestamps onto hourly bars (0.0 on non-settlement hours)
    - `backfill_mean=True`: for `1D`, fills dates prior to OKX's ~100-day public funding window with each
      pair's empirical realized mean daily funding rate so multi-year perp backtests include realistic carry.
    """
    pairs = pairs or OKX_MULTI_PAIRS
    frames = []
    for sym in pairs:
        path = os.path.join(data_dir, f'{sym}.csv')
        if not os.path.isfile(path):
            raise FileNotFoundError(f'Missing OKX funding CSV: {path}')
        df = pd.read_csv(path, parse_dates=['date'], index_col='date')
        s = df['funding_rate']
        if freq == '1D':
            s = s.resample('1D').sum()
        frames.append(s.rename(sym))

    mat = pd.concat(frames, axis=1, sort=True)
    col_means = mat.mean(axis=0).fillna(0.0)
    mat = mat.fillna(0.0)
    if target_index is not None:
        if freq == '1D':
            # OKX daily candle timestamps sit at 16:00 UTC; match by calendar date
            date_map = mat.copy()
            date_map.index = date_map.index.normalize()
            aligned = date_map.reindex(target_index.normalize())
            if backfill_mean:
                aligned = aligned.fillna(col_means)
            else:
                aligned = aligned.fillna(0.0)
            aligned.index = target_index
            return aligned
        return mat.reindex(target_index).fillna(0.0)
    return mat


if __name__ == '__main__':
    print('Fetching live OKX L2 books5 snapshots...')
    for pair in OKX_DEFAULT_PAIRS:
        snap = fetch_okx_order_book(pair)
        print(
            f"  {pair}: mid=${snap['mid_price']:,.2f} | "
            f"spread={snap['spread_bps']:.3f} bps | "
            f"top5_depth=${snap['top5_depth_usd']:,.0f}"
        )

    print('\nDownloading historical daily candles (BTC-USDT, ETH-USDT)...')
    dfs = download_okx_dataset(OKX_DEFAULT_PAIRS, bar='1D', total_bars=1460)
    for pair, df in dfs.items():
        print(f'  {pair}: {len(df)} daily bars ({df.index.min().date()} -> {df.index.max().date()})')
