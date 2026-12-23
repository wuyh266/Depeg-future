"""Reusable CCXT pagination for one-minute spot candles."""

import ccxt


MINUTE_MS = 60_000


def make_exchange(exchange_id, proxies=None, *, spot_only=False):
    options = {"enableRateLimit": True, "timeout": 15_000}
    if proxies:
        options["proxies"] = proxies
    if exchange_id in ("okx", "gateio") and spot_only:
        options["options"] = {"fetchMarkets": {"types": ["spot"]}}
    return getattr(ccxt, exchange_id)(options)


def iter_minute_rows(exchange, symbol, start_ms, end_ms, *, confirmed=False):
    """Yield (opening_ms, OHLCV values) in the half-open time range.

    Confirmed mode uses the raw exchange data to exclude unfinished candles.
    """
    if confirmed:
        adapters = {"okx": _iter_okx_confirmed, "kraken": _iter_kraken_confirmed, "gateio": _iter_gate_confirmed}
        if exchange.id not in adapters:
            raise ValueError(f"不支持此交易所的收盘状态校验: {exchange.id}")
        yield from adapters[exchange.id](exchange, symbol, start_ms, end_ms)
        return

    cursor = start_ms
    while cursor < end_ms:
        page = exchange.fetch_ohlcv(symbol, timeframe="1m", since=cursor, limit=300)
        if not page:
            return
        for row in sorted(page, key=lambda row: row[0]):
            if cursor <= row[0] < end_ms:
                yield row[0], row[1:6]
        last = max(row[0] for row in page)
        if last < cursor:
            return
        cursor = last + MINUTE_MS


def _spot_market(exchange, symbol):
    exchange.load_markets()
    market = exchange.market(symbol)
    base, quote = symbol.split("/")
    if not market.get("spot") or (market.get("base"), market.get("quote")) != (base, quote) or market.get("active") is False:
        raise ValueError(f"{exchange.id} 现货交易对不匹配或已停用: {symbol}")
    return market


def _iter_okx_confirmed(exchange, symbol, start_ms, end_ms):
    market = _spot_market(exchange, symbol)
    # With at most 100 possible opens per window, requesting the preceding
    # 100 rows covers it even if the exchange skips minutes with no data.
    page_minutes = 100
    step = page_minutes * MINUTE_MS
    recent_cutoff = exchange.milliseconds() - 20 * 60 * MINUTE_MS
    for first in range(start_ms, end_ms, step):
        stop = min(first + step, end_ms)
        fetch_page = (exchange.public_get_market_candles if first >= recent_cutoff
                      else exchange.public_get_market_history_candles)
        response = fetch_page({
            "instId": market["id"], "bar": "1m", "after": str(stop - 1), "limit": str(page_minutes),
        })
        if response.get("code") != "0" or not isinstance(response.get("data"), list):
            raise ValueError("OKX 返回了无效的 K 线响应")
        rows = {}
        for row in response["data"]:
            if not isinstance(row, list) or len(row) != 9 or row[8] not in ("0", "1"):
                raise ValueError("OKX 返回了无效的 K 线格式或收盘状态")
            if not isinstance(row[0], str) or not row[0].isascii() or not row[0].isdigit():
                raise ValueError("OKX 返回了无效的 K 线开盘时间")
            stamp = int(row[0])
            if first <= stamp < stop and row[8] == "1":
                values = row[1:6]
                if stamp in rows and rows[stamp] != values:
                    raise ValueError(f"OKX 返回了相同开盘时间的冲突记录: {stamp}")
                rows[stamp] = values
        yield from sorted(rows.items())


def _iter_kraken_confirmed(exchange, symbol, start_ms, end_ms):
    market = _spot_market(exchange, symbol)
    response = exchange.public_get_ohlc({"pair": market["id"], "interval": 1, "since": start_ms // 1000})
    result = response.get("result")
    if response.get("error") or not isinstance(result, dict) or not isinstance(result.get(market["id"]), list):
        raise ValueError("Kraken 返回了无效的 K 线响应")
    # Kraken documents that the final entry is the current uncommitted candle.
    rows = {}
    for row in result[market["id"]][:-1]:
        if (not isinstance(row, list) or len(row) != 8
                or not (type(row[0]) is int and row[0] >= 0
                        or isinstance(row[0], str) and row[0].isascii() and row[0].isdigit())):
            raise ValueError("Kraken 返回了无效的 K 线格式")
        stamp = int(row[0]) * 1000
        if start_ms <= stamp < end_ms:
            values = row[1:5] + [row[6]]
            if stamp in rows and rows[stamp] != values:
                raise ValueError("Kraken 返回了相同开盘时间的冲突记录")
            rows[stamp] = values
    yield from sorted(rows.items())


def _iter_gate_confirmed(exchange, symbol, start_ms, end_ms):
    market = _spot_market(exchange, symbol)
    step = 1_000 * MINUTE_MS
    for first in range(start_ms, end_ms, step):
        stop = min(first + step, end_ms)
        response = exchange.public_spot_get_candlesticks({
            "currency_pair": market["id"], "interval": "1m",
            "from": first // 1000, "to": (stop - 1) // 1000,
        })
        if not isinstance(response, list):
            raise ValueError("Gate 返回了无效的 K 线响应")
        rows = {}
        for row in response:
            if (not isinstance(row, list) or len(row) != 8 or row[7] not in ("true", "false")
                    or not isinstance(row[0], str) or not row[0].isascii() or not row[0].isdigit()):
                raise ValueError("Gate 返回了无效的 K 线格式或收盘状态")
            stamp = int(row[0]) * 1000
            if first <= stamp < stop and row[7] == "true":
                values = [row[5], row[3], row[4], row[2], row[6]]
                if stamp in rows and rows[stamp] != values:
                    raise ValueError("Gate 返回了相同开盘时间的冲突记录")
                rows[stamp] = values
        yield from sorted(rows.items())
