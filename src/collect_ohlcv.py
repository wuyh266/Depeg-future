"""Collect closed spot one-minute candles from supported public exchanges."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import logging
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
import time
from uuid import uuid4

import ccxt

if __package__:
    from .ohlcv_pages import MINUTE_MS, iter_minute_rows, make_exchange
else:
    from ohlcv_pages import MINUTE_MS, iter_minute_rows, make_exchange


INTERVAL = "1m"
SUPPORTED_EXCHANGES = ("okx", "kraken", "gateio")


@dataclass(frozen=True)
class Market:
    base: str
    quote: str
    exchange: str = "okx"

    @property
    def symbol(self):
        return f"{self.base}/{self.quote}"

    @property
    def asset_id(self):
        return f"ccxt.{self.base.lower()}-{self.quote.lower()}"

    @property
    def source(self):
        return f"ccxt:{self.exchange}"

    @property
    def file_prefix(self):
        return f"{self.exchange}_{self.base.lower()}-{self.quote.lower()}_1m_"


DEFAULT_MARKET = Market("USDC", "USDT")
LIVE_MARKETS = (
    DEFAULT_MARKET, Market("USDT", "USD"), Market("PYUSD", "USDT"),
    Market("RLUSD", "USDT"), Market("USD1", "USDT"), Market("USDG", "USDT"),
    Market("USDS", "USDT"), Market("DAI", "USD", "kraken"), Market("EURC", "EUR", "kraken"),
    Market("USDY", "USDT", "gateio"), Market("USTC", "USDT", "gateio"),
)
MAX_BATCH_MS = 1_440 * MINUTE_MS
LOOKBACK_MS = 2 * MINUTE_MS
CLOSE_DELAY_SECONDS = 5
COLUMNS = ("timestamp", "datetime", "open", "high", "low", "close", "volume", "exchange")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
LOG = logging.getLogger("ohlcv")


def parse_markets(value):
    markets = []
    for entry in value.split(","):
        exchange, separator, symbol = entry.strip().partition(":")
        symbol = (symbol if separator else exchange).upper()
        if not re.fullmatch(r"[A-Z0-9]{1,20}/[A-Z0-9]{1,16}", symbol):
            raise argparse.ArgumentTypeError("交易对格式为 BASE/QUOTE 或交易所:BASE/QUOTE，多个交易对以逗号分隔")
        if separator:
            exchange = exchange.lower()
        else:
            exchange = next((m.exchange for m in LIVE_MARKETS if m.symbol == symbol), "okx")
        if exchange not in SUPPORTED_EXCHANGES:
            raise argparse.ArgumentTypeError(f"不支持的交易所: {exchange}")
        market = Market(*symbol.split("/"), exchange)
        if market.base == market.quote or market in markets:
            raise argparse.ArgumentTypeError(f"无效或重复交易对: {symbol}")
        markets.append(market)
    return markets


def utc_label(stamp_ms):
    return (EPOCH + timedelta(milliseconds=stamp_ms)).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_utc(value):
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            value += "T00:00:00+00:00"
        stamp = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        if stamp.tzinfo is None or stamp < EPOCH or stamp.second or stamp.microsecond:
            raise ValueError
        millis = int((stamp - EPOCH).total_seconds()) * 1000
        if millis % MINUTE_MS:
            raise ValueError
        return millis
    except (ValueError, OverflowError):
        raise argparse.ArgumentTypeError("请填写带时区且对齐整分钟的时间，如 2026-11-10T00:00:00Z") from None


def decimal_text(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,20}(?:\.[0-9]{1,40})?", value):
        raise ValueError("价格和成交量必须是非负十进制数字")
    value = value.rstrip("0").rstrip(".") if "." in value else value
    if "." in value and len(value.split(".")[1]) > 18:
        raise ValueError("价格和成交量最多保留 18 位小数")
    return format(Decimal(value), "f")


def fetch_batch(exchange, start_ms, end_ms, market=DEFAULT_MARKET):
    if exchange.id != market.exchange:
        raise ValueError("采集交易所与资产来源不一致")
    rows = []
    next_expected = start_ms
    for stamp, values in iter_minute_rows(exchange, market.symbol, start_ms, end_ms, confirmed=True):
        try:
            if stamp % MINUTE_MS:
                raise ValueError("开盘时间未对齐整分钟")
            cleaned = tuple(decimal_text(value) for value in values)
            op, high, low, close = map(Decimal, cleaned[:4])
            if not (0 < low <= min(op, close) <= max(op, close) <= high):
                raise ValueError("开盘价、最高价、最低价和收盘价不一致")
        except ValueError as error:
            raise ValueError(f"{utc_label(stamp)} 的 K 线校验失败: {error}") from error
        log_gap(next_expected, stamp, market)
        next_expected = stamp + MINUTE_MS
        rows.append((stamp // 1000, utc_label(stamp), *cleaned, market.exchange))
    log_gap(next_expected, end_ms, market)
    LOG.info("%s %s %s [%s, %s) 收到 %d 根已收盘 K 线",
             market.exchange, market.symbol, INTERVAL, utc_label(start_ms), utc_label(end_ms), len(rows))
    return rows


def log_gap(start_ms, end_ms, market=DEFAULT_MARKET):
    if start_ms < end_ms:
        LOG.warning("%s %s 缺少 %d 根 K 线 [%s, %s)，保留缺口，可用 --start/--end 补抓",
                    market.exchange, market.symbol, (end_ms - start_ms) // MINUTE_MS, utc_label(start_ms), utc_label(end_ms))


def sync_directory(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def save_batch(directory, rows, market=DEFAULT_MARKET):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{market.file_prefix}{rows[0][0]:012d}_{rows[-1][0]:012d}_{uuid4().hex}.csv"
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                dir=directory, prefix=market.file_prefix, suffix=".tmp",
                                delete=False) as output:
            temporary = Path(output.name)
            writer = csv.writer(output)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
        sync_directory(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    LOG.info("已保存 %d 根 K 线: %s", len(rows), path)


class Importer:
    """CLI boundary for the next step: a precompiled Go importer."""

    def __init__(self, binary, pending, market=DEFAULT_MARKET, *, auto_detect=False):
        if not binary.is_file():
            raise ValueError(f"找不到 Go 导入工具: {binary}")
        self.binary = str(binary.absolute())
        self.pending = pending
        self.market = market
        self.auto_detect = auto_detect

    def latest(self):
        result = subprocess.run(
            [self.binary, "-latest-open-time", "-asset-id", self.market.asset_id, "-source", self.market.source, "-interval", INTERVAL],
            check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8", timeout=30,
        ).stdout.strip()
        if not result:
            return None
        try:
            return parse_utc(result)
        except argparse.ArgumentTypeError as error:
            raise ValueError("导入工具返回的最新开盘时间无效") from error

    def flush(self):
        for path in sorted(self.pending.glob(f"{self.market.file_prefix}*.csv")):
            command = [self.binary, "-file", str(path), "-asset-id", self.market.asset_id, "-symbol", self.market.base,
                       "-quote", self.market.quote, "-source", "ccxt", "-interval", INTERVAL, "-timezone", "UTC", "-anchor="]
            if self.auto_detect:
                command.append("-auto-detect")
            try:
                subprocess.run(command, check=True, timeout=120)
            except (OSError, subprocess.SubprocessError):
                LOG.error("入库失败，待处理批次已保留: %s", path)
                raise
            path.unlink()
            sync_directory(self.pending)
            LOG.info("入库成功: %s", path.name)


def run_round(exchange, args, importer=None, *, now_ms=None, market=DEFAULT_MARKET):
    if importer is not None and importer.market != market:
        raise ValueError("采集交易对与导入资产不一致")
    if importer is not None:
        importer.flush()
    now_ms = time.time_ns() // 1_000_000 if now_ms is None else now_ms
    cutoff = now_ms // MINUTE_MS * MINUTE_MS
    fixed = args.start is not None
    if fixed:
        start, end = args.start, min(args.end, cutoff)
    elif importer is None:
        start, end = cutoff - 10 * MINUTE_MS, cutoff
    else:
        latest = importer.latest()
        if latest is None:
            if args.bootstrap_from is None:
                raise ValueError("数据库没有这条行情，请用 --bootstrap-from 指定首次采集起点")
            start = args.bootstrap_from
        else:
            if latest >= cutoff:
                raise ValueError("数据库最新开盘时间尚未收盘，请核对数据库记录和服务器时钟")
            floor = args.bootstrap_from if args.bootstrap_from is not None and args.bootstrap_from <= latest else 0
            start = max(floor, latest - LOOKBACK_MS)
            LOG.info("%s %s 数据库最新开盘时间: %s", market.exchange, market.symbol, utc_label(latest))
        if market.exchange == "kraken" and start < cutoff - 720 * MINUTE_MS:
            available = cutoff - 720 * MINUTE_MS
            log_gap(start, available, market)
            LOG.warning("Kraken 分钟接口仅保留最近约 720 根已收盘记录，改从可用窗口继续")
            start = available
        end = min(cutoff, start + MAX_BATCH_MS)
    if start >= end:
        LOG.info("指定起点还没有已收盘的 K 线: %s", utc_label(start))
        return False

    rows = []
    for first in range(start, end, MAX_BATCH_MS):
        rows = fetch_batch(exchange, first, min(first + MAX_BATCH_MS, end), market)
        if rows:
            save_batch(importer.pending if importer is not None else args.output_dir, rows, market)
            if importer is not None:
                importer.flush()
    # If the batch advanced the database and backlog remains, catch up now.
    return bool(importer is not None and not fixed and end < cutoff and rows
                and (latest is None or rows[-1][0] * 1000 > latest))


def collect_markets(exchanges, args, jobs):
    catch_up = False
    succeeded = 0
    for market, importer in jobs:
        try:
            catch_up |= run_round(exchanges[market.exchange], args, importer, market=market)
            succeeded += 1
        except (ccxt.BaseError, ValueError, OSError, subprocess.SubprocessError) as error:
            LOG.error("%s %s 采集或入库失败: %s", market.exchange, market.symbol, error)
    return catch_up, succeeded


def main(argv=None):
    parser = argparse.ArgumentParser(description="采集 OKX、Kraken 和 Gate 现货已收盘的 1 分钟 K 线")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="运行一轮；未指定导入工具时只保存 CSV")
    mode.add_argument("--loop", action="store_true", help="持续采集；需要新版 Go 导入工具")
    parser.add_argument("--symbols", type=parse_markets, help="逗号分隔交易对，可用 kraken:DAI/USD 指定来源；单轮默认 USDC/USDT，循环默认所有内置交易对")
    parser.add_argument("--start", type=parse_utc, help="固定区间起点（包含），例如 2026-11-09T00:00:00Z")
    parser.add_argument("--end", type=parse_utc, help="固定区间终点（不包含），仅用于 --once")
    parser.add_argument("--bootstrap-from", type=parse_utc, help="数据库没有记录时的首次采集起点")
    parser.add_argument("--output-dir", type=Path, default=Path("data/collector-preview"), help="只抓取时的 CSV 目录")
    parser.add_argument("--pending-dir", type=Path, default=Path("data/collector-pending"), help="待入库 CSV 目录")
    parser.add_argument("--import-bin", type=Path, help="新版 Go 导入工具路径；省略则不连接数据库")
    parser.add_argument("--proxy", help="可选的 HTTP 代理，如 http://127.0.0.1:7890")
    args = parser.parse_args(argv)
    if ((args.start is None) != (args.end is None)
            or (args.start is not None and (args.start >= args.end or args.loop))):
        parser.error("--start 和 --end 需同时给出，起点须早于终点，仅用于 --once")
    if (args.loop or args.bootstrap_from is not None) and args.import_bin is None:
        parser.error("--loop 和 --bootstrap-from 需要新版 Go 导入工具（--import-bin）")
    if args.start is not None and args.bootstrap_from is not None:
        parser.error("指定固定时间区间时不使用 --bootstrap-from")
    if args.output_dir.resolve() == args.pending_dir.resolve():
        parser.error("预览 CSV 和待入库 CSV 必须使用不同的目录")
    if args.loop and args.bootstrap_from is None:
        args.bootstrap_from = (time.time_ns() // 1_000_000 // MINUTE_MS - 10) * MINUTE_MS

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%Y-%m-%dT%H:%M:%SZ")
    logging.Formatter.converter = time.gmtime
    try:
        markets = args.symbols or (LIVE_MARKETS if args.loop else (DEFAULT_MARKET,))
        jobs = [(market, Importer(args.import_bin, args.pending_dir.resolve(), market, auto_detect=args.loop)
                 if args.import_bin else None) for market in markets]
        proxies = {"http": args.proxy, "https": args.proxy} if args.proxy else None
        exchanges = {name: make_exchange(name, proxies, spot_only=True) for name in dict.fromkeys(m.exchange for m in markets)}
        if args.once:
            _, succeeded = collect_markets(exchanges, args, jobs)
            return 0 if succeeded == len(jobs) else 1
        delay = 5
        while True:
            catch_up, succeeded = collect_markets(exchanges, args, jobs)
            if not succeeded:
                LOG.warning("所有交易对暂时失败，%d 秒后重试", delay)
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            delay = 5
            if not catch_up:
                time.sleep(60 - time.time() % 60 + CLOSE_DELAY_SECONDS)
    except KeyboardInterrupt:
        LOG.info("采集已停止")
        return 0
    except (ccxt.BaseError, ValueError, OSError, subprocess.SubprocessError) as error:
        LOG.error("采集失败: %s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
