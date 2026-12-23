import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ccxt

from src import collect_ohlcv as collector


START = collector.parse_utc("2026-11-07T08:35:00Z")
MINUTE = collector.MINUTE_MS


def candle(minute, *, confirm="1", volume="628.557467", offset_ms=0):
    return [str(START + minute * MINUTE + offset_ms), "1.00106", "1.00106", "1.00105",
            "1.00105", volume, "629", "629", confirm]


class OKXFixture:
    id = "okx"

    def __init__(self, rows, *, now_ms=START + 210 * MINUTE):
        self.rows = rows
        self.now_ms = now_ms
        self.requests = []

    def load_markets(self):
        pass

    def market(self, symbol):
        if symbol != "USDC/USDT":
            raise AssertionError(symbol)
        return {"id": "USDC-USDT", "spot": True, "base": "USDC", "quote": "USDT"}

    def milliseconds(self):
        return self.now_ms

    def public_get_market_candles(self, params):
        self.requests.append(("recent", params))
        return self._page(params)

    def public_get_market_history_candles(self, params):
        self.requests.append(("history", params))
        return self._page(params)

    def _page(self, params):
        assert (params["instId"], params["bar"]) == ("USDC-USDT", "1m")
        rows = sorted((r for r in self.rows if int(r[0]) < int(params["after"])),
                      key=lambda r: int(r[0]), reverse=True)
        return {"code": "0", "data": rows[:int(params["limit"])]}


class CollectorTest(unittest.TestCase):
    def test_pending_files_are_kept_separate_by_market(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            binary = root / "importer"
            binary.touch()
            pending = root / "pending"
            usdc, usdt = collector.parse_markets("USDC/USDT,USDT/USD")
            rows = [(START // 1000, collector.utc_label(START), "1", "1", "1", "1", "10", "okx")]
            collector.save_batch(pending, rows, usdc)
            collector.save_batch(pending, rows, usdt)
            with patch.object(collector.subprocess, "run") as invoke:
                collector.Importer(binary, pending, usdt, auto_detect=True).flush()
            command = invoke.call_args.args[0]
            self.assertEqual(command[command.index("-asset-id") + 1], "ccxt.usdt-usd")
            self.assertEqual(command[command.index("-quote") + 1], "USD")
            self.assertIn("-auto-detect", command)
            self.assertEqual(len(list(pending.glob(usdc.file_prefix + "*.csv"))), 1)
            self.assertFalse(list(pending.glob(usdt.file_prefix + "*.csv")))

    def test_market_failure_does_not_prevent_other_markets_from_running(self):
        markets = collector.parse_markets("USDC/USDT,PYUSD/USDT")
        with patch.object(collector, "run_round", side_effect=[ccxt.NetworkError("offline"), False]) as run:
            catch_up, succeeded = collector.collect_markets({"okx": None}, None, [(market, None) for market in markets])
        self.assertFalse(catch_up)
        self.assertEqual(succeeded, 1)
        self.assertEqual(run.call_count, 2)

    def test_kraken_excludes_in_progress_candle_and_preserves_base_volume(self):
        class KrakenFixture:
            id = "kraken"

            def load_markets(self):
                pass

            def market(self, symbol):
                return {"id": "DAIUSD", "base": "DAI", "quote": "USD", "spot": True}

            def public_get_ohlc(self, params):
                return {"error": [], "result": {"DAIUSD": [
                    [str(START // 1000), "1", "1.01", "0.99", "1", "1", "12.5", "1"],
                    [(START + MINUTE) // 1000, "1", "1", "1", "1", "1", "0", 0],
                ], "last": (START + MINUTE) // 1000}}

        market = collector.Market("DAI", "USD", "kraken")
        rows = collector.fetch_batch(KrakenFixture(), START, START + 2 * MINUTE, market)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2:], ("1", "1.01", "0.99", "1", "12.5", "kraken"))

    def test_gate_uses_close_flag_and_base_volume(self):
        class GateFixture:
            id = "gateio"

            def load_markets(self):
                pass

            def market(self, symbol):
                return {"id": "USDY_USDT", "base": "USDY", "quote": "USDT", "spot": True}

            def public_spot_get_candlesticks(self, params):
                return [
                    [str(START // 1000), "115.9", "1.159", "1.16", "1.15", "1.155", "100", "true"],
                    [str((START + MINUTE) // 1000), "0", "1.159", "1.159", "1.159", "1.159", "0", "false"],
                ]

        market = collector.Market("USDY", "USDT", "gateio")
        rows = collector.fetch_batch(GateFixture(), START, START + 2 * MINUTE, market)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2:], ("1.155", "1.16", "1.15", "1.159", "100", "gateio"))

    def test_source_selection_and_asset_identity(self):
        dai, eurc, usdy, ustc, usdc = collector.parse_markets("DAI/USD,EURC/EUR,USDY/USDT,USTC/USDT,USDC/USDT")
        self.assertEqual([market.source for market in (dai, eurc, usdy, ustc, usdc)],
                         ["ccxt:kraken", "ccxt:kraken", "ccxt:gateio", "ccxt:gateio", "ccxt:okx"])
        self.assertEqual(usdc.asset_id, "ccxt.usdc-usdt")
        self.assertNotEqual(collector.Market("USDC", "USDT", "kraken").file_prefix, usdc.file_prefix)

    def test_loop_defaults_to_all_markets_and_bootstraps_new_assets(self):
        with TemporaryDirectory() as folder:
            binary = Path(folder) / "importer"
            binary.touch()
            with patch.object(collector, "make_exchange"), \
                    patch.object(collector, "collect_markets", side_effect=KeyboardInterrupt) as run, \
                    patch.object(collector.time, "time_ns", return_value=START * 1_000_000):
                self.assertEqual(collector.main(["--loop", "--import-bin", str(binary)]), 0)
        _, args, jobs = run.call_args.args
        self.assertEqual(args.bootstrap_from, START - 10 * MINUTE)
        self.assertEqual(tuple(market for market, _ in jobs), collector.LIVE_MARKETS)
        self.assertTrue(all(importer.auto_detect for _, importer in jobs))

    def test_fixed_range_keeps_gaps_and_ignores_open_candle(self):
        now = START + 202 * MINUTE
        with TemporaryDirectory() as folder:
            out = Path(folder)
            args = SimpleNamespace(start=START, end=now + MINUTE, output_dir=out)
            exchange = OKXFixture([candle(0), candle(0), candle(99), candle(200),
                                   candle(201, confirm="0"), candle(202)], now_ms=now)
            with self.assertLogs(collector.LOG, level="INFO") as log:
                collector.run_round(exchange, args, now_ms=now)
            self.assertIn("缺少 100 根 K 线", "\n".join(log.output))
            self.assertEqual(len(exchange.requests), 3)
            with next(out.glob("*.csv")).open(encoding="utf-8", newline="") as saved:
                rows = list(csv.DictReader(saved))
            self.assertEqual([int(r["timestamp"]) for r in rows],
                             [(START + n * MINUTE) // 1000 for n in (0, 99, 200)])
            self.assertEqual(rows[0]["datetime"], "2026-11-07T08:35:00Z")
            self.assertEqual((rows[0]["volume"], rows[0]["exchange"]), ("628.557467", "okx"))

    def test_unaligned_time_and_invalid_volume_are_rejected(self):
        for row, error in [(candle(0, offset_ms=1), "整分钟"), (candle(0, volume="-5"), "非负")]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                collector.fetch_batch(OKXFixture([row]), START, START + MINUTE)

    def test_failed_page_leaves_no_partial_csv(self):
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(start=START, end=START + 101 * MINUTE, output_dir=Path(folder))
            exchange = OKXFixture([candle(0)], now_ms=START + 2 * 24 * 60 * MINUTE)
            get_page = exchange.public_get_market_history_candles

            def fail_second_page(params):
                if exchange.requests:
                    raise ccxt.NetworkError("test interruption")
                return get_page(params)

            exchange.public_get_market_history_candles = fail_second_page
            with self.assertRaises(ccxt.NetworkError):
                collector.run_round(exchange, args, now_ms=exchange.now_ms)
            self.assertFalse(list(args.output_dir.iterdir()))

    def test_import_failure_retains_file_and_retry_precedes_progress_lookup(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pending = root / "pending"
            binary = root / "importer"
            binary.touch()
            importer = collector.Importer(binary, pending)
            args = SimpleNamespace(start=START, end=START + MINUTE, bootstrap_from=None)
            exchange = OKXFixture([candle(0)])
            original = []

            def fail(command, **_):
                file = Path(command[command.index("-file") + 1])
                original.append(file.read_bytes())
                self.assertIn("-anchor=", command)
                raise subprocess.CalledProcessError(1, command)

            with patch.object(collector.subprocess, "run", side_effect=fail), self.assertLogs(collector.LOG):
                with self.assertRaises(subprocess.CalledProcessError):
                    collector.run_round(exchange, args, importer, now_ms=exchange.now_ms)
            self.assertEqual(len(list(pending.iterdir())), 1)

            calls = []

            def recover(command, **_):
                calls.append(command[1])
                if command[1] == "-file":
                    self.assertEqual(Path(command[2]).read_bytes(), original[0])
                    return subprocess.CompletedProcess(command, 0)
                self.assertEqual(command[command.index("-source") + 1], "ccxt:okx")
                return subprocess.CompletedProcess(command, 0, stdout="2026-11-07T08:35:00Z\n")

            args.start = args.end = None
            with patch.object(collector.subprocess, "run", side_effect=recover), self.assertLogs(collector.LOG) as log:
                collector.run_round(OKXFixture([]), args, collector.Importer(binary, pending),
                                    now_ms=START + MINUTE)
            self.assertEqual(calls, ["-file", "-latest-open-time"])
            self.assertIn("2026-11-07T08:33:00Z", "\n".join(log.output))
            self.assertFalse(list(pending.iterdir()))


if __name__ == "__main__":
    unittest.main()
