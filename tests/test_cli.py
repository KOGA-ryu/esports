from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from probability_lab.cli import main


FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_games.pgn"


def _run(*arguments: str) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        result = main(list(arguments))
    return result, stdout.getvalue(), stderr.getvalue()


class CliTests(unittest.TestCase):
    def test_inspect_validates_without_creating_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            missing_store = Path(temporary) / "unused.sqlite3"
            code, stdout, stderr = _run(
                "inspect-pgn", str(FIXTURE), "--source-id", "fixture-cli"
            )
            self.assertEqual(code, 0, stderr)
            self.assertTrue(json.loads(stdout)["valid"])
            self.assertFalse(missing_store.exists())

    def test_backtest_report_and_ledger_commands(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "lab.sqlite3"
            code, stdout, stderr = _run(
                "backtest-pgn",
                str(FIXTURE),
                "--source-id",
                "fixture-cli",
                "--store",
                str(store),
            )
            self.assertEqual(code, 0, stderr)
            self.assertEqual(json.loads(stdout)["inserted_forecasts"], 3)
            code, stdout, stderr = _run("report", "--store", str(store), "--bins", "4")
            self.assertEqual(code, 0, stderr)
            self.assertEqual(json.loads(stdout)["forecast_count"], 3)
            code, stdout, stderr = _run("show-ledger", "--store", str(store))
            self.assertEqual(code, 0, stderr)
            self.assertEqual(json.loads(stdout)["forecast_count"], 3)

    def test_read_only_report_does_not_create_missing_store(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "missing" / "lab.sqlite3"
            code, _, stderr = _run("report", "--store", str(store))
            self.assertEqual(code, 2)
            self.assertIn("ledger does not exist", stderr)
            self.assertFalse(store.exists())
            self.assertFalse(store.parent.exists())


if __name__ == "__main__":
    unittest.main()
