from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest


MODULE_PATH = (
    Path(__file__).parents[1] / "tools" / "monitor_process_resources.py"
)
SPEC = importlib.util.spec_from_file_location(
    "monitor_process_resources", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
monitor = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = monitor
SPEC.loader.exec_module(monitor)


class MonitorProcessResourcesTests(unittest.TestCase):
    def test_process_table_parsing_and_tree_aggregation(self) -> None:
        rows = monitor._parse_process_table(
            """
             10 1 25.0 100 1000 S
             11 10 75.5 200 2000 R
             12 11 0.0 300 3000 S
             20 1 99.0 400 4000 S
            """
        )
        tree = monitor._process_tree(rows, 10)
        self.assertEqual({10, 11, 12}, {row.pid for row in tree})
        self.assertEqual(100.5, sum(row.cpu_percent for row in tree))
        self.assertEqual(600, sum(row.rss_kib for row in tree))
        self.assertEqual((), monitor._process_tree(rows, 999))

        for malformed in ("", "10 1 nan 1 1 S", "10 1 2 3 4"):
            with self.subTest(malformed=malformed):
                with self.assertRaises(monitor.ResourceMonitorError):
                    monitor._parse_process_table(malformed)

    def test_macos_memory_parser_uses_reclaimable_page_estimate(self) -> None:
        sample = monitor._parse_macos_memory(
            """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 10.
Pages active: 20.
Pages inactive: 30.
Pages speculative: 5.
Pages wired down: 4.
Pages occupied by compressor: 3.
""",
            2_000_000,
        )
        self.assertEqual((10 + 30 + 5) * 16_384, sample.available_estimate_bytes)
        self.assertEqual(3 * 16_384, sample.compressed_bytes)
        self.assertEqual(
            sample.total_bytes - sample.available_estimate_bytes,
            sample.used_estimate_bytes,
        )
        self.assertEqual(
            3 * 1024**3,
            monitor._parse_macos_swap_used(
                "total = 4.00G  used = 3.00G  free = 1.00G  (encrypted)"
            ),
        )

    def test_private_output_is_direct_mode_0600_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "resources.csv"
            with monitor._open_private_output(output) as stream:
                stream.write("sample\n")
            item = output.lstat()
            self.assertTrue(stat.S_ISREG(item.st_mode))
            self.assertEqual(0o600, stat.S_IMODE(item.st_mode))
            self.assertEqual(1, item.st_nlink)
            with self.assertRaisesRegex(
                monitor.ResourceMonitorError, "refusing overwrite"
            ):
                monitor._open_private_output(output)

            link = root / "linked.csv"
            try:
                os.symlink(output, link)
            except OSError:
                return
            with self.assertRaisesRegex(
                monitor.ResourceMonitorError, "canonical path"
            ):
                monitor._open_private_output(link)

    def test_argument_modes_and_bounds_fail_closed(self) -> None:
        parser = monitor._parser()
        with self.assertRaisesRegex(
            monitor.ResourceMonitorError, "exactly one"
        ):
            monitor._target_from_args(
                parser.parse_args(["--output", "/tmp/resources.csv"])
            )
        with self.assertRaisesRegex(
            monitor.ResourceMonitorError, "outside its bound"
        ):
            monitor._bounded_float(float("nan"), "sample interval", 0.2, 60)
        with self.assertRaisesRegex(
            monitor.ResourceMonitorError, "duration is attach-only"
        ):
            monitor._target_from_args(
                parser.parse_args(
                    [
                        "--output",
                        "/tmp/resources.csv",
                        "--duration-seconds",
                        "1",
                        "--",
                        sys.executable,
                        "-c",
                        "pass",
                    ]
                )
            )


if __name__ == "__main__":
    unittest.main()
