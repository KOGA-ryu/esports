from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.selective_game_report_publication as publication_module
from probability_lab.selective_game_report_publication import (
    SelectiveGameReportPublicationError,
    validate_selective_game_analysis_report_file_receipt,
    write_selective_game_analysis_report,
)
from probability_lab.selective_game_report import SelectiveGameAnalysisReport


_RAW = b'{"publication_test":true}\n'


def _report() -> SelectiveGameAnalysisReport:
    """A typed shell is enough because renderer replay is outside this boundary."""

    return object.__new__(SelectiveGameAnalysisReport)


def _write(path: Path, report: SelectiveGameAnalysisReport):
    with patch.object(
        publication_module,
        "render_selective_game_analysis_report_bytes",
        return_value=_RAW,
    ):
        return write_selective_game_analysis_report(path, report)


class SelectiveGameReportPublicationTests(unittest.TestCase):
    def test_create_exact_reuse_conflict_mode_and_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report = _report()
            output = root / "report.json"
            first = _write(output, report)
            self.assertFalse(hasattr(first, "to_mapping"))
            self.assertFalse(hasattr(first, "report_id"))
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))
            self.assertEqual(
                output.read_bytes(),
                validate_selective_game_analysis_report_file_receipt(
                    output,
                    expected_sha256=first.sha256,
                    expected_byte_count=first.byte_count,
                ),
            )
            second = _write(output, report)
            self.assertEqual(first.sha256, second.sha256)
            self.assertEqual(first.byte_count, second.byte_count)
            output.write_bytes(b"conflict\n")
            os.chmod(output, 0o600)
            with self.assertRaisesRegex(SelectiveGameReportPublicationError, "conflicting"):
                _write(output, report)
            with self.assertRaisesRegex(SelectiveGameReportPublicationError, "differs"):
                validate_selective_game_analysis_report_file_receipt(
                    output,
                    expected_sha256=first.sha256,
                    expected_byte_count=first.byte_count,
                )

    def test_rejects_relative_symlink_and_wrong_mode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report = _report()
            with self.assertRaises(SelectiveGameReportPublicationError):
                _write(Path("relative.json"), report)
            direct = root / "direct"
            direct.mkdir()
            linked_parent = root / "linked-parent"
            linked_parent.symlink_to(direct, target_is_directory=True)
            with self.assertRaisesRegex(SelectiveGameReportPublicationError, "direct"):
                _write(linked_parent / "report.json", report)
            output = root / "report.json"
            output.write_bytes(b"wrong mode\n")
            os.chmod(output, 0o644)
            with self.assertRaisesRegex(SelectiveGameReportPublicationError, "0600"):
                _write(output, report)
            output.unlink()
            target = root / "target.json"
            target.write_text("x")
            output.symlink_to(target)
            with self.assertRaises(SelectiveGameReportPublicationError):
                _write(output, report)
            output.unlink()
            target.write_bytes(_RAW)
            os.chmod(target, 0o600)
            os.link(target, output)
            with self.assertRaisesRegex(
                SelectiveGameReportPublicationError, "single-link"
            ):
                _write(output, report)
            with self.assertRaisesRegex(
                SelectiveGameReportPublicationError, "single-link"
            ):
                validate_selective_game_analysis_report_file_receipt(
                    output,
                    expected_sha256=hashlib.sha256(_RAW).hexdigest(),
                    expected_byte_count=len(_RAW),
                )

    def test_parent_rebind_and_staging_poison_preserve_unowned_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report = _report()
            parent = root / "bound"
            parent.mkdir()
            output = parent / "report.json"
            real_link = publication_module.os.link

            def rebind_after_link(*args, **kwargs):
                real_link(*args, **kwargs)
                parent.rename(root / "old-bound")
                parent.mkdir()

            with patch.object(publication_module.os, "link", side_effect=rebind_after_link):
                with self.assertRaises(SelectiveGameReportPublicationError):
                    _write(output, report)
            self.assertFalse(output.exists())
            self.assertFalse((root / "old-bound" / output.name).exists())

            poison = parent / f".{output.name}.{'a' * 32}.tmp"
            poison.write_text("unowned")
            with patch.object(publication_module.secrets, "token_hex", return_value="a" * 32):
                with self.assertRaisesRegex(SelectiveGameReportPublicationError, "staging"):
                    _write(output, report)
            self.assertEqual("unowned", poison.read_text())
            self.assertFalse(output.exists())

    def test_same_inode_mutation_and_object_new_cannot_create_public_claim(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report = _report()
            output = root / "report.json"
            original_binding = publication_module._binding_matches
            calls = 0

            def mutate_before_final_check(path, parent_fd, metadata):
                nonlocal calls
                calls += 1
                if calls == 2:
                    output.write_bytes(b"same inode mutation\n")
                    os.chmod(output, 0o600)
                return original_binding(path, parent_fd, metadata)

            with patch.object(publication_module, "_binding_matches", side_effect=mutate_before_final_check):
                with self.assertRaisesRegex(SelectiveGameReportPublicationError, "pathname binding"):
                    _write(output, report)
            self.assertFalse(output.exists())

            forged = object.__new__(publication_module._SelectiveGameReportWriteOutcome)
            object.__setattr__(forged, "path", output)
            object.__setattr__(forged, "sha256", hashlib.sha256(b"x").hexdigest())
            object.__setattr__(forged, "byte_count", 1)
            self.assertFalse(hasattr(forged, "to_mapping"))
            self.assertFalse(hasattr(forged, "report_id"))


if __name__ == "__main__":
    unittest.main()
