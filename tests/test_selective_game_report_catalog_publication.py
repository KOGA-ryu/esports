from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.selective_game_report_catalog_publication as catalog_publication
import probability_lab.selective_game_report_publication as direct_publication
from probability_lab.selective_game_report_catalog import SelectiveGameReportCatalog
from probability_lab.selective_game_report_catalog_publication import (
    SelectiveGameReportCatalogPublicationError,
    validate_selective_game_report_catalog_file_receipt,
    write_selective_game_report_catalog,
)


_RAW = b'{"catalog_test":true}\n'


def _catalog() -> SelectiveGameReportCatalog:
    return object.__new__(SelectiveGameReportCatalog)


def _write(path: Path):
    with patch.object(
        catalog_publication,
        "render_selective_game_report_catalog_bytes",
        return_value=_RAW,
    ):
        return write_selective_game_report_catalog(path, _catalog())


class SelectiveGameReportCatalogPublicationTests(unittest.TestCase):
    def test_create_exact_reuse_conflict_mode_and_byte_only_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "catalog.json"
            first = _write(output)
            second = _write(output)

            self.assertEqual(first.sha256, second.sha256)
            self.assertEqual(first.byte_count, second.byte_count)
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))
            self.assertEqual(
                _RAW,
                validate_selective_game_report_catalog_file_receipt(
                    output,
                    expected_sha256=first.sha256,
                    expected_byte_count=first.byte_count,
                ),
            )
            self.assertFalse(hasattr(first, "to_mapping"))
            self.assertFalse(hasattr(first, "catalog_id"))

            output.write_bytes(b"conflict\n")
            os.chmod(output, 0o600)
            with self.assertRaises(SelectiveGameReportCatalogPublicationError):
                _write(output)
            with self.assertRaises(SelectiveGameReportCatalogPublicationError):
                validate_selective_game_report_catalog_file_receipt(
                    output,
                    expected_sha256=first.sha256,
                    expected_byte_count=first.byte_count,
                )

    def test_rejects_symlinks_wrong_mode_and_parent_rebind(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            direct = root / "direct"
            direct.mkdir()
            linked = root / "linked"
            linked.symlink_to(direct, target_is_directory=True)
            with self.assertRaises(SelectiveGameReportCatalogPublicationError):
                _write(linked / "catalog.json")

            output = root / "catalog.json"
            output.write_bytes(_RAW)
            os.chmod(output, 0o644)
            with self.assertRaises(SelectiveGameReportCatalogPublicationError):
                _write(output)

            output.unlink()
            parent = root / "bound"
            parent.mkdir()
            rebound_output = parent / "catalog.json"
            real_link = direct_publication.os.link

            def rebind_after_link(*args, **kwargs):
                real_link(*args, **kwargs)
                parent.rename(root / "old-bound")
                parent.mkdir()

            with patch.object(
                direct_publication.os, "link", side_effect=rebind_after_link
            ):
                with self.assertRaises(SelectiveGameReportCatalogPublicationError):
                    _write(rebound_output)
            self.assertFalse(rebound_output.exists())
            self.assertFalse((root / "old-bound" / rebound_output.name).exists())

    def test_arbitrary_byte_receipt_and_object_new_make_no_semantic_claim(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "arbitrary.bin"
            output.write_bytes(b"arbitrary mode-0600 bytes")
            os.chmod(output, 0o600)
            raw = output.read_bytes()
            self.assertEqual(
                raw,
                validate_selective_game_report_catalog_file_receipt(
                    output,
                    expected_sha256=hashlib.sha256(raw).hexdigest(),
                    expected_byte_count=len(raw),
                ),
            )

            forged = object.__new__(
                catalog_publication._SelectiveGameReportCatalogWriteOutcome
            )
            object.__setattr__(forged, "path", output)
            object.__setattr__(forged, "sha256", hashlib.sha256(raw).hexdigest())
            object.__setattr__(forged, "byte_count", len(raw))
            self.assertFalse(hasattr(forged, "to_mapping"))
            self.assertFalse(hasattr(forged, "catalog_id"))


if __name__ == "__main__":
    unittest.main()
