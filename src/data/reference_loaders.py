"""Reference loaders for Indonesia SKI 2023 aggregates and optional local RAND IFLS-5 files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.base_adapter import file_sha256

DEFAULT_SKI_2023_PATH = Path("data/reference/ski_2023_indonesia.json")


def load_ski_2023_reference(path: Path | None = None) -> dict[str, Any]:
    """Load public Kemenkes RI SKI 2023 national risk factor prevalence aggregates."""
    target = path or DEFAULT_SKI_2023_PATH
    if not target.exists():
        raise FileNotFoundError(f"SKI 2023 reference file not found: {target}")
    return json.loads(target.read_text(encoding="utf-8"))


class Ifls5ReferenceAdapter:
    """Optional loader for manually registered RAND IFLS-5 (2014–2015) local files.

    RAND requires one-time free registration; absence of local files never blocks CI or runtime.
    """

    def __init__(
        self,
        local_dir: Path | str = "data/raw/ifls5",
        expected_sha256: dict[str, str] | None = None,
    ) -> None:
        self.local_dir = Path(local_dir)
        self.expected_sha256 = expected_sha256 or {}

    def status(self) -> dict[str, Any]:
        """Inspect local IFLS-5 directory and verify optional SHA-256 checksums."""
        if not self.local_dir.exists():
            return {
                "available": False,
                "local_dir": str(self.local_dir),
                "reason": "IFLS-5 files not present locally (manual RAND registration required).",
                "files": {},
            }

        files = sorted(p for p in self.local_dir.iterdir() if p.is_file())
        if not files:
            return {
                "available": False,
                "local_dir": str(self.local_dir),
                "reason": "IFLS-5 directory exists but contains no data files.",
                "files": {},
            }

        file_info: dict[str, dict[str, Any]] = {}
        all_valid = True
        for fp in files:
            digest = file_sha256(fp)
            expected = self.expected_sha256.get(fp.name)
            matched = (digest == expected) if expected else None
            if matched is False:
                all_valid = False
            file_info[fp.name] = {
                "size_bytes": fp.stat().st_size,
                "sha256": digest,
                "checksum_matched": matched,
            }

        return {
            "available": all_valid,
            "local_dir": str(self.local_dir),
            "reason": "Verified local IFLS-5 files detected." if all_valid else "SHA-256 mismatch detected.",
            "files": file_info,
        }
