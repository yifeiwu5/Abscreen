"""Resolve deploy artifacts by mode: esol | ab (case-insensitive)."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

from .model import default_artifacts_dir


def parse_mode(value: str) -> str:
    text = str(value).strip().lower()
    if text in {"esol", "e_sol", "e-sol"}:
        return "esol"
    if text in {"ab", "antibody", "abs"}:
        return "ab"
    raise ValueError("mode must be esol or ab (case-insensitive)")


def artifacts_for_mode(mode: str) -> Path:
    mode = parse_mode(mode)
    root = default_artifacts_dir()
    preferred = root / mode
    if (preferred / "composition_calibrator.json").exists():
        return preferred
    raise FileNotFoundError(
        f"Abscreen artifacts for mode={mode} not found under {root}. "
        f"Expected {preferred}/"
    )


def mode_settings(mode: str) -> Tuple[Path, bool, bool]:
    """Return (artifacts_dir, enable_ab, force_ab)."""
    mode = parse_mode(mode)
    art = artifacts_for_mode(mode)
    if mode == "ab":
        return art, True, True
    return art, False, False
