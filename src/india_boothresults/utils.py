"""Shared atomic persistence, hashing, and diagnostic classification helpers."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

# Non-blocking metadata checks that do not invalidate verified polling-station vote rows.
REVIEW_ONLY = frozenset(
    {
        "ocr_requires_independent_review",
        "house_identity_mismatch",
        "house_identity_unreadable",
    }
)


def now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path | str, payload: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(target)


def content_issues(result: dict) -> list[dict]:
    """Return blocking reconciliation/extraction issues (excluding review-only metadata flags)."""
    return [
        item
        for item in (result.get("issues") or [])
        if isinstance(item, dict) and item.get("check") not in REVIEW_ONLY
    ]
