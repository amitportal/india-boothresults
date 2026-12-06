"""Optional generic OpenAI-compatible Vision L2 adapter for difficult scanned Form 20 pages.

Disabled by default so the toolkit runs 100% offline with zero external API keys.
When the user configures:
  - FORM20_L2_BASE_URL  (e.g. https://api.openai.com/v1 or http://127.0.0.1:11434/v1)
  - FORM20_L2_API_KEY   (optional for local Ollama / vLLM endpoints)
  - FORM20_L2_MODEL     (any vision-capable chat completions model ID)
unresolved scanned pages can be sent with constituency candidate names (never expected votes)
to obtain structured HTML table proposals that still pass all deterministic sum checks.
"""

from __future__ import annotations

import base64
import os
import re
from html.parser import HTMLParser
from pathlib import Path

import httpx

_TABLE_PROMPT = (
    "You are transcribing an official Indian Election Commission Form 20 (Final Result Sheet) "
    "polling-station table image. Return ONLY a single clean HTML <table>...</table> preserving "
    "exact column order, exact printed integers, and empty <td></td> for blank cells (never guess "
    "zero for a blank cell). Do not invent or fabricate votes from memory."
)


class _SimpleHTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._in_cell = False
        self._cur_row: list[str] | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("td", "th") and self._cur_row is not None:
            self._in_cell = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell and self._cur_row is not None:
            self._cur_row.append(" ".join("".join(self._buf).split()))
            self._in_cell = False
            self._buf = []
        elif t == "tr" and self._cur_row is not None:
            if any(c for c in self._cur_row):
                self.rows.append(self._cur_row)
            self._cur_row = None

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._buf.append(data)


def html_to_rows(text: str) -> list[list[str]]:
    """Extract rectangular table rows from an HTML <table> response."""
    match = re.search(r"<table\b.*?</table>", text or "", flags=re.IGNORECASE | re.DOTALL)
    snippet = match.group(0) if match else (text or "")
    parser = _SimpleHTMLTableParser()
    parser.feed(snippet)
    if not parser.rows:
        return []
    width = max(len(r) for r in parser.rows)
    return [r + [""] * (width - len(r)) for r in parser.rows]


def is_configured() -> bool:
    return bool(os.environ.get("FORM20_L2_BASE_URL") and os.environ.get("FORM20_L2_MODEL"))


def transcribe_page_image(
    image_path: Path,
    *,
    candidates: list[str] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 90.0,
) -> list[list[str]]:
    """Send a single rendered Form 20 page PNG to a user-configured OpenAI-compatible endpoint."""
    url_root = (base_url or os.environ.get("FORM20_L2_BASE_URL") or "").rstrip("/")
    model_id = model or os.environ.get("FORM20_L2_MODEL") or ""
    key = api_key if api_key is not None else os.environ.get("FORM20_L2_API_KEY", "")
    if not url_root or not model_id:
        return []

    b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    prompt = _TABLE_PROMPT
    if candidates:
        prompt += "\nKnown candidate columns (left-to-right): " + " | ".join(candidates)

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    payload = {
        "model": model_id,
        "temperature": 0,
        "max_tokens": 4096,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    endpoint = f"{url_root}/chat/completions"
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(endpoint, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    content = (
        ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    )
    return html_to_rows(content)
