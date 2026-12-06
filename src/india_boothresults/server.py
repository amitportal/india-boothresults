"""Standalone FastAPI `/admin` visual document, PDF-page PNG & triangulation inspector."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .utils import now

DIAGNOSTIC_GUIDE = {
    "house_identity_mismatch": "Printed stationery header mentions Assembly on a Parliamentary AC-segment (non-blocking).",
    "house_identity_unreadable": "Top house banner unclear on scan (non-blocking when booth votes reconcile).",
    "ac_identity_unreadable": "Constituency number/name header unreadable on scan.",
    "ac_identity_mismatch": "Printed AC number differs from listing; verified against ECI distribution or quarantined safely.",
    "candidate_identity_unresolved": "One or more candidate column headers were blank, merged, or rotated.",
    "elector_count_missing_or_inconsistent": "Header elector count omitted or inconsistent across pages.",
    "unsupported_table_header": "Table header layout could not be mapped to standard Form 20 columns.",
    "candidate_column_drift": "Repeated page header diverged from page 1.",
    "missing_evm_total": "Printed EVM total summary row absent; verified from booth sums.",
    "missing_postal_total": "Postal ballot summary row absent (common on Part-I Form 20 sheets).",
    "missing_grand_total": "Combined EVM + Postal grand total row absent.",
    "row_candidate_sum": "Candidate votes on one or more rows did not sum to Valid Votes.",
    "row_total_sum": "Valid + Rejected + NOTA did not equal Total Votes on one or more rows.",
    "missing_booth_serials": "Gap in sequential booth numbering (unfunctional/merged booth or unparsed page).",
    "duplicate_booth_id": "Duplicate polling-station ID detected (all-zero duplicates auto-cleaned with trace).",
    "invalid_numeric_cell": "Non-integer or blank numeric cell where a number was expected.",
}


class SuggestionIn(BaseModel):
    document_id: str | None = Field(default=None, max_length=64)
    page: int | None = Field(default=None, ge=1, le=500)
    category: str = Field(default="general", max_length=48)
    note: str = Field(min_length=3, max_length=1500)


def create_app(workspace: Path) -> FastAPI:
    workspace = Path(workspace).resolve()
    app = FastAPI(title="India Booth Results · Form 20 Inspector", version="0.2.0")
    html_path = Path(__file__).parent / "web" / "admin.html"

    def _open_db() -> sqlite3.Connection:
        db_path = workspace / "boothresults_usable.sqlite"
        if not db_path.is_file():
            raise HTTPException(503, f"Database not found at {db_path}. Run `india-boothresults run` first.")
        conn = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=3)
        conn.row_factory = sqlite3.Row
        return conn

    @app.get("/", response_class=HTMLResponse)
    @app.get("/admin", response_class=HTMLResponse)
    def admin_page():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/summary")
    def summary():
        manifest_path = workspace / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        return {
            "workspace": str(workspace),
            "manifest": manifest,
            "diagnostic_guide": DIAGNOSTIC_GUIDE,
        }

    @app.get("/api/documents")
    def list_documents(tier: str = "", q: str = "", limit: int = 100):
        with _open_db() as db:
            rows = db.execute("SELECT * FROM documents ORDER BY ac_no, filename").fetchall()
        q_low = q.strip().lower()
        items = []
        for r in rows:
            d = dict(r)
            if tier and d["verification_tier"] != tier:
                continue
            if q_low and q_low not in f"{d['document_id']} {d['filename']} {d['ac_no']} {d['diagnostic_codes']}".lower():
                continue
            d["checks"] = [c for c in (d.get("diagnostic_codes") or "").split(";") if c]
            items.append(d)
        return {"total": len(items), "items": items[:limit]}

    @app.get("/api/document/{document_id}")
    def inspect_document(document_id: str):
        with _open_db() as db:
            doc = db.execute("SELECT * FROM documents WHERE document_id=?", (document_id,)).fetchone()
            if not doc:
                raise HTTPException(404, "Document not found")
            cands = [
                dict(r)
                for r in db.execute(
                    "SELECT candidate_number, candidate, booth_sum_votes, printed_evm_votes "
                    "FROM candidates WHERE document_id=? ORDER BY candidate_number",
                    (document_id,),
                )
            ]
            booths = [
                dict(r)
                for r in db.execute(
                    "SELECT page, serial_no, booth_id, raw_booth_id, station_name, valid_votes, "
                    "rejected_votes, nota, total_votes, tendered_votes, row_sum_verified, probable_cause "
                    "FROM booths WHERE document_id=? ORDER BY serial_index LIMIT 200",
                    (document_id,),
                )
            ]
            traces = [
                {"rule": r["rule"], **json.loads(r["details_json"])}
                for r in db.execute(
                    "SELECT rule, details_json FROM resolution_traces WHERE document_id=?",
                    (document_id,),
                )
            ]
            missing = [
                dict(r)
                for r in db.execute(
                    "SELECT booth_id, status, probable_cause FROM missing_or_imputed_booths WHERE document_id=?",
                    (document_id,),
                )
            ]
        pdf_path = Path(doc["pdf_path"])
        page_count = 0
        if pdf_path.is_file():
            try:
                import pymupdf

                with pymupdf.open(pdf_path) as pdf:
                    page_count = len(pdf)
            except Exception:  # noqa: BLE001
                page_count = 0
        sugg_path = workspace / "suggestions.jsonl"
        suggestions = []
        if sugg_path.is_file():
            for ln in sugg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("document_id") == document_id:
                    suggestions.append(rec)
        return {
            "document": dict(doc),
            "page_count": page_count,
            "candidates": cands,
            "booths": booths,
            "resolution_traces": traces,
            "missing_or_imputed_booths": missing,
            "suggestions": list(reversed(suggestions))[:30],
        }

    @app.get("/api/document/{document_id}/page/{page}.png")
    def page_png(document_id: str, page: int, dpi: int = 150):
        import pymupdf

        with _open_db() as db:
            row = db.execute("SELECT pdf_path FROM documents WHERE document_id=?", (document_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Document not found")
        pdf_path = Path(row["pdf_path"])
        if not pdf_path.is_file():
            raise HTTPException(404, "Source PDF unavailable")
        with pymupdf.open(pdf_path) as pdf:
            if page < 1 or page > len(pdf):
                raise HTTPException(404, f"Page {page} out of range")
            pix = pdf[page - 1].get_pixmap(dpi=max(72, min(240, dpi)), alpha=False)
            return Response(content=pix.tobytes("png"), media_type="image/png")

    @app.post("/api/suggestions")
    def post_suggestion(body: SuggestionIn):
        sugg_path = workspace / "suggestions.jsonl"
        rec = {
            "id": uuid.uuid4().hex[:12],
            "created_at": now(),
            "document_id": body.document_id,
            "page": body.page,
            "category": body.category,
            "note": " ".join(body.note.split()),
        }
        with sugg_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    return app
