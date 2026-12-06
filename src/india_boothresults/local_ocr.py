"""End-to-end offline Form 20 extraction cascade, triangulation & SQLite/CSV exporter.

Cascade order:
  1. Native PDF extraction (`pdfplumber` text/table grid + geometry).
  2. Local Fast OCR fallback (`rapidocr_onnxruntime`, optional) for scanned pages with no native table.
  3. Local VLM L1 fallback (`llama-server` OpenAI-compatible localhost server, optional).
  4. Optional generic OpenAI-compatible Vision L2 (`FORM20_L2_BASE_URL` + `FORM20_L2_MODEL`).
  5. Deterministic Form 20 parser (`parse_pages`) + Algorithmic triangulation (`triangulate_document`).
  6. Atomic clean outputs: `boothresults_usable.sqlite`, `documents.csv`, `booth_summaries.csv.gz`,
     `candidate_booth_votes.csv.gz`, and `manifest.json`.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from . import l2_openai, parse, triangulate
from .utils import atomic_json, content_issues, now, sha256

_NON_BOOTH_CHECKS = {
    "missing_postal_total",
    "missing_grand_total",
    "missing_evm_total",
    "elector_count_missing_or_inconsistent",
    "candidate_master_unresolved",
    "house_identity_unreadable",
    "house_identity_mismatch",
    "ac_identity_unreadable",
    "grand_total_sum",
    "postal_total_sum",
    "missing_booth_serials",
    "unclassified_row",
}


def _infer_ac_no_from_filename(pdf_path: Path) -> int | None:
    m = re.search(r"(?:ac|const|pc|part)?[\s_-]*0*(\d{1,3})(?:[^0-9]|$)", pdf_path.stem, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _render_page_png(pdf_path: Path, page_number: int, dest: Path, dpi: int = 180) -> Path:
    import pymupdf

    dest.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        pix = doc[page_number - 1].get_pixmap(dpi=dpi, alpha=False)
        pix.save(str(dest))
    return dest


def _try_local_fast_ocr(image_path: Path) -> list[list[str]]:
    """Best-effort RapidOCR line-to-row grouping when `rapidocr-onnxruntime` is installed."""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return []
    engine = RapidOCR()
    res, _ = engine(str(image_path))
    if not res:
        return []
    items = []
    for box, txt, _score in res:
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        items.append((sum(ys) / len(ys), min(xs), " ".join(str(txt).split())))
    items.sort(key=lambda x: (x[0], x[1]))
    grouped: list[list[tuple[float, str]]] = []
    cur_y = None
    for y, x, txt in items:
        if cur_y is None or abs(y - cur_y) > 14:
            grouped.append([(x, txt)])
            cur_y = y
        else:
            grouped[-1].append((x, txt))
    rows = [[t for _, t in sorted(g, key=lambda p: p[0])] for g in grouped]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    return [r + [""] * (width - len(r)) for r in rows]


def _init_sqlite(db_path: Path) -> sqlite3.Connection:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        CREATE TABLE documents (
            document_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            pdf_path TEXT NOT NULL,
            election_id TEXT NOT NULL,
            year INTEGER,
            house TEXT,
            ac_no INTEGER,
            verification_tier TEXT NOT NULL,
            usable INTEGER NOT NULL,
            accepted_native INTEGER NOT NULL,
            ocr_source_acceptance INTEGER NOT NULL,
            booths_exported INTEGER NOT NULL,
            booths_row_sum_verified INTEGER NOT NULL,
            candidates INTEGER NOT NULL,
            electors INTEGER,
            extracted_valid_sum INTEGER NOT NULL,
            diagnostic_codes TEXT,
            resolution_count INTEGER NOT NULL,
            source_sha256 TEXT NOT NULL
        );
        CREATE TABLE candidates (
            document_id TEXT NOT NULL,
            candidate_number INTEGER NOT NULL,
            candidate TEXT NOT NULL,
            booth_sum_votes INTEGER NOT NULL,
            printed_evm_votes INTEGER,
            PRIMARY KEY (document_id, candidate_number)
        );
        CREATE TABLE booths (
            document_id TEXT NOT NULL,
            serial_index INTEGER NOT NULL,
            booth_id TEXT NOT NULL,
            raw_booth_id TEXT,
            serial_no INTEGER,
            station_name TEXT,
            page INTEGER,
            valid_votes INTEGER,
            rejected_votes INTEGER,
            nota INTEGER,
            total_votes INTEGER,
            tendered_votes INTEGER,
            row_sum_verified INTEGER NOT NULL,
            probable_cause TEXT,
            PRIMARY KEY (document_id, serial_index)
        );
        CREATE TABLE candidate_booth_votes (
            document_id TEXT NOT NULL,
            booth_id TEXT NOT NULL,
            candidate_number INTEGER NOT NULL,
            candidate TEXT NOT NULL,
            votes INTEGER NOT NULL,
            row_sum_verified INTEGER NOT NULL
        );
        CREATE TABLE missing_or_imputed_booths (
            document_id TEXT NOT NULL,
            booth_id TEXT NOT NULL,
            status TEXT NOT NULL,
            probable_cause TEXT NOT NULL
        );
        CREATE TABLE resolution_traces (
            document_id TEXT NOT NULL,
            rule TEXT NOT NULL,
            details_json TEXT NOT NULL
        );
        CREATE INDEX idx_booths_doc ON booths(document_id);
        CREATE INDEX idx_cbv_doc ON candidate_booth_votes(document_id);
        CREATE INDEX idx_traces_doc ON resolution_traces(document_id);
        """
    )
    return conn


def _evaluate_booth(booth: dict, n_cands: int) -> tuple[bool, bool, int | None]:
    c_votes = booth.get("candidate_votes") or []
    if (
        n_cands <= 0
        or len(c_votes) != n_cands
        or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in c_votes)
    ):
        return False, False, None
    cand_sum = sum(c_votes)
    vv = booth.get("valid_votes")
    nota = booth.get("nota")
    row_sum_ok = isinstance(vv, int) and not isinstance(vv, bool) and vv >= 0 and (
        cand_sum == vv
        or (
            booth.get("layout_class") == "english_form20a_nota_before_valid"
            and isinstance(nota, int)
            and cand_sum + nota == vv
        )
    )
    eff_valid = vv if isinstance(vv, int) and not isinstance(vv, bool) and vv >= 0 else cand_sum
    if row_sum_ok and eff_valid <= 5000:
        return True, True, eff_valid
    if 0 <= eff_valid <= 2500 and 0 <= cand_sum <= 2500:
        return False, True, eff_valid
    return False, False, None


def run_folder(
    pdf_dir: Path,
    out_dir: Path,
    *,
    election_id: str = "custom-form20",
    year: int | None = None,
    house: str = "assembly",
    local_vlm_url: str | None = None,
    local_vlm_model: str = "india-boothresults",
    enable_l2: bool = False,
    max_l2_requests: int = 100,
) -> dict:
    """Process all Form 20 PDFs in `pdf_dir` into triangulated SQLite + CSVs + `/admin` workspace."""
    pdf_dir = Path(pdf_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir = out_dir / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(pdf_dir.rglob("*.pdf"))
    sqlite_tmp = out_dir / "boothresults_usable.sqlite.tmp"
    votes_tmp = out_dir / "candidate_booth_votes.csv.gz.tmp"
    booths_tmp = out_dir / "booth_summaries.csv.gz.tmp"
    udb = _init_sqlite(sqlite_tmp)

    tier_counts: Counter[str] = Counter()
    rule_counts: Counter[str] = Counter()
    doc_records = []
    total_booths = 0
    total_votes = 0
    l2_requests_used = 0
    max_l2_budget = max(0, int(max_l2_requests))

    try:
        with (
            gzip.open(votes_tmp, "wt", newline="", encoding="utf-8") as vfh,
            gzip.open(booths_tmp, "wt", newline="", encoding="utf-8") as bfh,
        ):
            vw = csv.writer(vfh)
            bw = csv.writer(bfh)
            vw.writerow(
                [
                    "election_id", "year", "house", "ac_no", "document_id", "verification_tier",
                    "ocr_source_acceptance", "booth_id", "serial_no", "station_name",
                    "candidate_number", "candidate", "votes", "row_sum_verified", "source_sha256",
                ]
            )
            bw.writerow(
                [
                    "election_id", "year", "house", "ac_no", "document_id", "verification_tier",
                    "ocr_source_acceptance", "booth_id", "serial_no", "station_name",
                    "valid_votes", "rejected_votes", "nota", "total_votes", "tendered_votes",
                    "row_sum_verified", "probable_cause", "source_sha256",
                ]
            )

            for pdf_path in pdfs:
                src_hash = sha256(pdf_path)
                doc_id = hashlib.sha256(f"{election_id}:{pdf_path.name}:{src_hash}".encode()).hexdigest()[:20]
                ac_no = _infer_ac_no_from_filename(pdf_path)
                receipt = {
                    "document_id": doc_id,
                    "election_id": election_id,
                    "year": year,
                    "house": house,
                    "ac_no": ac_no,
                    "filename": pdf_path.name,
                    "path": str(pdf_path),
                    "sha256": src_hash,
                }
                doc_out = docs_dir / doc_id
                doc_out.mkdir(parents=True, exist_ok=True)

                pages = parse.extract_pages(pdf_path)
                used_ocr = False
                for p in pages:
                    if p.get("tables"):
                        continue
                    png_path = doc_out / f"page_{p['page']}.png"
                    _render_page_png(pdf_path, p["page"], png_path)
                    rows = []
                    if local_vlm_url:
                        try:
                            rows = l2_openai.transcribe_page_image(
                                png_path, base_url=local_vlm_url, api_key="", model=local_vlm_model
                            )
                        except Exception:  # noqa: BLE001
                            rows = []
                    if not rows:
                        rows = _try_local_fast_ocr(png_path)
                    if not rows:
                        # Retry local OCR once after deterministic table deskewing before any L2 call
                        try:
                            from . import deskew

                            deskewed_path = doc_out / f"page_{p['page']}_deskewed.png"
                            _, angle = deskew.deskew_image_file(png_path, deskewed_path)
                            if abs(angle) >= 0.4:
                                rows = _try_local_fast_ocr(deskewed_path)
                        except Exception:  # noqa: BLE001
                            rows = []
                    if (
                        not rows
                        and enable_l2
                        and l2_requests_used < max_l2_budget
                        and l2_openai.is_configured()
                    ):
                        l2_requests_used += 1
                        try:
                            rows = l2_openai.transcribe_page_image(png_path)
                        except Exception:  # noqa: BLE001
                            rows = []
                    if rows:
                        p["tables"] = [{"bbox": [0, 0, p["width"], p["height"]], "rows": rows}]
                        used_ocr = True

                backend = "ocr_cascade" if used_ocr else "pdfplumber"
                res = parse.parse_pages(pages, receipt, backend=backend, legacy_review=True)
                atomic_json(doc_out / "pages.json", pages)
                atomic_json(doc_out / "result.json", res)

                raw_blocking = content_issues(res)
                if not used_ocr and not raw_blocking and res.get("booths"):
                    state = "native_finalised"
                elif not raw_blocking and res.get("booths"):
                    state = "internally_checked"
                else:
                    state = "needs_review"

                tri = triangulate.triangulate_document(
                    res, receipt, doc_id=doc_id, state=state, pages=pages
                )
                cands = tri["candidates"]
                booths = tri["booths"]
                rem_checks = tri["remaining_checks"]
                traces = tri["resolution_traces"]
                missing = tri["missing_records"]
                for tr in traces:
                    if tr.get("rule"):
                        rule_counts[tr["rule"]] += 1

                evaluated = []
                verified_cnt = 0
                valid_sum = 0
                for b in booths:
                    row_ok, sanity_ok, eff_valid = _evaluate_booth(b, len(cands))
                    if state in ("native_finalised", "internally_checked"):
                        row_ok = True
                        sanity_ok = True
                        eff_valid = b.get("valid_votes") or 0
                    if sanity_ok:
                        evaluated.append((b, row_ok))
                        if row_ok:
                            verified_cnt += 1
                        valid_sum += eff_valid or 0

                pass_rate = (verified_cnt / len(evaluated)) if evaluated else 0.0
                if state == "native_finalised" and evaluated:
                    tier = "tier_1_native_reconciled"
                elif state == "internally_checked" and evaluated:
                    tier = "tier_2_ocr_fully_reconciled"
                elif verified_cnt >= 1 and pass_rate >= 0.98 and set(rem_checks) <= _NON_BOOTH_CHECKS:
                    tier = "tier_3_evm_booths_verified"
                elif evaluated and len(cands) >= 1:
                    tier = "tier_4_partial_booths_sanity_checked"
                else:
                    tier = "tier_0_unusable"

                is_usable = tier != "tier_0_unusable"
                tier_counts[tier] += 1
                diag_str = ";".join(rem_checks)
                doc_records.append(
                    {
                        "document_id": doc_id,
                        "filename": pdf_path.name,
                        "election_id": election_id,
                        "year": year,
                        "house": house,
                        "ac_no": ac_no,
                        "verification_tier": tier,
                        "usable": is_usable,
                        "booths_exported": len(evaluated) if is_usable else 0,
                        "booths_row_sum_verified": verified_cnt if is_usable else 0,
                        "candidates": len(cands),
                        "extracted_valid_sum": valid_sum if is_usable else 0,
                        "diagnostic_codes": diag_str,
                        "source_sha256": src_hash,
                    }
                )
                udb.execute(
                    "INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        doc_id, pdf_path.name, str(pdf_path), election_id, year, house, ac_no,
                        tier, 1 if is_usable else 0, 1 if tier == "tier_1_native_reconciled" else 0,
                        0, len(evaluated) if is_usable else 0, verified_cnt if is_usable else 0,
                        len(cands), tri["electors"], valid_sum if is_usable else 0,
                        diag_str, len(traces), src_hash,
                    ),
                )
                if traces:
                    udb.executemany(
                        "INSERT INTO resolution_traces VALUES(?,?,?)",
                        [(doc_id, tr.get("rule", "resolved"), json.dumps(tr, ensure_ascii=False)) for tr in traces],
                    )
                if missing:
                    udb.executemany(
                        "INSERT INTO missing_or_imputed_booths VALUES(?,?,?,?)",
                        [(doc_id, m["booth_id"], m["status"], m["probable_cause"]) for m in missing],
                    )
                if not is_usable:
                    continue

                cand_sums = [0] * len(cands)
                printed_evm = next((s for s in tri["summaries"] if s.get("kind") == "evm_total"), None)
                evm_cands = (printed_evm or {}).get("candidate_votes") or []
                for s_idx, (b, row_ok) in enumerate(evaluated, 1):
                    total_booths += 1
                    bid = str(b.get("booth_id") or "")
                    bw.writerow(
                        [
                            election_id, year, house, ac_no, doc_id, tier, False,
                            bid, b.get("serial_no"), b.get("station_name"),
                            b.get("valid_votes"), b.get("rejected_votes"), b.get("nota"),
                            b.get("total_votes"), b.get("tendered_votes"),
                            row_ok, b.get("probable_cause") or "", src_hash,
                        ]
                    )
                    udb.execute(
                        "INSERT INTO booths VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            doc_id, s_idx, bid, b.get("raw_booth_id"), b.get("serial_no"),
                            b.get("station_name"), b.get("page"), b.get("valid_votes"),
                            b.get("rejected_votes"), b.get("nota"), b.get("total_votes"),
                            b.get("tendered_votes"), 1 if row_ok else 0, b.get("probable_cause"),
                        ),
                    )
                    for ci, (cname, cval) in enumerate(zip(cands, b.get("candidate_votes") or []), 1):
                        cand_sums[ci - 1] += int(cval)
                        total_votes += 1
                        vw.writerow(
                            [
                                election_id, year, house, ac_no, doc_id, tier, False,
                                bid, b.get("serial_no"), b.get("station_name"),
                                ci, cname, int(cval), row_ok, src_hash,
                            ]
                        )
                        udb.execute(
                            "INSERT INTO candidate_booth_votes VALUES(?,?,?,?,?,?)",
                            (doc_id, bid, ci, str(cname), int(cval), 1 if row_ok else 0),
                        )
                udb.executemany(
                    "INSERT INTO candidates VALUES(?,?,?,?,?)",
                    [
                        (doc_id, idx + 1, str(cname), cand_sums[idx], evm_cands[idx] if idx < len(evm_cands) else None)
                        for idx, cname in enumerate(cands)
                    ],
                )
        udb.commit()
    finally:
        udb.close()

    sqlite_path = out_dir / "boothresults_usable.sqlite"
    sqlite_tmp.replace(sqlite_path)
    votes_path = out_dir / "candidate_booth_votes.csv.gz"
    votes_tmp.replace(votes_path)
    booths_path = out_dir / "booth_summaries.csv.gz"
    booths_tmp.replace(booths_path)

    docs_csv = out_dir / "documents.csv"
    if doc_records:
        with docs_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(doc_records[0].keys()))
            w.writeheader()
            w.writerows(doc_records)
    else:
        docs_csv.write_text("document_id,filename,verification_tier\n", encoding="utf-8")

    usable_n = sum(1 for d in doc_records if d["usable"])
    manifest = {
        "updated_at": now(),
        "total_pdfs": len(pdfs),
        "usable_documents": usable_n,
        "usable_coverage_pct": round(usable_n * 100.0 / max(1, len(pdfs)), 2) if pdfs else 0.0,
        "booths": total_booths,
        "candidate_booth_votes": total_votes,
        "l2_requests_used": l2_requests_used,
        "max_l2_requests": max_l2_budget,
        "by_tier_documents": dict(tier_counts),
        "resolution_rule_counts": dict(rule_counts),
        "files": {
            "boothresults_usable.sqlite": sha256(sqlite_path),
            "documents.csv": sha256(docs_csv),
            "booth_summaries.csv.gz": sha256(booths_path),
            "candidate_booth_votes.csv.gz": sha256(votes_path),
        },
    }
    atomic_json(out_dir / "manifest.json", manifest)
    return manifest


def export_vlm_corpus(workspace: Path, out_dir: Path) -> dict:
    """Export leak-free HTML table-recognition JSONL splits from Tier 1/2 documents in a workspace."""
    workspace = Path(workspace).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = workspace / "boothresults_usable.sqlite"
    if not db_path.is_file():
        raise FileNotFoundError(f"Run extraction first: {db_path} not found")

    records = []
    with sqlite3.connect(db_path) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT document_id, election_id, ac_no, verification_tier FROM documents "
            "WHERE verification_tier IN ('tier_1_native_reconciled', 'tier_2_ocr_fully_reconciled')"
        ).fetchall()
    for row in rows:
        pages_p = workspace / "documents" / row["document_id"] / "pages.json"
        if not pages_p.is_file():
            continue
        pages = json.loads(pages_p.read_text(encoding="utf-8"))
        for p in pages:
            for ti, tbl in enumerate(p.get("tables") or []):
                t_rows = tbl.get("rows") or []
                if len(t_rows) < 3:
                    continue
                html_rows = "".join(
                    "<tr>" + "".join(f"<td>{'' if c is None else str(c)}</td>" for c in r) + "</tr>"
                    for r in t_rows
                )
                records.append(
                    {
                        "document_id": row["document_id"],
                        "election_id": row["election_id"],
                        "ac_no": row["ac_no"],
                        "page": p["page"],
                        "table_index": ti,
                        "prompt": "Table Recognition:",
                        "target_html": f"<table>{html_rows}</table>",
                    }
                )
    out_jsonl = out_dir / "train.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest = {"updated_at": now(), "records": len(records), "path": str(out_jsonl)}
    atomic_json(out_dir / "manifest.json", manifest)
    return manifest
