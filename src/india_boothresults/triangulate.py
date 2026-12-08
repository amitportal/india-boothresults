"""Algorithmic Form 20 triangulation, error resolution & canonical booth standardisation.

Resolves recoverable OCR, layout, header, duplicate-zero, merged-cell, single-digit
confusion, elector-master, candidate-roster, AC-identity, and missing-serial issues
while preserving raw source provenance and explicit per-resolution audit traces.
Never modifies `booth-results.sqlite` (`accepted_native`) or raw `pages.json`.
"""

from __future__ import annotations

import copy
import difflib
import itertools
import math
import re
from collections import Counter

from .utils import content_issues

REGISTRY = {
    "india_boothresults.triangulate": {
        "scope": "post-2008 Gujarat S06 Form 20 standardisation & triangulation layer",
        "resource": "read_only_pipeline_and_eci_reference_sqlite",
        "input": "parsed result.json, raw pages.json, ECI results.sqlite & electors.sqlite",
        "output": "standardized booths (56A format), triangulated cells, resolution_traces, missing/reassigned records",
        "cancellation": "pure in-memory per-document transform",
        "recovery": "deterministic idempotent replay; raw source lineage preserved",
    }
}

_OCR_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "3": ("8",),
    "8": ("3", "0"),
    "1": ("7", "4"),
    "7": ("1", "2"),
    "5": ("6",),
    "6": ("5", "0"),
    "0": ("8", "6", "9"),
    "2": ("7",),
    "4": ("1",),
    "9": ("0",),
}


def standardize_booth_id(raw_id, serial_no=None) -> str:
    """Normalize auxiliary booth IDs to clean alphanumeric format: '56-A', '56(A)', '56/A' -> '56A'."""
    text = " ".join(str(raw_id or "").split())
    if not text and serial_no is not None:
        return str(serial_no)
    # Strip surrounding matching brackets/parentheses like [56] or (56) without stripping 220(A)
    if (text.startswith("[") and text.endswith("]")) or (
        text.startswith("(") and text.endswith(")")
    ):
        text = text[1:-1].strip()
    # Handle '<booth>/<total_booths>' (e.g. '1/326', '56A/326')
    slash_tot = re.fullmatch(r"0*(\d+)\s*([A-Za-z]{0,2})\s*/\s*\d+", text)
    if slash_tot:
        return f"{int(slash_tot.group(1))}{slash_tot.group(2).upper()}"
    # Handle '56-A', '56(A)', '56 (A)', '56/A', '56 A', '056A'
    aux = re.fullmatch(
        r"0*(\d+)\s*(?:[-–‐—/\s]+\s*([A-Za-z]{1,2})|\(\s*([A-Za-z]{1,2})\s*\)|([A-Za-z]{1,2}))",
        text,
    )
    if aux:
        num = int(aux.group(1))
        suf = (aux.group(2) or aux.group(3) or aux.group(4) or "").upper()
        return f"{num}{suf}"
    # Handle leading '<num>-<STATION NAME>' (e.g. '1-NEW NARODA-1', '56A-SCHOOL')
    lead_name = re.match(r"^0*(\d+)\s*([A-Za-z]{1,2})?\s*[-–]\s*[A-Za-z]", text)
    if lead_name and len(text) > 5:
        num = int(lead_name.group(1))
        suf = (lead_name.group(2) or "").upper()
        # Only treat single letter as aux suffix if followed by hyphen (e.g. '56A-SCHOOL')
        if suf and len(suf) <= 2:
            return f"{num}{suf}"
        return str(num)
    if re.fullmatch(r"0*\d+", text):
        return str(int(text))
    if serial_no is not None:
        return str(serial_no)
    return text


def booth_sort_key(booth_id: str, serial_no=None) -> tuple[int, str, int]:
    """Canonical ordering: 1, 2, ..., 89, 90, 90A, 90B, 91, ..., 348, 348A, 349."""
    m = re.fullmatch(r"(\d+)([A-Za-z]*)", str(booth_id or ""))
    if m:
        return (int(m.group(1)), m.group(2).upper(), int(serial_no or 0))
    return (10**9, str(booth_id or ""), int(serial_no or 0))


def _nonneg_int(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    text = " ".join(str(value or "").split())
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{2,3})+)", text):
        return None
    return int(text.replace(",", ""))


def _cosine_similarity(a: list[int | float], b: list[int | float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _norm_name(text: str) -> str:
    from .knowledge_base import normalize_inline_party_tag

    base, _ = normalize_inline_party_tag(text)
    return re.sub(r"[^a-z0-9\u0a80-\u0aff]", "", base.casefold())


def _single_digit_variants(val: int) -> list[int]:
    """Generate integer variants reachable by swapping 1 digit using known OCR confusions."""
    s = str(val)
    out = []
    for idx, ch in enumerate(s):
        for rep in _OCR_CONFUSIONS.get(ch, ()):
            cand_s = s[:idx] + rep + s[idx + 1 :]
            if len(cand_s) > 1 and cand_s[0] == "0":
                continue
            out.append(int(cand_s))
    return out


def build_all_contests_index(ref_db) -> dict[int, list[dict]]:
    """Index all contests in results.sqlite by candidate count for fast cross-AC verification."""
    if ref_db is None:
        return {}
    from .master import normalized
    from .master_reconcile import NOTA

    by_count: dict[int, list[dict]] = {}
    contests = ref_db.execute(
        "SELECT c.event_id, c.code, c.name, e.year, e.kind, e.election_family, e.label "
        "FROM contest_observation c JOIN election_observation e ON e.id = c.event_id "
        "WHERE e.year >= 2009"
    ).fetchall()
    tallies = ref_db.execute(
        "SELECT event_id, contest_code, source_row_ordinal, candidate_name, votes, evm_votes, postal_votes "
        "FROM candidate_tally ORDER BY event_id, contest_code, source_row_ordinal"
    ).fetchall()
    grouped: dict[tuple[str, str], list[dict]] = {}
    for t in tallies:
        if normalized(t["candidate_name"]) in NOTA:
            continue
        grouped.setdefault((t["event_id"], t["contest_code"]), []).append(dict(t))

    for c in contests:
        cands = grouped.get((c["event_id"], c["code"]), [])
        if not cands:
            continue
        vec = [
            int(x["evm_votes"]) if isinstance(x["evm_votes"], int) else int(x["votes"] or 0)
            for x in cands
        ]
        if sum(vec) <= 0:
            continue
        by_count.setdefault(len(cands), []).append(
            {
                "event_id": c["event_id"],
                "contest_code": c["code"],
                "contest_name": c["name"],
                "year": c["year"],
                "kind": c["kind"],
                "election_family": c["election_family"],
                "candidates": [x["candidate_name"] for x in cands],
                "votes_vec": vec,
                "votes_sum": sum(vec),
            }
        )
    return by_count


def _select_eci_contest(ref_db, receipt: dict) -> dict | None:
    if ref_db is None:
        return None
    try:
        from .master import normalized
        from .master_reconcile import NOTA
        from .reference_scope import select_observation

        selected, _alts, status = select_observation(ref_db, receipt)
        if not selected or status != "selected":
            return None
        rows = ref_db.execute(
            "SELECT source_row_ordinal, candidate_name, raw_party, votes, evm_votes, postal_votes "
            "FROM candidate_tally WHERE event_id=? AND contest_code=? ORDER BY source_row_ordinal",
            (selected["id"], selected["code"]),
        ).fetchall()
        cands = [dict(r) for r in rows if normalized(r["candidate_name"]) not in NOTA]
        if not cands:
            return None
        evm_vec = [
            int(c["evm_votes"]) if isinstance(c["evm_votes"], int) else None
            for c in cands
        ]
        tot_vec = [int(c["votes"] or 0) for c in cands]
        use_evm = all(v is not None for v in evm_vec)
        vec = [int(v) for v in evm_vec] if use_evm else tot_vec
        return {
            "event_id": selected["id"],
            "contest_code": selected["code"],
            "authority": selected.get("authority"),
            "candidates": [c["candidate_name"] for c in cands],
            "votes_vec": vec,
            "votes_sum": sum(vec),
            "using_evm": use_evm,
        }
    except Exception:  # noqa: BLE001
        return None


def _recover_raw_rows_from_pages(
    pages_data: list[dict],
    cur_res: dict,
    n_cands: int,
    printed_evm_vec: list[int] | None,
    eci_vec: list[int] | None,
    traces: list[dict],
) -> list[dict]:
    """Recover skipped rows via blank-zero, single-blank, merged-cell split & drift-shift."""
    if not pages_data or n_cands <= 0:
        return []
    from .layout_classification import (
        _is_column_number_guide_row,
        _looks_like_data_row,
        classify,
    )

    # Determine primary page-1 layout geometry.
    ref_layout = None
    for p in pages_data:
        for t in p.get("tables") or []:
            rows = t.get("rows") or []
            cls = classify(rows[:4])
            if cls["layout"] != "unclassified":
                cm = cls["column_map"]
                if cm["candidate_end_exclusive"] - cm["candidate_start"] == n_cands:
                    ref_layout = cls
                    break
        if ref_layout:
            break
    if ref_layout is None:
        return []

    cm = ref_layout["column_map"]
    start = cm["candidate_start"]
    end = cm["candidate_end_exclusive"]
    valid_c = cm["valid_votes"]
    rej_c = cm.get("rejected_votes")
    nota_c = cm.get("nota")
    tot_c = cm.get("total_votes")
    ten_c = cm.get("tendered_votes")
    width = ref_layout["columns"]
    nota_before = ref_layout["layout"] == "english_form20a_nota_before_valid"

    existing_pos = {
        (b.get("page"), b.get("table"), b.get("row"))
        for b in (cur_res.get("booths") or [])
    }
    existing_bids = {
        standardize_booth_id(b.get("booth_id"), b.get("serial_no"))
        for b in (cur_res.get("booths") or [])
    }
    col_sums = [0] * n_cands
    for b in cur_res.get("booths") or []:
        for i, v in enumerate(b.get("candidate_votes") or []):
            if i < n_cands and isinstance(v, int):
                col_sums[i] += v
    target_vec = printed_evm_vec or eci_vec
    recovered: list[dict] = []

    def _try_make_booth(page_no, ti, ri, row_cells, shift=0):
        s_i = start + shift
        e_i = end + shift
        v_i = (valid_c + shift) if isinstance(valid_c, int) else None
        if s_i < 1 or e_i > len(row_cells) or (v_i is not None and v_i >= len(row_cells)):
            return None
        lead_raw = " ".join(str(row_cells[0] or "").split())
        if lead_raw and not re.match(r"^\d+(?:\s*[-/]\s*(?:\d+|[A-Za-z]{1,2})|\s*\([A-Za-z]{1,2}\)|[A-Za-z]{1,2})?$", lead_raw):
            return None
        if not lead_raw and not (
            s_i >= 2
            and re.fullmatch(r"\d+(?:\s*[-/]?\s*[A-Za-z]{1,2})?", str(row_cells[1] or "").strip())
        ):
            return None
        bid_raw = (
            " ".join(str(row_cells[1] or "").split())
            if s_i >= 2 and re.match(r"^\d+", str(row_cells[1] or "").strip())
            else lead_raw
        )
        std_bid = standardize_booth_id(bid_raw, None)
        if std_bid in existing_bids:
            return None
        vv = _nonneg_int(row_cells[v_i]) if v_i is not None else None
        if vv is not None and vv > 4000:
            return None
        c_slice = row_cells[s_i:e_i]
        parsed = [_nonneg_int(x) for x in c_slice]
        blanks = [idx for idx, x in enumerate(c_slice) if not str(x or "").strip()]
        invalid_nonblank = [
            idx
            for idx, (raw_x, val_x) in enumerate(zip(c_slice, parsed))
            if val_x is None and str(raw_x or "").strip()
        ]
        if invalid_nonblank:
            return None
        nv = (
            _nonneg_int(row_cells[nota_c + shift])
            if nota_c is not None and 0 <= nota_c + shift < len(row_cells)
            else None
        )
        rv = (
            _nonneg_int(row_cells[rej_c + shift])
            if rej_c is not None and 0 <= rej_c + shift < len(row_cells)
            else None
        )
        tv = (
            _nonneg_int(row_cells[tot_c + shift])
            if tot_c is not None and 0 <= tot_c + shift < len(row_cells)
            else None
        )
        tenv = (
            _nonneg_int(row_cells[ten_c + shift])
            if ten_c is not None and 0 <= ten_c + shift < len(row_cells)
            else None
        )

        # Case A: All integer cells valid (e.g. drift page recovery)
        if not blanks and vv is not None and lead_raw:
            c_vals = [int(v) for v in parsed]
            ok = sum(c_vals) == vv or (nota_before and nv is not None and sum(c_vals) + nv == vv)
            if not ok:
                return None
            return {
                "page": page_no,
                "table": ti,
                "row": ri,
                "kind": "booth",
                "serial_no": int(re.match(r"(\d+)", lead_raw).group(1)),
                "booth_id": bid_raw,
                "station_name": str(row_cells[1]).strip() if s_i >= 2 else None,
                "candidate_votes": c_vals,
                "valid_votes": vv,
                "rejected_votes": rv,
                "nota": nv,
                "total_votes": tv,
                "tendered_votes": tenv,
            }

        # Case B: Subset of candidate cells blank while printed candidates ALREADY sum to valid_votes
        printed_sum = sum(v for v in parsed if v is not None)
        if vv is not None and lead_raw and (printed_sum == vv or (nota_before and nv is not None and printed_sum + nv == vv)):
            c_vals = [0 if v is None else int(v) for v in parsed]
            traces.append(
                {
                    "rule": "blank_candidates_zero_by_exact_row_valid_sum",
                    "page": page_no,
                    "row": ri,
                    "booth_id": std_bid,
                    "blank_columns": blanks,
                    "valid_votes": vv,
                }
            )
            return {
                "page": page_no,
                "table": ti,
                "row": ri,
                "kind": "booth",
                "serial_no": int(re.match(r"(\d+)", lead_raw).group(1)),
                "booth_id": bid_raw,
                "station_name": str(row_cells[1]).strip() if s_i >= 2 else None,
                "candidate_votes": c_vals,
                "valid_votes": vv,
                "rejected_votes": rv,
                "nota": nv,
                "total_votes": tv,
                "tendered_votes": tenv,
                "probable_cause": "blank_candidate_cells_zero_by_exact_row_sum",
            }

        # Case C: Exactly 1 blank candidate cell triangulated from row valid_votes + column deficit
        if vv is not None and lead_raw and len(blanks) == 1:
            k = blanks[0]
            rem = vv - printed_sum - (nv if (nota_before and nv is not None) else 0)
            if rem < 0 and nota_before:
                rem = vv - printed_sum
            if 0 <= rem <= 2500:
                col_ok = True
                if target_vec is not None and k < len(target_vec):
                    old_gap = abs(target_vec[k] - col_sums[k])
                    new_gap = abs(target_vec[k] - (col_sums[k] + rem))
                    col_ok = new_gap <= old_gap
                if col_ok:
                    c_vals = [rem if idx == k else int(v) for idx, v in enumerate(parsed)]
                    col_sums[k] += rem
                    traces.append(
                        {
                            "rule": "single_blank_row_and_column_triangulation",
                            "page": page_no,
                            "row": ri,
                            "booth_id": std_bid,
                            "candidate_index": k + 1,
                            "imputed_votes": rem,
                            "raw_value": None,
                        }
                    )
                    return {
                        "page": page_no,
                        "table": ti,
                        "row": ri,
                        "kind": "booth",
                        "serial_no": int(re.match(r"(\d+)", lead_raw).group(1)),
                        "booth_id": bid_raw,
                        "station_name": str(row_cells[1]).strip() if s_i >= 2 else None,
                        "candidate_votes": c_vals,
                        "valid_votes": vv,
                        "rejected_votes": rv,
                        "nota": nv,
                        "total_votes": tv,
                        "tendered_votes": tenv,
                        "probable_cause": f"single_blank_cell_triangulated_cand_{k + 1}={rem}",
                    }

        # Case D: Partial top-edge continuation booth row (e.g. [None, '18', c1..cK, nota, None..])
        # where serial_no & valid_votes were cropped at the page edge but all K candidates are valid integers.
        if (
            not lead_raw
            and s_i >= 2
            and re.fullmatch(r"\d+(?:\s*[-/]?\s*[A-Za-z]{1,2})?", str(row_cells[1] or "").strip())
            and vv is None
            and not blanks
            and not invalid_nonblank
        ):
            c_vals = [int(v) for v in parsed]
            computed_vv = sum(c_vals) + (nv if (nota_before and nv is not None) else 0)
            if 1 <= computed_vv <= 3000:
                bid_only = " ".join(str(row_cells[1] or "").split())
                std_edge_bid = standardize_booth_id(bid_only, None)
                if std_edge_bid not in existing_bids:
                    traces.append(
                        {
                            "rule": "partial_edge_booth_recovered_from_complete_candidate_cells",
                            "page": page_no,
                            "row": ri,
                            "booth_id": std_edge_bid,
                            "computed_valid_votes": computed_vv,
                        }
                    )
                    return {
                        "page": page_no,
                        "table": ti,
                        "row": ri,
                        "kind": "booth",
                        "serial_no": int(re.match(r"(\d+)", bid_only).group(1)),
                        "booth_id": bid_only,
                        "station_name": None,
                        "candidate_votes": c_vals,
                        "valid_votes": computed_vv,
                        "rejected_votes": rv,
                        "nota": nv,
                        "total_votes": tv,
                        "tendered_votes": tenv,
                        "probable_cause": "partial_edge_row_valid_computed_from_complete_candidates",
                    }
        return None

    for page in pages_data:
        pno = page["page"]
        for ti, table in enumerate(page.get("tables") or []):
            rows = table.get("rows") or []
            if len(rows) < 2:
                continue
            cls = classify(rows[:4])
            page_has_parsed = any(
                b.get("page") == pno and b.get("table") == ti
                for b in (cur_res.get("booths") or [])
            )

            # 1) Drift / shifted page recovery on pages with 0 parsed booths
            if not page_has_parsed and pno >= 2 and len(rows) >= 3:
                drows = [
                    (ri, r)
                    for ri, r in enumerate(rows)
                    if _looks_like_data_row(r) and not _is_column_number_guide_row(r)
                ]
                if len(drows) >= 3:
                    best_shift = None
                    best_rows = []
                    for shift in (0, -1, 1):
                        cand_rows = []
                        for ri, r in drows:
                            b = _try_make_booth(pno, ti, ri, r, shift=shift)
                            if b is not None and not b.get("probable_cause"):
                                cand_rows.append(b)
                        if len(cand_rows) >= max(3, int(len(drows) * 0.70)) and len(cand_rows) > len(best_rows):
                            best_shift = shift
                            best_rows = cand_rows
                    if best_shift is not None and best_rows:
                        for b in best_rows:
                            std_bid = standardize_booth_id(b["booth_id"], b["serial_no"])
                            existing_bids.add(std_bid)
                            existing_pos.add((pno, ti, b["row"]))
                            recovered.append(b)
                        traces.append(
                            {
                                "rule": "drift_page_recovered_by_column_shift",
                                "page": pno,
                                "table": ti,
                                "shift": best_shift,
                                "booths_recovered": len(best_rows),
                            }
                        )
                        continue

            # 2) Recover individual skipped rows (blank cells or merged cells) on parsed tables
            if cls["layout"] == "unclassified" and not page_has_parsed:
                continue
            for ri, r in enumerate(rows):
                if (pno, ti, ri) in existing_pos or _is_column_number_guide_row(r):
                    continue
                if len(r) == width:
                    b = _try_make_booth(pno, ti, ri, r, shift=0)
                    if b is not None:
                        existing_bids.add(standardize_booth_id(b["booth_id"], b["serial_no"]))
                        existing_pos.add((pno, ti, ri))
                        recovered.append(b)
                        continue
                # 3) Merged cell splitting (whitespace-separated OR 2-part digit split when len == width - 1)
                if len(r) == width - 1:
                    # Try whitespace-separated numbers first (e.g. '13 9')
                    expanded_candidates = []
                    for ci, cell_val in enumerate(r):
                        txt = " ".join(str(cell_val or "").split())
                        parts = txt.split(" ")
                        if len(parts) == 2 and all(re.fullmatch(r"\d+", p) for p in parts):
                            expanded_candidates.append(
                                (ci, txt, [*r[:ci], parts[0], parts[1], *r[ci + 1 :]], "whitespace")
                            )
                    if not expanded_candidates:
                        # Try splitting one multi-digit cell in candidate/tail region into 2 adjacent ints
                        for ci in range(start, len(r)):
                            txt = " ".join(str(r[ci] or "").split())
                            if re.fullmatch(r"\d{2,4}", txt):
                                for cut in range(1, len(txt)):
                                    a, b_part = txt[:cut], txt[cut:]
                                    if (len(a) > 1 and a[0] == "0") or (len(b_part) > 1 and b_part[0] == "0"):
                                        continue
                                    expanded_candidates.append(
                                        (ci, txt, [*r[:ci], a, b_part, *r[ci + 1 :]], "digit_split")
                                    )
                    valid_splits = []
                    for ci, raw_tok, cand_r, how in expanded_candidates:
                        b = _try_make_booth(pno, ti, ri, cand_r, shift=0)
                        if b is not None and not b.get("probable_cause"):
                            # Also require total_votes equation if total_votes is present
                            tv_ok = True
                            if b["total_votes"] is not None:
                                r_v = b["rejected_votes"] or 0
                                n_v = b["nota"] or 0
                                tv_ok = (
                                    b["valid_votes"] + r_v + n_v == b["total_votes"]
                                    or (nota_before and b["valid_votes"] + r_v == b["total_votes"])
                                )
                            if tv_ok:
                                valid_splits.append((ci, raw_tok, b, how))
                    if len(valid_splits) == 1:
                        ci, raw_tok, b, how = valid_splits[0]
                        b["probable_cause"] = f"merged_cell_{how}_col_{ci}:{raw_tok}"
                        existing_bids.add(standardize_booth_id(b["booth_id"], b["serial_no"]))
                        existing_pos.add((pno, ti, ri))
                        recovered.append(b)
                        traces.append(
                            {
                                "rule": "merged_numeric_cell_split_verified_by_sums",
                                "method": how,
                                "page": pno,
                                "row": ri,
                                "column": ci,
                                "raw_token": raw_tok,
                                "booth_id": standardize_booth_id(b["booth_id"], b["serial_no"]),
                            }
                        )
    return recovered


def _repair_ocr_digit_confusions(
    booths: list[dict],
    n_cands: int,
    printed_evm_vec: list[int] | None,
    eci_vec: list[int] | None,
    traces: list[dict],
) -> None:
    """Repair single-digit OCR confusions ONLY when row sum AND total/column deficit both agree."""
    if not booths or n_cands <= 0:
        return
    target_vec = printed_evm_vec or eci_vec
    col_sums = [0] * n_cands
    for b in booths:
        for i, v in enumerate(b.get("candidate_votes") or []):
            if i < n_cands and isinstance(v, int):
                col_sums[i] += v

    for b in booths:
        cv = b.get("candidate_votes")
        vv = b.get("valid_votes")
        if not isinstance(cv, list) or len(cv) != n_cands or not isinstance(vv, int):
            continue
        if any(not isinstance(v, int) or isinstance(v, bool) for v in cv):
            continue
        nota_before = b.get("layout_class") == "english_form20a_nota_before_valid"
        nv = b.get("nota") if isinstance(b.get("nota"), int) else 0
        rv = b.get("rejected_votes") if isinstance(b.get("rejected_votes"), int) else 0
        tv = b.get("total_votes") if isinstance(b.get("total_votes"), int) else None

        cand_sum = sum(cv)
        if cand_sum == vv or (nota_before and cand_sum + nv == vv):
            # Row candidate sum holds; check row_total_sum for 1-digit confusion on total_votes
            if tv is not None:
                expected_tv = vv + rv + (0 if (nota_before and cand_sum + nv == vv) else nv)
                if tv != expected_tv and expected_tv in _single_digit_variants(tv):
                    b["total_votes"] = expected_tv
                    traces.append(
                        {
                            "rule": "ocr_digit_confusion_row_total_verified",
                            "booth_id": b.get("booth_id"),
                            "from": tv,
                            "to": expected_tv,
                        }
                    )
            continue

        # 1) Check if valid_votes itself has a 1-digit OCR confusion matching BOTH cand_sum AND total_votes
        if tv is not None:
            implied_vv = tv - rv - (0 if nota_before else nv)
            if implied_vv == cand_sum and implied_vv in _single_digit_variants(vv):
                old_vv = vv
                b["valid_votes"] = implied_vv
                traces.append(
                    {
                        "rule": "ocr_digit_confusion_valid_total_verified",
                        "booth_id": b.get("booth_id"),
                        "from": old_vv,
                        "to": implied_vv,
                    }
                )
                continue

        # 2) Check if uniquely 1 candidate cell has a 1-digit confusion fixing BOTH row sum AND column deficit
        if target_vec is None or len(target_vec) != n_cands:
            continue
        delta = vv - cand_sum
        matches = []
        for k, old_v in enumerate(cv):
            new_v = old_v + delta
            if new_v >= 0 and new_v in _single_digit_variants(old_v):
                col_deficit = target_vec[k] - col_sums[k]
                if abs(col_deficit - delta) < abs(col_deficit) and (
                    (col_deficit > 0 and delta > 0) or (col_deficit < 0 and delta < 0)
                ):
                    matches.append((k, old_v, new_v))
        if len(matches) == 1:
            k, old_v, new_v = matches[0]
            cv[k] = new_v
            col_sums[k] += delta
            b["probable_cause"] = f"ocr_digit_confusion_cand_{k + 1}:{old_v}->{new_v}"
            traces.append(
                {
                    "rule": "ocr_digit_confusion_row_and_col_verified",
                    "booth_id": b.get("booth_id"),
                    "candidate_index": k + 1,
                    "from": old_v,
                    "to": new_v,
                }
            )


def _repair_exact_2d_residuals(
    booths: list[dict],
    n_cands: int,
    printed_evm: dict | None,
    eci_vec: list[int] | None,
    traces: list[dict],
    rem_checks: list[str],
) -> None:
    """Apply exact 2D horizontal+vertical residual proofs (Rules A & B) with zero guesswork."""
    if not booths or n_cands <= 0:
        return
    bad_rows = []
    for idx, b in enumerate(booths):
        cv = b.get("candidate_votes") or []
        vv = b.get("valid_votes")
        if len(cv) != n_cands or any(not isinstance(v, int) for v in cv) or not isinstance(vv, int):
            continue
        nota = b.get("nota") if isinstance(b.get("nota"), int) else 0
        nota_before = b.get("layout_class") == "english_form20a_nota_before_valid"
        csum = sum(cv)
        if csum != vv and not (nota_before and csum + nota == vv):
            bad_rows.append((idx, b, vv - csum))
    if len(bad_rows) != 1:
        return

    idx, b, delta = bad_rows[0]
    cv = b["candidate_votes"]
    csum = sum(cv)
    rv = b.get("rejected_votes") if isinstance(b.get("rejected_votes"), int) else 0
    nv = b.get("nota") if isinstance(b.get("nota"), int) else 0

    # Rule A: Single booth valid_votes error proved by exact vertical EVM valid_votes residual
    if printed_evm and isinstance(printed_evm.get("valid_votes"), int):
        sum_vv = sum(x["valid_votes"] for x in booths if isinstance(x.get("valid_votes"), int))
        vert_vv_diff = sum_vv - printed_evm["valid_votes"]
        if vert_vv_diff == delta and delta != 0:
            old_vv = b["valid_votes"]
            old_tv = b.get("total_votes")
            b["valid_votes"] = csum
            if isinstance(old_tv, int):
                b["total_votes"] = csum + rv + nv
            b["probable_cause"] = f"valid_votes_repaired_by_exact_vertical_evm_residual:{old_vv}->{csum}"
            traces.append(
                {
                    "rule": "single_row_valid_total_repaired_by_exact_vertical_evm_residual",
                    "booth_id": b.get("booth_id"),
                    "from_valid": old_vv,
                    "to_valid": csum,
                    "from_total": old_tv,
                    "to_total": b.get("total_votes"),
                    "delta": delta,
                }
            )
            for chk in ("row_candidate_sum", "row_total_sum", "evm_metric_sum"):
                if chk in rem_checks:
                    rem_checks.remove(chk)
            return

    # Rule B: Single candidate cell error proved by exact 2D intersection (row delta == unique col deficit)
    target_vec = (
        printed_evm.get("candidate_votes")
        if printed_evm and len(printed_evm.get("candidate_votes") or []) == n_cands
        else eci_vec
    )
    if target_vec and len(target_vec) == n_cands:
        col_sums = [0] * n_cands
        for x in booths:
            for k, v in enumerate(x.get("candidate_votes") or []):
                if k < n_cands and isinstance(v, int):
                    col_sums[k] += v
        exact_cols = [
            k
            for k in range(n_cands)
            if (target_vec[k] - col_sums[k]) == delta and (cv[k] + delta) >= 0
        ]
        if len(exact_cols) == 1:
            k = exact_cols[0]
            old_v = cv[k]
            new_v = old_v + delta
            cv[k] = new_v
            b["probable_cause"] = f"2d_exact_intersection_cand_{k + 1}:{old_v}->{new_v}"
            traces.append(
                {
                    "rule": "single_cell_2d_row_and_col_exact_intersection_repair",
                    "booth_id": b.get("booth_id"),
                    "candidate_index": k + 1,
                    "from": old_v,
                    "to": new_v,
                    "delta": delta,
                }
            )
            for chk in ("row_candidate_sum", "candidate_evm_sum"):
                if chk in rem_checks:
                    rem_checks.remove(chk)


def _repair_dropped_zero_candidate_column(
    booths: list[dict],
    n_cands: int,
    printed_evm_vec: list[int] | None,
    eci_vec: list[int] | None,
    traces: list[dict],
    rem_checks: list[str],
) -> None:
    """Rule C: Recover shifted tables where 1 near-zero candidate column was dropped (trailing None)."""
    target_vec = printed_evm_vec or eci_vec
    if not booths or n_cands < 4 or not target_vec or len(target_vec) != n_cands:
        return
    shifted_rows = []
    for b in booths:
        cv = b.get("candidate_votes") or []
        vv = b.get("valid_votes")
        rv = b.get("rejected_votes")
        nv = b.get("nota")
        ten = b.get("tendered_votes")
        if (
            len(cv) == n_cands
            and all(isinstance(v, int) for v in cv)
            and isinstance(vv, int)
            and isinstance(rv, int)
            and isinstance(nv, int)
            and ten is None
            and sum(cv[:-1]) == cv[-1]
            and cv[-1] + vv + rv == nv
        ):
            shifted_rows.append(b)
    if len(shifted_rows) < max(5, int(len(booths) * 0.5)):
        return
    # Sum the n_cands - 1 candidate columns across shifted rows
    obs = [0] * (n_cands - 1)
    for b in shifted_rows:
        for i in range(n_cands - 1):
            obs[i] += b["candidate_votes"][i]
    # Find unique candidate index k_zero whose insertion of 0 matches target_vec with cosine >= 0.995
    tot_target = max(1, sum(target_vec))
    best = []
    for k_zero in range(n_cands):
        if target_vec[k_zero] / tot_target > 0.01:
            continue
        padded = [*obs[:k_zero], 0, *obs[k_zero:]]
        cos = _cosine_similarity(padded, target_vec)
        if cos >= 0.995:
            best.append((cos, target_vec[k_zero], k_zero))
    if not best:
        return
    best.sort(key=lambda x: (-x[0], x[1]))
    cos, ref_zero_votes, k_zero = best[0]
    for b in shifted_rows:
        cv = b["candidate_votes"]
        real_valid = cv[-1]
        real_rej = b["valid_votes"]
        real_nota = b["rejected_votes"]
        real_tot = b["nota"]
        real_ten = b["total_votes"]
        b["candidate_votes"] = [*cv[:k_zero], 0, *cv[k_zero:-1]]
        b["valid_votes"] = real_valid
        b["rejected_votes"] = real_rej
        b["nota"] = real_nota
        b["total_votes"] = real_tot
        b["tendered_votes"] = real_ten
        b["probable_cause"] = f"dropped_zero_cand_col_{k_zero + 1}_realigned"
    traces.append(
        {
            "rule": "dropped_zero_candidate_column_realigned_by_eci_vector",
            "inserted_candidate_index": k_zero + 1,
            "rows_realigned": len(shifted_rows),
            "cosine": round(cos, 5),
            "ref_votes_at_dropped_col": ref_zero_votes,
        }
    )
    if all(
        isinstance(b.get("valid_votes"), int)
        and sum(b.get("candidate_votes") or []) == b["valid_votes"]
        for b in booths
    ):
        for chk in ("row_candidate_sum", "row_total_sum"):
            if chk in rem_checks:
                rem_checks.remove(chk)


def _restore_omitted_zero_candidate_column(
    candidates: list[str],
    booths: list[dict],
    summaries: list[dict],
    eci_info: dict | None,
    traces: list[dict],
) -> list[str]:
    """Restore a single omitted near-zero candidate column using ECI vote-vector alignment."""
    if not eci_info or not booths or not candidates:
        return candidates
    eci_cands = eci_info.get("candidates") or []
    eci_vec = eci_info.get("votes_vec") or []
    eci_sum = max(1, int(eci_info.get("votes_sum") or 0))
    if len(candidates) != len(eci_cands) - 1 or len(eci_vec) != len(eci_cands):
        return candidates

    n_obs = len(candidates)
    obs = [0] * n_obs
    for b in booths:
        cv = b.get("candidate_votes") or []
        for i in range(min(n_obs, len(cv))):
            if isinstance(cv[i], int):
                obs[i] += cv[i]
    if sum(obs) <= 0:
        return candidates

    hits: list[tuple[float, int, int, float]] = []
    for k_zero in range(len(eci_cands)):
        if eci_vec[k_zero] / eci_sum > 0.015:
            continue
        padded = [*obs[:k_zero], 0, *obs[k_zero:]]
        cos = _cosine_similarity(padded, eci_vec)
        ratio = sum(padded) / eci_sum
        if cos >= 0.995 and 0.65 <= ratio <= 1.06:
            hits.append((cos, eci_vec[k_zero], k_zero, ratio))
    if not hits:
        return candidates
    hits.sort(key=lambda x: (-x[0], x[1], x[2]))
    best_cos, ref_votes, k_zero, best_ratio = hits[0]
    if len(hits) > 1:
        sec_cos, _sec_votes, sec_k, _sec_ratio = hits[1]
        if (best_cos - sec_cos) < 0.002 and abs(k_zero - sec_k) > 1:
            return candidates

    for b in booths:
        cv = b.get("candidate_votes") or []
        if len(cv) == n_obs:
            b["candidate_votes"] = [*cv[:k_zero], 0, *cv[k_zero:]]
            if not b.get("probable_cause"):
                b["probable_cause"] = f"omitted_zero_cand_col_{k_zero + 1}_restored"
    for s in summaries:
        cv = s.get("candidate_votes") or []
        if len(cv) == n_obs:
            s["candidate_votes"] = [*cv[:k_zero], 0, *cv[k_zero:]]

    traces.append(
        {
            "rule": "omitted_zero_candidate_column_restored_by_eci_vector",
            "inserted_candidate_index": k_zero + 1,
            "candidate_name": eci_cands[k_zero],
            "cosine": round(best_cos, 5),
            "coverage_ratio": round(best_ratio, 4),
            "ref_votes_at_omitted_col": ref_votes,
        }
    )
    return list(eci_cands)


def triangulate_document(
    cur_res: dict,
    receipt: dict,
    *,
    doc_id: str | None = None,
    state: str = "",
    pages: list[dict] | None = None,
    ref_db=None,
    turnout_groups: dict | None = None,
    all_contests_index: dict[int, list[dict]] | None = None,
) -> dict:
    """Apply all algorithmic resolution & standardisation passes with full audit traces."""
    doc_id = doc_id or (cur_res.get("document") or {}).get("document_id") or receipt.get("document_id") or ""
    pages_data = pages
    traces: list[dict] = []
    candidates = list(cur_res.get("candidates") or [])
    booths = copy.deepcopy(cur_res.get("booths") or [])
    summaries = copy.deepcopy(cur_res.get("summaries") or [])
    raw_issue_checks = {
        i.get("check", "") for i in (cur_res.get("issues") or []) if isinstance(i, dict) and i.get("check")
    }
    for h_chk in ("house_identity_mismatch", "house_identity_unreadable"):
        if h_chk in raw_issue_checks:
            traces.append({"rule": "house_identity_ignored_non_blocking", "check": h_chk})
    rem_checks = sorted(
        {i.get("check", "") for i in content_issues(cur_res) if i.get("check")}
    )
    electors = cur_res.get("electors")
    electors_source = "pdf_header" if electors is not None else None

    eci_info = _select_eci_contest(ref_db, receipt)
    eci_vec = eci_info["votes_vec"] if eci_info else None
    printed_evm = next((s for s in summaries if s.get("kind") == "evm_total"), None)
    printed_evm_vec = (
        printed_evm.get("candidate_votes")
        if printed_evm and len(printed_evm.get("candidate_votes") or []) == len(candidates)
        else None
    )

    # 1. Backfill electors from ECI turnout master (electors.sqlite)
    if (electors is None or "elector_count_missing_or_inconsistent" in rem_checks) and turnout_groups:
        from . import turnout_reference

        t_rows, _basis = turnout_reference.match(turnout_groups, receipt)
        if len(t_rows) == 1 and isinstance(t_rows[0].get("electors"), int):
            electors = t_rows[0]["electors"]
            electors_source = "eci_turnout_master"
            if "elector_count_missing_or_inconsistent" in rem_checks:
                rem_checks.remove("elector_count_missing_or_inconsistent")
                traces.append(
                    {
                        "rule": "electors_supplied_from_eci_turnout_master",
                        "electors": electors,
                    }
                )

    # 2. Recover dropped raw rows (subset-blank zero, single-blank, merged-cell split, drift shift)
    if pages_data and candidates and state not in ("native_finalised", "source_unavailable"):
        recovered = _recover_raw_rows_from_pages(
            pages_data, cur_res, len(candidates), printed_evm_vec, eci_vec, traces
        )
        if recovered:
            booths.extend(recovered)
            if "invalid_numeric_cell" in rem_checks and any(
                t["rule"]
                in (
                    "blank_candidates_zero_by_exact_row_valid_sum",
                    "single_blank_row_and_column_triangulation",
                )
                for t in traces
            ):
                rem_checks.remove("invalid_numeric_cell")

    # 3. Dropped-column realignment (Rule C) + Single-digit OCR confusion repair
    if booths and candidates and state != "native_finalised":
        _repair_dropped_zero_candidate_column(
            booths, len(candidates), printed_evm_vec, eci_vec, traces, rem_checks
        )
        before_traces = len(traces)
        _repair_ocr_digit_confusions(
            booths, len(candidates), printed_evm_vec, eci_vec, traces
        )
        if len(traces) > before_traces:
            if "row_candidate_sum" in rem_checks and all(
                isinstance(b.get("valid_votes"), int)
                and sum(v for v in (b.get("candidate_votes") or []) if isinstance(v, int)) == b["valid_votes"]
                for b in booths
            ):
                rem_checks.remove("row_candidate_sum")
            if printed_evm_vec and "candidate_evm_sum" in rem_checks:
                new_cols = [0] * len(candidates)
                for b in booths:
                    for i, v in enumerate(b.get("candidate_votes") or []):
                        if i < len(new_cols) and isinstance(v, int):
                            new_cols[i] += v
                if new_cols == printed_evm_vec:
                    rem_checks.remove("candidate_evm_sum")

    # 4. Standardize booth IDs (56A), delete all-zero duplicates, deduplicate & sort canonically
    grouped_by_bid: dict[str, list[dict]] = {}
    for b in booths:
        raw_bid = b.get("booth_id")
        std_bid = standardize_booth_id(raw_bid, b.get("serial_no"))
        b["raw_booth_id"] = raw_bid
        b["booth_id"] = std_bid
        grouped_by_bid.setdefault(std_bid, []).append(b)

    cleaned_booths: list[dict] = []
    dropped_zero_dups = 0
    dropped_exact_dups = 0
    for std_bid, occs in grouped_by_bid.items():
        if len(occs) == 1:
            cleaned_booths.append(occs[0])
            continue
        nonzero = [
            x
            for x in occs
            if (x.get("valid_votes") or 0) > 0
            or sum(v for v in (x.get("candidate_votes") or []) if isinstance(v, int)) > 0
        ]
        if nonzero and len(nonzero) < len(occs):
            dropped = len(occs) - len(nonzero)
            dropped_zero_dups += dropped
            traces.append(
                {
                    "rule": "dropped_all_zero_duplicate_booth",
                    "booth_id": std_bid,
                    "dropped_count": dropped,
                    "kept_pages": [x.get("page") for x in nonzero],
                }
            )
            occs = nonzero
        seen_sigs = set()
        for x in occs:
            sig = (tuple(x.get("candidate_votes") or ()), x.get("valid_votes"))
            if sig in seen_sigs:
                dropped_exact_dups += 1
                traces.append(
                    {
                        "rule": "dropped_exact_duplicate_booth_row",
                        "booth_id": std_bid,
                        "page": x.get("page"),
                    }
                )
                continue
            seen_sigs.add(sig)
            cleaned_booths.append(x)

    cleaned_booths.sort(key=lambda b: booth_sort_key(b["booth_id"], b.get("serial_no")))
    booths = cleaned_booths

    if dropped_zero_dups or dropped_exact_dups:
        bid_counts = Counter(b["booth_id"] for b in booths)
        if all(c == 1 for c in bid_counts.values()):
            for chk in ("duplicate_booth_id", "duplicate_serial_no", "booth_order"):
                if chk in rem_checks:
                    rem_checks.remove(chk)

    # 4b. Exact 2D horizontal+vertical residual repair (Rules A & B, post duplicate cleanup)
    if booths and candidates and state != "native_finalised":
        _repair_exact_2d_residuals(
            booths, len(candidates), printed_evm, eci_vec, traces, rem_checks
        )

    # 4b2. Indian Auxiliary Booth Cumulative Step Invariant (serial_no - base_booth_id == aux_count_so_far)
    offsets: list[int] = []
    for b in booths:
        ser = b.get("serial_no")
        m_base = re.fullmatch(r"(\d+)[A-Za-z]*", str(b.get("booth_id") or ""))
        if isinstance(ser, int) and m_base:
            offsets.append(ser - int(m_base.group(1)))
    if len(offsets) >= 10:
        nondec = sum(1 for a, b_off in itertools.pairwise(offsets) if b_off >= a)
        max_off = max(offsets)
        if max_off > 0 and min(offsets) >= 0 and nondec / max(1, len(offsets) - 1) >= 0.95:
            traces.append(
                {
                    "rule": "auxiliary_booth_serial_offset_verified",
                    "max_serial_minus_booth_offset": max_off,
                    "implied_auxiliary_booths": max_off,
                    "booths_checked": len(offsets),
                }
            )

    # 4c. Restore a single omitted near-zero candidate column before ECI roster matching
    if booths and candidates and eci_info and state != "native_finalised":
        candidates = _restore_omitted_zero_candidate_column(
            candidates, booths, summaries, eci_info, traces
        )

    # 5. Candidate roster & AC identity verification via ECI vote-distribution vector
    col_sums = [0] * len(candidates)
    for b in booths:
        for i, v in enumerate(b.get("candidate_votes") or []):
            if i < len(col_sums) and isinstance(v, int):
                col_sums[i] += v
    extracted_valid_total = sum(
        b.get("valid_votes") if isinstance(b.get("valid_votes"), int) else sum(b.get("candidate_votes") or [])
        for b in booths
    )

    reassigned_to = None
    quarantined_ac_mismatch = False
    eci_cosine = None
    if eci_info and candidates and len(candidates) == len(eci_info["candidates"]) and sum(col_sums) > 0:
        eci_cosine = round(_cosine_similarity(col_sums, eci_info["votes_vec"]), 5)
        ratio = extracted_valid_total / max(1, eci_info["votes_sum"])
        if eci_cosine >= 0.98 and 0.65 <= ratio <= 1.06:
            # Resolve blank/garbled candidate names from ECI master when vote vector aligns
            fixed_names = False
            for idx, (cur_name, eci_name) in enumerate(zip(candidates, eci_info["candidates"])):
                if not str(cur_name or "").strip() or (
                    difflib.SequenceMatcher(None, _norm_name(cur_name), _norm_name(eci_name)).ratio() < 0.50
                    and eci_cosine >= 0.995
                ):
                    candidates[idx] = eci_name
                    fixed_names = True
            if fixed_names or "candidate_identity_unresolved" in rem_checks or "candidate_master_unresolved" in rem_checks:
                for chk in ("candidate_identity_unresolved", "candidate_master_unresolved"):
                    if chk in rem_checks:
                        rem_checks.remove(chk)
                traces.append(
                    {
                        "rule": "candidate_roster_resolved_by_eci_vote_distribution",
                        "cosine": eci_cosine,
                        "coverage_ratio": round(ratio, 4),
                    }
                )
            for chk in ("ac_identity_unreadable", "ac_identity_mismatch"):
                if chk in rem_checks:
                    rem_checks.remove(chk)
                    traces.append(
                        {
                            "rule": "ac_identity_verified_by_eci_vote_distribution",
                            "cleared_check": chk,
                            "cosine": eci_cosine,
                            "coverage_ratio": round(ratio, 4),
                        }
                    )

    # Cross-AC mismatch identification & safe quarantine if ac_identity_mismatch still persists
    if "ac_identity_mismatch" in rem_checks and candidates and sum(col_sums) > 0 and all_contests_index:
        cands_same_k = all_contests_index.get(len(candidates), [])
        hits = []
        for contest in cands_same_k:
            cos = _cosine_similarity(col_sums, contest["votes_vec"])
            rat = extracted_valid_total / max(1, contest["votes_sum"])
            if cos >= 0.99 and 0.80 <= rat <= 1.06:
                hits.append((cos, abs(1.0 - rat), contest))
        hits.sort(key=lambda x: (-x[0], x[1]))
        if len(hits) == 1 or (len(hits) > 1 and hits[0][0] - hits[1][0] >= 0.005):
            best = hits[0][2]
            reassigned_to = {
                "event_id": best["event_id"],
                "contest_code": best["contest_code"],
                "contest_name": best["contest_name"],
                "year": best["year"],
                "cosine": round(hits[0][0], 5),
            }
            traces.append(
                {
                    "rule": "ac_mismatch_identified_true_contest",
                    "reassigned_to": reassigned_to,
                }
            )
        else:
            quarantined_ac_mismatch = True
            traces.append(
                {
                    "rule": "ac_mismatch_quarantined_for_safe_retention",
                    "candidate_hits": len(hits),
                }
            )

    # 6. Missing booth serial analysis & interior missing-page estimation
    missing_records: list[dict] = []
    base_nums = sorted(
        {
            int(m.group(1))
            for b in booths
            if (m := re.fullmatch(r"(\d+)[A-Za-z]*", b["booth_id"]))
        }
    )
    if len(base_nums) >= 5:
        by_page_counts = Counter(b.get("page") for b in booths if isinstance(b.get("page"), int))
        sorted_pages = sorted(by_page_counts)
        interior_counts = [
            by_page_counts[p] for p in sorted_pages[1:-1] if by_page_counts[p] >= 3
        ]
        avg_per_page = (
            sum(interior_counts) / len(interior_counts)
            if interior_counts
            else (len(booths) / max(1, len(sorted_pages)))
        )
        ref_target = (
            printed_evm.get("valid_votes")
            if printed_evm and isinstance(printed_evm.get("valid_votes"), int)
            else (eci_info["votes_sum"] if eci_info else None)
        )
        sum_complete = (
            ref_target is not None
            and ref_target > 0
            and 0.995 <= (extracted_valid_total / ref_target) <= 1.005
        )
        gaps = []
        for a, b_num in itertools.pairwise(base_nums):
            if b_num > a + 1:
                gaps.append((a + 1, b_num - 1))
        for g_start, g_end in gaps:
            g_len = g_end - g_start + 1
            if g_len <= 2 and sum_complete:
                for miss_no in range(g_start, g_end + 1):
                    missing_records.append(
                        {
                            "booth_id": str(miss_no),
                            "status": "probable_unfunctional_or_merged_booth",
                            "probable_cause": "AC booth vote sum already matches 99.5-100.5% of EVM total; booth likely unfunctional or merged",
                        }
                    )
            elif g_len >= max(5, int(avg_per_page * 0.6)):
                missing_records.append(
                    {
                        "booth_id": f"{g_start}..{g_end}",
                        "status": "probable_missing_or_unparsed_page",
                        "probable_cause": (
                            f"Gap of {g_len} consecutive booths (~{round(g_len / max(1.0, avg_per_page), 1)} page(s), "
                            f"avg {round(avg_per_page, 1)} booths/page)"
                        ),
                    }
                )
            else:
                for miss_no in range(g_start, g_end + 1):
                    missing_records.append(
                        {
                            "booth_id": str(miss_no),
                            "status": "missing_booth_serial",
                            "probable_cause": "Skipped booth serial between extracted neighbors",
                        }
                    )

    # 4b3. Official Returning Officer Excel =SUM() truncation forensics (e.g. 2007 1-Abdasa)
    from .knowledge_base import detect_ro_formula_truncation

    source_defect_flags: list[str] = []
    ro_trunc = detect_ro_formula_truncation(booths, len(candidates))
    if ro_trunc is not None:
        source_defect_flags.append(ro_trunc["defect_code"])
        traces.append({"rule": "ro_excel_formula_truncation_detected", **ro_trunc})
        # Preserve all K candidate votes untouched; set effective_valid_votes for downstream reporting
        for b in booths:
            cv = b.get("candidate_votes") or []
            if len(cv) == len(candidates) and all(isinstance(v, int) and v >= 0 for v in cv):
                b["printed_valid_votes_defective"] = b.get("valid_votes")
                b["valid_votes"] = sum(cv)
                b["probable_cause"] = ro_trunc["defect_code"]
        rem_checks = [c for c in rem_checks if c not in ("row_candidate_sum", "evm_valid_sum")]

    return {
        "document_id": doc_id,
        "candidates": candidates,
        "booths": booths,
        "summaries": summaries,
        "electors": electors,
        "electors_source": electors_source,
        "remaining_checks": rem_checks,
        "resolution_traces": traces,
        "source_defect_flags": source_defect_flags,
        "missing_records": missing_records,
        "eci_info": eci_info,
        "eci_cosine": eci_cosine,
        "reassigned_to": reassigned_to,
        "quarantined_ac_mismatch": quarantined_ac_mismatch,
    }
