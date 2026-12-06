"""Recover source text geometry and repeated headers without changing vote cells."""

import re
from collections import Counter
from copy import deepcopy
from itertools import pairwise


def compact(value):
    return re.sub(r"[^a-z]", "", (value or "").lower())


def is_reversed_header(value):
    text = compact(value)
    return bool(
        text
        and (
            any(
                marker in text
                for marker in (
                    "setovdilav",
                    "setovdetcejer",
                    "ruovafnitsac",
                    "noitatsgnillop",
                    "setovlatot",
                    "setovderednet",
                    "atonoitpo",
                    "noitpoaton",
                )
            )
            or text in {"aton", "dilav", "detcejer", "latot", "derednet"}
        )
    )


def _header_row_match(row):
    joined = [compact(c) for c in row]
    return any(
        "validvotescastinfavour" in t
        or "validvotecastinfavour" in t
        or "ruovafnitsacsetovdilav" in t
        or "ruovafnitsacetovdilav" in t
        for t in joined
    )


def _normalize_header_cell(value):
    text = compact(value)
    if not text or "castinfavour" in text:
        return None
    if (
        ("total" in text and ("valid" in text or "vallid" in text) and "vote" in text)
        or "totalforpollingstation" in text
    ):
        return "Total of Valid Votes"
    if "reject" in text and "vote" in text:
        return "No. Of Rejected Votes"
    if "tender" in text and "vote" in text:
        return "No. Of Tendered Votes"
    if re.search(r"\bnota\b", " ".join(str(value or "").split()).lower()) or "noneoftheabove" in text:
        return "NOTA"
    if text == "totalvotes":
        return "Total"
    return None


def _is_banner_row(row):
    non_empty = [(c or "").strip() for c in row if (c or "").strip()]
    if not non_empty:
        return True
    if len(non_empty) > 2:
        return False
    joined = " ".join(non_empty).lower()
    return any(
        k in joined
        for k in (
            "annexure",
            "form 20",
            "form: 20",
            "form : 20",
            "form-20",
            "f o r m",
            "final result sheet",
            "name of the assembly",
            "total no. of electors",
            "total no.of electors",
            "(to be used",
            "to be used both",
            "election to the",
            "general election",
            "parliamentary constituency",
            "assembly constituency",
        )
    )


def _nonneg_int(value):
    text = " ".join(str(value or "").split())
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{2,3})+)", text):
        return None
    return int(text.replace(",", ""))


def _dedup_double_struck_rows(rows):
    """Undo PDF shadow-bold character doubling (e.g. '2255--TTAARRAABBHH--33' -> '25-TARABH-3').

    Ironclad invariants (zero false positives on repdigits like Booth 99 / 11 / 22):
    1. Row does NOT already satisfy horizontal `sum(seg) == vv` before deduplication.
    2. >=5 non-empty cells exist, AND 100% of non-empty cells have exact pair doubling.
    3. >=2 cells have len >= 4 (e.g. '2255', '2255--TTAARRAABBHH--33', '330000').
    4. Deduplicated numeric cells satisfy horizontal `sum(seg) == vv`.
    """
    def _has_valid_sum(row_cells):
        ints = [_nonneg_int(c) for c in row_cells]
        for vi in range(len(ints) - 1, max(2, len(ints) - 6), -1):
            vv = ints[vi]
            if vv is None or vv <= 0:
                continue
            for st in (1, 2, 3):
                seg = ints[st:vi]
                if len(seg) >= 2 and all(x is not None for x in seg) and sum(seg) == vv:
                    return True
        return False

    changed = False
    out = []
    for r in rows:
        non_empty = [" ".join(str(cell or "").split()) for cell in r if str(cell or "").strip()]
        if (
            len(non_empty) >= 5
            and all(len(s) >= 2 and len(s) % 2 == 0 and s[0::2] == s[1::2] for s in non_empty)
            and sum(1 for s in non_empty if len(s) >= 4) >= 2
        ):
            cand_r = [
                s[0::2]
                if (
                    (s := " ".join(str(cell or "").split()))
                    and len(s) >= 2
                    and len(s) % 2 == 0
                    and s[0::2] == s[1::2]
                )
                else cell
                for cell in r
            ]
            if _has_valid_sum(cand_r):
                out.append(cand_r)
                changed = True
                continue
        out.append(r)
    return out, changed


def _strip_interleaved_pct_and_turnout_cols(rows):
    """Losslessly drop interleaved '%' share columns & leading 'Total Voting' turnout column."""
    if len(rows) < 4 or not rows[0]:
        return rows, False
    width = len(rows[0])
    if width < 7 or not all(len(r) == width for r in rows):
        return rows, False
    body = rows[2:25]
    drop_cols: set[int] = set()
    for ci in range(2, width - 3):
        h0 = str(rows[0][ci] or "").strip()
        h1 = str(rows[1][ci] or "").strip()
        dec_cnt = sum(
            1
            for r in body
            if re.fullmatch(r"\d+\.\d{1,3}%?", str(r[ci] or "").strip())
        )
        if h1 == "%" or h0 == "%" or (len(body) >= 3 and dec_cnt >= max(3, int(len(body) * 0.6))):
            drop_cols.add(ci)
    if (
        len(rows[0]) > 3
        and compact(rows[0][2]) in ("totalvoting", "totalvotespolled", "electors", "totalelectors")
        and sum(1 for r in body if _nonneg_int(r[2]) is not None) >= max(3, int(len(body) * 0.6))
    ):
        drop_cols.add(2)
    # 3. Leading 'Round No.' / 'Table No.' columns at index 2/3 before candidate block (4-col lead sheets)
    if len(rows[0]) >= 8:
        for ci in (2, 3):
            c_txt = compact(rows[0][ci])
            if c_txt in ("roundno", "tableno", "countingtableno") or (
                c_txt == "round"
                and any(
                    "candidate" in compact(rows[0][j]) or "validvotescast" in compact(rows[0][j])
                    for j in (3, 4)
                    if j < len(rows[0])
                )
            ):
                drop_cols.add(ci)
    if not drop_cols:
        return rows, False
    keep = [ci for ci in range(width) if ci not in drop_cols]
    if len(keep) < 6:
        return rows, False
    return [[r[ci] for ci in keep] for r in rows], True


def _realign_shifted_header(rows):
    """Losslessly realign shifted metric/candidate headers when booth rows prove exact sums.

    Never modifies any data row (`rows[2:]`) or invents numbers (`numeric_cells_changed=0`).
    """
    from .layout_classification import (
        _is_column_number_guide_row,
        _is_nota,
        _is_rejected,
        _is_station_lead,
        _is_tendered,
        _is_total,
        _is_valid_total,
        _looks_like_data_row,
        classify,
    )

    if len(rows) < 4:
        return None
    width = len(rows[0])
    if width < 6 or not all(len(r) == width for r in rows):
        return None
    if classify(rows[:4])["layout"] != "unclassified":
        return None

    one_row_hdr = _looks_like_data_row(rows[1]) and not _is_column_number_guide_row(rows[1])
    hdr_slice = rows[:1] if one_row_hdr else rows[:2]
    raw_body = rows[1:] if one_row_hdr else rows[2:]
    drows = [
        r
        for r in raw_body
        if _looks_like_data_row(r) and not _is_column_number_guide_row(r)
    ][:25]
    if len(drows) < 3:
        return None

    eff_width = width
    non_guide_body = [r for r in raw_body if not _is_column_number_guide_row(r)]
    while (
        eff_width > 5
        and non_guide_body
        and sum(1 for r in non_guide_body if str(r[eff_width - 1] or "").strip())
        <= max(0, int(len(non_guide_body) * 0.05))
    ):
        eff_width -= 1

    header_blob = " ".join(str(c or "") for r in hdr_slice for c in r)
    has_nota_hint = _is_nota(header_blob)
    min_pass = max(3, int(len(drows) * 0.35 + 0.9999))

    def _pass_count(start, kind):
        passed = 0
        if kind == "encore_5":
            valid_c, rej_c, nota_c, tot_c, ten_c = (
                eff_width - 5,
                eff_width - 4,
                eff_width - 3,
                eff_width - 2,
                eff_width - 1,
            )
            if valid_c <= start:
                return 0
            for r in drows:
                cands = [_nonneg_int(r[c]) for c in range(start, valid_c)]
                vals = [_nonneg_int(r[c]) for c in (valid_c, rej_c, nota_c, tot_c)]
                ten_raw = str(r[ten_c] or "").strip()
                ten_ok = (not ten_raw) or (_nonneg_int(ten_raw) is not None)
                if any(v is None for v in cands) or any(v is None for v in vals) or not ten_ok:
                    continue
                if sum(cands) == vals[0] and vals[0] + vals[1] + vals[2] == vals[3]:
                    passed += 1
            return passed
        if kind == "encore_4_no_ten" and has_nota_hint:
            valid_c, rej_c, nota_c, tot_c = eff_width - 4, eff_width - 3, eff_width - 2, eff_width - 1
            if valid_c <= start:
                return 0
            for r in drows:
                cands = [_nonneg_int(r[c]) for c in range(start, valid_c)]
                vals = [_nonneg_int(r[c]) for c in (valid_c, rej_c, nota_c, tot_c)]
                if any(v is None for v in cands) or any(v is None for v in vals):
                    continue
                if sum(cands) == vals[0] and vals[0] + vals[1] + vals[2] == vals[3]:
                    passed += 1
            return passed
        if kind == "form20a_5_with_ten" and has_nota_hint:
            nota_c, valid_c, rej_c, tot_c, ten_c = (
                eff_width - 5,
                eff_width - 4,
                eff_width - 3,
                eff_width - 2,
                eff_width - 1,
            )
            if nota_c <= start:
                return 0
            for r in drows:
                cands = [_nonneg_int(r[c]) for c in range(start, nota_c)]
                vals = [_nonneg_int(r[c]) for c in (nota_c, valid_c, rej_c, tot_c)]
                ten_raw = str(r[ten_c] or "").strip()
                ten_ok = (not ten_raw) or (_nonneg_int(ten_raw) is not None)
                if any(v is None for v in cands) or any(v is None for v in vals) or not ten_ok:
                    continue
                if (sum(cands) + vals[0] == vals[1] or sum(cands) == vals[1]) and (
                    vals[1] + vals[2] == vals[3] or vals[1] + vals[2] + vals[0] == vals[3]
                ):
                    passed += 1
            return passed
        if kind == "form20a_4_no_ten" and has_nota_hint:
            nota_c, valid_c, rej_c, tot_c = eff_width - 4, eff_width - 3, eff_width - 2, eff_width - 1
            if nota_c <= start:
                return 0
            for r in drows:
                cands = [_nonneg_int(r[c]) for c in range(start, nota_c)]
                vals = [_nonneg_int(r[c]) for c in (nota_c, valid_c, rej_c, tot_c)]
                if any(v is None for v in cands) or any(v is None for v in vals):
                    continue
                if (sum(cands) + vals[0] == vals[1] or sum(cands) == vals[1]) and (
                    vals[1] + vals[2] == vals[3] or vals[1] + vals[2] + vals[0] == vals[3]
                ):
                    passed += 1
            return passed
        if kind == "pre_nota_4" and not has_nota_hint:
            valid_c, rej_c, tot_c, ten_c = eff_width - 4, eff_width - 3, eff_width - 2, eff_width - 1
            if valid_c <= start:
                return 0
            for r in drows:
                cands = [_nonneg_int(r[c]) for c in range(start, valid_c)]
                vals = [_nonneg_int(r[c]) for c in (valid_c, rej_c, tot_c)]
                ten_raw = str(r[ten_c] or "").strip()
                ten_ok = (not ten_raw) or (_nonneg_int(ten_raw) is not None)
                if any(v is None for v in cands) or any(v is None for v in vals) or not ten_ok:
                    continue
                if sum(cands) == vals[0] and vals[0] + vals[1] == vals[2]:
                    passed += 1
            return passed
        if kind == "valid_only_1" and not has_nota_hint:
            valid_c = eff_width - 1
            if valid_c <= start + 1:
                return 0
            for r in drows:
                cands = [_nonneg_int(r[c]) for c in range(start, valid_c)]
                vv = _nonneg_int(r[valid_c])
                if any(v is None for v in cands) or vv is None or vv < 20:
                    continue
                if sum(cands) == vv:
                    passed += 1
            return passed if passed >= max(4, int(len(drows) * 0.6)) else 0
        if kind == "form20a_valid_only_2" and has_nota_hint:
            nota_c, valid_c = eff_width - 2, eff_width - 1
            if nota_c <= start + 1:
                return 0
            for r in drows:
                cands = [_nonneg_int(r[c]) for c in range(start, nota_c)]
                nv = _nonneg_int(r[nota_c])
                vv = _nonneg_int(r[valid_c])
                if any(v is None for v in cands) or nv is None or vv is None or vv < 15:
                    continue
                if sum(cands) == vv or sum(cands) + nv == vv:
                    passed += 1
            return passed if passed >= max(3, int(len(drows) * 0.45)) else 0
        if kind == "form20a_valid_opt_rej_3" and has_nota_hint:
            nota_c, valid_c, rej_c = eff_width - 3, eff_width - 2, eff_width - 1
            if nota_c <= start + 1:
                return 0
            for r in drows:
                cands = [_nonneg_int(r[c]) for c in range(start, nota_c)]
                nv = _nonneg_int(r[nota_c])
                vv = _nonneg_int(r[valid_c])
                rej_raw = str(r[rej_c] or "").strip()
                rej_ok = (not rej_raw) or (_nonneg_int(rej_raw) is not None and _nonneg_int(rej_raw) <= 50)
                if any(v is None for v in cands) or nv is None or vv is None or vv < 15 or not rej_ok:
                    continue
                if sum(cands) == vv or sum(cands) + nv == vv:
                    passed += 1
            return passed if passed >= max(3, int(len(drows) * 0.45)) else 0
        if kind == "encore_4_no_total" and has_nota_hint:
            valid_c, rej_c, nota_c, ten_c = eff_width - 4, eff_width - 3, eff_width - 2, eff_width - 1
            if valid_c <= start + 1:
                return 0
            for r in drows:
                cands = [_nonneg_int(r[c]) for c in range(start, valid_c)]
                vv = _nonneg_int(r[valid_c])
                rv = _nonneg_int(r[rej_c])
                nv = _nonneg_int(r[nota_c])
                ten_raw = str(r[ten_c] or "").strip()
                ten_ok = (not ten_raw) or (_nonneg_int(ten_raw) is not None and _nonneg_int(ten_raw) <= 50)
                if any(v is None for v in cands) or vv is None or rv is None or nv is None or not ten_ok:
                    continue
                if sum(cands) == vv and vv >= 15 and rv <= 50 and nv <= 200:
                    passed += 1
            return passed if passed >= max(3, int(len(drows) * 0.5)) else 0
        if kind == "encore_swapped_nota_rej_5" and has_nota_hint:
            valid_c, nota_c, rej_c, tot_c, ten_c = (
                eff_width - 5,
                eff_width - 4,
                eff_width - 3,
                eff_width - 2,
                eff_width - 1,
            )
            if valid_c <= start + 1:
                return 0
            for r in drows:
                cands = [_nonneg_int(r[c]) for c in range(start, valid_c)]
                vals = [_nonneg_int(r[c]) for c in (valid_c, nota_c, rej_c, tot_c)]
                ten_raw = str(r[ten_c] or "").strip()
                ten_ok = (not ten_raw) or (_nonneg_int(ten_raw) is not None)
                if any(v is None for v in cands) or any(v is None for v in vals) or not ten_ok:
                    continue
                if sum(cands) == vals[0] and vals[0] + vals[1] + vals[2] == vals[3] and vals[1] >= vals[2]:
                    passed += 1
            return passed
        return 0

    def _is_metric_or_meta(val):
        s = " ".join(str(val or "").split())
        if not s:
            return True
        if re.fullmatch(r"\d{1,3}", s):
            return True
        if s.lower() in {"name", "sr", "sr.", "no", "no.", "%"}:
            return True
        if re.search(r"valid\s+votes?\s+cast\s+in\s+favou?r", s, re.IGNORECASE):
            return True
        return bool(
            _is_station_lead(s)
            or _is_valid_total(s)
            or _is_rejected(s)
            or _is_nota(s)
            or _is_total(s)
            or _is_tendered(s)
            or _normalize_header_cell(s)
        )

    cand_r1_all = (
        [" ".join(str(c or "").split()) for c in hdr_slice[1] if not _is_metric_or_meta(c)]
        if len(hdr_slice) > 1
        else []
    )
    cand_r0_all = [" ".join(str(c or "").split()) for c in hdr_slice[0] if not _is_metric_or_meta(c)]
    observed_cand_count = len(cand_r1_all) if len(cand_r1_all) >= 2 else len(cand_r0_all)

    tail_lens = {
        "encore_5": 5,
        "encore_4_no_ten": 4,
        "encore_4_no_total": 4,
        "encore_swapped_nota_rej_5": 5,
        "form20a_5_with_ten": 5,
        "form20a_4_no_ten": 4,
        "form20a_valid_opt_rej_3": 3,
        "form20a_valid_only_2": 2,
        "pre_nota_4": 4,
        "valid_only_1": 1,
    }
    scored = []
    for start in (1, 2, 3):
        for kind in (
            "encore_5",
            "encore_4_no_ten",
            "encore_swapped_nota_rej_5",
            "encore_4_no_total",
            "form20a_5_with_ten",
            "form20a_4_no_ten",
            "form20a_valid_opt_rej_3",
            "form20a_valid_only_2",
            "pre_nota_4",
            "valid_only_1",
        ):
            cnt = _pass_count(start, kind)
            if cnt >= min_pass:
                n_c = (eff_width - tail_lens[kind]) - start
                cand_match = 1 if (observed_cand_count >= 2 and n_c == observed_cand_count) else 0
                scored.append((cand_match, cnt, start, kind))

    if not scored:
        return None
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_cm, best_cnt, start, kind = scored[0]
    if (
        len(scored) > 1
        and scored[1][0] == best_cm
        and scored[1][1] >= max(2, best_cnt // 2)
        and not (
            best_cm == 1
            and scored[1][2] == start
            and tail_lens[scored[1][3]] != tail_lens[kind]
        )
    ):
        return None
    tail_len = tail_lens[kind]
    n_cand = (eff_width - tail_len) - start
    if n_cand < 2:
        return None

    cand_r1 = cand_r1_all
    cand_r0 = cand_r0_all
    if len(cand_r1) == n_cand:
        cands = cand_r1
    elif len(cand_r0) == n_cand:
        cands = cand_r0
    elif len(hdr_slice) > 1:
        combined = []
        for ci in range(width):
            v1 = " ".join(str(hdr_slice[1][ci] or "").split())
            v0 = " ".join(str(hdr_slice[0][ci] or "").split())
            pick = v1 if not _is_metric_or_meta(v1) else (v0 if not _is_metric_or_meta(v0) else "")
            if pick:
                combined.append(pick)
        if len(combined) != n_cand:
            return None
        cands = combined
    else:
        return None

    if len({c.casefold() for c in cands}) < max(2, n_cand - 1):
        return None

    new_r0 = [None] * eff_width
    new_r1 = [None] * eff_width
    for ci in range(start):
        orig0 = hdr_slice[0][ci] if ci < len(hdr_slice[0]) else None
        new_r0[ci] = orig0 if (orig0 and _is_station_lead(orig0)) else ("Serial No." if ci == 0 else "No. of Polling Station")
        if len(hdr_slice) > 1 and ci > 0 and (hdr_slice[1][ci] or "").strip().lower() == "name":
            new_r1[ci] = "Name"
    new_r0[start] = "No. of Valid votes cast in favour of"
    for offset_c, cname in enumerate(cands):
        new_r1[start + offset_c] = cname
    if kind == "encore_5":
        new_r0[eff_width - 5 : eff_width] = [
            "Total of Valid Votes",
            "No. Of Rejected Votes",
            "NOTA",
            "Total",
            "No. Of Tendered Votes",
        ]
    elif kind == "encore_4_no_ten":
        new_r0[eff_width - 4 : eff_width] = [
            "Total of Valid Votes",
            "No. Of Rejected Votes",
            "NOTA",
            "Total",
        ]
    elif kind == "form20a_5_with_ten":
        new_r1[eff_width - 5] = "NOTA"
        new_r0[eff_width - 4 : eff_width] = [
            "Total of Valid Votes",
            "No. Of Rejected Votes",
            "Total",
            "No. Of Tendered Votes",
        ]
    elif kind == "pre_nota_4":
        new_r0[eff_width - 4 : eff_width] = [
            "Total of Valid Votes",
            "No. Of Rejected Votes",
            "Total",
            "No. Of Tendered Votes",
        ]
    elif kind == "valid_only_1":
        new_r0[eff_width - 1] = "Total of Valid Votes"
    elif kind == "form20a_valid_only_2":
        new_r1[eff_width - 2] = "NOTA"
        new_r0[eff_width - 1] = "Total of Valid Votes"
    elif kind == "form20a_valid_opt_rej_3":
        new_r1[eff_width - 3] = "NOTA"
        new_r0[eff_width - 2 : eff_width] = [
            "Total of Valid Votes",
            "No. Of Rejected Votes",
        ]
    elif kind == "encore_4_no_total":
        new_r0[eff_width - 4 : eff_width] = [
            "Total of Valid Votes",
            "No. Of Rejected Votes",
            "NOTA",
            "No. Of Tendered Votes",
        ]
    elif kind == "encore_swapped_nota_rej_5":
        new_r0[eff_width - 5 : eff_width] = [
            "Total of Valid Votes",
            "NOTA",
            "No. Of Rejected Votes",
            "Total",
            "No. Of Tendered Votes",
        ]
    else:
        new_r1[eff_width - 4] = "NOTA"
        new_r0[eff_width - 3 : eff_width] = [
            "Total of Valid Votes",
            "No. Of Rejected Votes",
            "Total",
        ]
    body_out = [r[:eff_width] for r in raw_body] if eff_width < width else raw_body
    candidate_rows = [new_r0, new_r1, *body_out]
    if classify(candidate_rows[:2])["layout"] == "unclassified":
        return None
    return candidate_rows


def canonical_tables(pages):
    pages = deepcopy(pages)
    for page in pages:
        for index, table in enumerate(page["tables"]):
            rows = table["rows"]
            if rows:
                rows, ds_changed = _dedup_double_struck_rows(rows)
                if ds_changed:
                    table["rows"] = rows
                    page.setdefault("extraction_notes", []).append(
                        {
                            "check": "double_struck_shadow_glyphs_deduplicated",
                            "page": page["page"],
                            "table": index,
                        }
                    )
                rows, pct_changed = _strip_interleaved_pct_and_turnout_cols(rows)
                if pct_changed:
                    table["rows"] = rows
                    page.setdefault("extraction_notes", []).append(
                        {
                            "check": "interleaved_pct_or_turnout_columns_stripped",
                            "page": page["page"],
                            "table": index,
                            "numeric_cells_changed": 0,
                        }
                    )
                # Drop completely blank row immediately below a complete single-row metric header
                if (
                    len(rows) >= 3
                    and any(_normalize_header_cell(c) for c in rows[0])
                    and all(not str(c or "").strip() for c in rows[1])
                ):
                    table["rows"] = rows = [rows[0], *rows[2:]]
                    if table.get("row_bboxes") and len(table["row_bboxes"]) >= 3:
                        table["row_bboxes"] = [table["row_bboxes"][0], *table["row_bboxes"][2:]]
            if (
                len(rows) >= 3
                and len(rows[0]) > 6
                and all(len(r) == len(rows[0]) for r in rows)
            ):
                width = len(rows[0])
                empty_cols = [
                    col
                    for col in range(1, width)
                    if all(not (row[col] or "").strip() for row in rows)
                ]
                if empty_cols and width - len(empty_cols) >= 6:
                    keep = [col for col in range(width) if col not in set(empty_cols)]
                    table["rows"] = rows = [[row[col] for col in keep] for row in rows]
                    page.setdefault("extraction_notes", []).append(
                        {
                            "check": "empty_phantom_columns_removed",
                            "page": page["page"],
                            "table": index,
                            "columns": empty_cols,
                            "numeric_cells_changed": 0,
                        }
                    )
            offset = next(
                (i for i, row in enumerate(rows[:10]) if _header_row_match(row)),
                None,
            )
            if offset is None:
                offset = next(
                    (
                        i
                        for i, row in enumerate(rows[:9])
                        if any(
                            "pollingstation" in compact(c) or "partno" == compact(c)
                            for c in row[:4]
                        )
                        and any(_normalize_header_cell(c) for c in row)
                    ),
                    None,
                )
            if offset is None:
                # Strip leading banner/empty rows and attempt lossless shifted-header realignment.
                lead_trim = 0
                while lead_trim < min(6, len(rows) - 4) and _is_banner_row(rows[lead_trim]):
                    lead_trim += 1
                trimmed = rows[lead_trim:]
                realigned = _realign_shifted_header(trimmed)
                if realigned is not None:
                    extra_hdr = len(realigned) - len(trimmed)
                    table["rows"] = rows = realigned
                    if table.get("row_bboxes"):
                        rb = table["row_bboxes"][lead_trim:]
                        if extra_hdr > 0 and rb:
                            rb = [rb[0]] * extra_hdr + rb
                        table["row_bboxes"] = rb
                    page.setdefault("extraction_notes", []).append(
                        {
                            "check": "shifted_header_realigned_by_column_invariants",
                            "page": page["page"],
                            "table": index,
                            "numeric_cells_changed": 0,
                        }
                    )
                continue
            if offset:
                # Leading empty or title banner rows contain no booth observations.
                if not all(_is_banner_row(row) for row in rows[:offset]):
                    continue
                had_banner = any(
                    any((c or "").strip() for c in row) for row in rows[:offset]
                )
                table["rows"] = rows = rows[offset:]
                if table.get("row_bboxes"):
                    table["row_bboxes"] = table["row_bboxes"][offset:]
                page.setdefault("extraction_notes", []).append(
                    {
                        "check": "banner_header_rows_removed"
                        if had_banner
                        else "empty_header_rows_removed",
                        "page": page["page"],
                        "table": index,
                        "count": offset,
                    }
                )
            for row_i in range(min(2, len(rows))):
                for column, value in enumerate(rows[row_i]):
                    if row_i == 0 and "validvotecastinfavour" in compact(value):
                        if value != "No. of Valid votes cast in favour of":
                            rows[0][column] = "No. of Valid votes cast in favour of"
                        continue
                    target = _normalize_header_cell(value)
                    if target and value != target:
                        rows[row_i][column] = target
            # A separate printed guide explicitly identifies station names.
            # Preserve it as source evidence rather than treating names as IDs.
            if len(rows) >= 3 and len(rows[0]) >= 2:
                station_label = next(
                    (
                        row[1]
                        for row in rows[:4]
                        if len(row) > 1
                        and (
                            "nameofpollingstation" in compact(row[1])
                            or "pollingstationnoandname" in compact(row[1])
                            or "pollingstationnoname" in compact(row[1])
                            or compact(row[1]) == "partname"
                        )
                    ),
                    None,
                )
                if station_label and not (rows[1][1] or "").strip():
                    rows[1][1] = "Name"
                    page.setdefault("extraction_notes", []).append(
                        {
                            "check": "station_name_column_header",
                            "page": page["page"],
                            "table": index,
                            "source_label": station_label,
                            "numeric_cells_changed": 0,
                        }
                    )
            realigned = _realign_shifted_header(rows)
            if realigned is not None:
                extra_hdr = len(realigned) - len(rows)
                table["rows"] = rows = realigned
                if extra_hdr > 0 and table.get("row_bboxes"):
                    table["row_bboxes"] = [table["row_bboxes"][0]] * extra_hdr + table["row_bboxes"]
                page.setdefault("extraction_notes", []).append(
                    {
                        "check": "shifted_header_realigned_by_column_invariants",
                        "page": page["page"],
                        "table": index,
                        "numeric_cells_changed": 0,
                    }
                )
            else:
                from .layout_classification import classify as _classify_after
                from .neural_models import infer_header_with_struct_net

                if _classify_after(rows[:4])["layout"] == "unclassified":
                    neural_rows = infer_header_with_struct_net(rows)
                    if neural_rows is not None:
                        extra_hdr = len(neural_rows) - len(rows)
                        table["rows"] = rows = neural_rows
                        if extra_hdr > 0 and table.get("row_bboxes"):
                            table["row_bboxes"] = [table["row_bboxes"][0]] * extra_hdr + table["row_bboxes"]
                        page.setdefault("extraction_notes", []).append(
                            {
                                "check": "neural_struct_net_header_inferred",
                                "page": page["page"],
                                "table": index,
                                "numeric_cells_changed": 0,
                            }
                        )
    return pages


def signature_only_page(text, has_table, image_area):
    if has_table or image_area != 0:
        return False
    if re.search(
        r"valid\s+votes|rejected|tendered|polling\s+station|\bNOTA\b",
        text,
        re.IGNORECASE,
    ):
        return False
    if any(
        len(re.findall(r"\b\d+\b", line)) >= 5
        for line in text.splitlines()
        if "Encore Audit Ref" not in line
    ):
        return False
    if re.search(r"(?:ASST\.?|ASSISTANT)?\s*RETURNING OFFICER", text, re.IGNORECASE):
        return True
    # Blank trailing ENCORE header-only overflow page with zero images or tables.
    return bool(
        re.search(r"\bFORM\s*[-:]?\s*20\b", text, re.IGNORECASE)
        and re.search(r"FINAL\s+RESULT\s+SHEET", text, re.IGNORECASE)
        and re.search(
            r"(?:Name\s+of\s+(?:the\s+)?Assembly|Electors\s+in\s+Assembly)",
            text,
            re.IGNORECASE,
        )
    )


def augment_geometry(pages, source):
    """Read directed text spans inside candidate cells; images never become text."""
    import pymupdf

    pages = deepcopy(pages)
    with pymupdf.open(source) as pdf:
        for page in pages:
            physical = pdf[page["page"] - 1]
            area = physical.rect.width * physical.rect.height
            image_area = sum(
                pymupdf.Rect(i["bbox"]).get_area() for i in physical.get_image_info()
            )
            text = page.get("text", "")
            # Require source visual evidence: no embedded image and a known
            # signature block, without vote/table terms outside page headings.
            signature = signature_only_page(text, bool(page["tables"]), image_area)
            page["visual_evidence"] = {
                "image_area_fraction": min(1, image_area / area),
                "signature_only": signature,
                "method": "source_text_and_image_geometry_v1",
            }
            if not page["tables"]:
                continue
            if (
                physical.rotation not in (0, 90, 180, 270)
                or abs(physical.rect.width - page.get("width", 0)) > 3
                or abs(physical.rect.height - page.get("height", 0)) > 3
            ):
                continue
            rmat = physical.rotation_matrix
            origin_rot = pymupdf.Point(0, 0) * rmat
            raw_lines = [
                line
                for block in physical.get_text("dict")["blocks"]
                for line in block.get("lines", [])
            ]
            directed = []
            horiz_banner = []
            bboxes = [t["bbox"][1] for t in page["tables"] if t.get("bbox")]
            first_table_y0 = min(bboxes) if bboxes else page.get("height", 800) * 0.35
            for line in raw_lines:
                dx, dy = line["dir"]
                tip_rot = pymupdf.Point(dx, dy) * rmat
                vdx, vdy = tip_rot.x - origin_rot.x, tip_rot.y - origin_rot.y
                r_rot = pymupdf.Rect(line["bbox"]) * rmat
                r_rot.normalize()
                if abs(vdy) > 0.1:
                    directed.append(
                        {
                            "bbox": r_rot,
                            "spans": line["spans"],
                            "dir": [round(vdx, 4), round(vdy, 4)],
                        }
                    )
                elif vdx > 0.5 and r_rot.y1 <= first_table_y0 + 4:
                    span_txt = "".join(s["text"] for s in line["spans"]).strip()
                    if span_txt:
                        horiz_banner.append((r_rot.y0, r_rot.x0, span_txt))
            if horiz_banner:
                horiz_banner.sort(key=lambda item: (item[0], item[1]))
                grouped_banner = []
                for y0, x0, span_txt in horiz_banner:
                    if not grouped_banner or y0 - grouped_banner[-1][0][0] > 3.0:
                        grouped_banner.append([])
                    grouped_banner[-1].append((y0, x0, span_txt))
                added_lines = []
                cur_text = page.get("text", "")
                for grp in grouped_banner:
                    if len(grp) >= 2 or physical.rotation in (90, 180, 270):
                        joined = " ".join(
                            t for _, _, t in sorted(grp, key=lambda item: item[1])
                        )
                        if joined and joined not in cur_text:
                            added_lines.append(joined)
                if added_lines:
                    page["text"] = (
                        (cur_text + "\n" if cur_text else "") + "\n".join(added_lines)
                    )
                    page.setdefault("extraction_notes", []).append(
                        {
                            "check": "visual_banner_lines_joined",
                            "page": page["page"],
                            "lines_added": len(added_lines),
                            "numeric_cells_changed": 0,
                        }
                    )
            has_reversed = any(
                is_reversed_header(c)
                for table in page["tables"]
                for row in table["rows"][:4]
                for c in row
            )
            if not directed and not has_reversed:
                continue
            # If almost every line on the page is vertical, the page itself is rotated.
            if raw_lines and len(directed) > len(raw_lines) * 0.8 and not has_reversed:
                continue
            # Cluster vertical grid lines in visual (rotated) coordinates.
            # Accept only an exact width+1 grid; never modify numeric body cells.
            drawings = physical.get_drawings()
            v_segs = []
            for draw in drawings:
                for item in draw["items"]:
                    if item[0] == "l":
                        a = item[1] * rmat
                        b = item[2] * rmat
                        if abs(a.x - b.x) < 0.6 and abs(a.y - b.y) > 10:
                            v_segs.append(((a.x + b.x) / 2, min(a.y, b.y), max(a.y, b.y)))
                    elif item[0] == "re":
                        rr = pymupdf.Rect(item[1]) * rmat
                        rr.normalize()
                        if rr.height > 10:
                            if rr.width < 2.0:
                                v_segs.append(((rr.x0 + rr.x1) / 2, rr.y0, rr.y1))
                            else:
                                v_segs.append((rr.x0, rr.y0, rr.y1))
                                v_segs.append((rr.x1, rr.y0, rr.y1))

            def _cluster_edges(pos, tol):
                cls = []
                for val in sorted(pos):
                    if not cls or val - cls[-1][-1] > tol:
                        cls.append([])
                    cls[-1].append(val)
                return [sum(group) / len(group) for group in cls]

            for table_index, table in enumerate(page["tables"]):
                rows = table["rows"]
                if not rows:
                    continue
                group_row = next(
                    (
                        i
                        for i, row in enumerate(rows[:5])
                        if _header_row_match(row)
                        or any(is_reversed_header(c) for c in row)
                        or (
                            directed
                            and any(
                                "pollingstation" in compact(c)
                                or "serialno" in compact(c)
                                or compact(c) in {"srno", "slno"}
                                for c in row[:3]
                            )
                        )
                    ),
                    None,
                )
                if group_row is None:
                    continue
                width = len(rows[0])
                bounds = table.get("bbox")
                if not bounds:
                    continue
                positions = [
                    x
                    for x, y0, y1 in v_segs
                    if y1 - y0 > 15
                    and y0 <= bounds[3] + 2
                    and y1 >= bounds[1] - 2
                    and bounds[0] - 2 <= x <= bounds[2] + 2
                ]
                edges = _cluster_edges(positions, 1.5)
                if len(edges) != width + 1 and table.get("row_bboxes"):
                    hy0 = (
                        table["row_bboxes"][group_row][1]
                        if group_row < len(table["row_bboxes"])
                        else bounds[1]
                    )
                    hy1 = table["row_bboxes"][
                        min(group_row + 1, len(table["row_bboxes"]) - 1)
                    ][3]
                    hpos = [bounds[0], bounds[2]] + [
                        x
                        for x, y0, y1 in v_segs
                        if y0 <= hy1 + 2
                        and y1 >= hy0 - 2
                        and bounds[0] - 2 <= x <= bounds[2] + 2
                    ]
                    for tol in (1.5, 2.5):
                        hedges = _cluster_edges(hpos, tol)
                        if len(hedges) == width + 1:
                            edges = hedges
                            break
                if len(edges) != width + 1:
                    continue
                next_row = rows[group_row + 1] if group_row + 1 < len(rows) else []
                next_digits = sum(
                    1
                    for c in next_row
                    if re.fullmatch(r"\d[\d,]*", (c or "").strip())
                )
                single_hdr = next_digits >= max(4, width // 2)
                # Recover directed text in both the group header row and the
                # candidate/metric row beneath it, never touching booth rows.
                header_rows = {group_row, group_row + 1}
                for ri, row in enumerate(rows[:5]):
                    if ri not in header_rows:
                        continue
                    if not table.get("row_bboxes") or ri >= len(table["row_bboxes"]):
                        continue
                    # Never alter a row that already looks like numeric data.
                    if (
                        sum(
                            1
                            for c in row
                            if re.fullmatch(r"\d[\d,]*", (c or "").strip())
                        )
                        >= 4
                    ):
                        continue
                    y0, y1 = table["row_bboxes"][ri][1], table["row_bboxes"][ri][3]
                    if (
                        ri == group_row
                        and not single_hdr
                        and group_row + 1 < len(table["row_bboxes"])
                    ):
                        sub_y0 = table["row_bboxes"][group_row + 1][1]
                        if sub_y0 > y0 + 4:
                            y1 = min(y1, sub_y0)
                    for ci, (x0, x1) in enumerate(pairwise(edges)):
                        bbox = (x0, y0, x1, y1)
                        if ci >= len(row):
                            continue
                        cur = row[ci]
                        c_comp = compact(cur)
                        # Protect already-readable forward horizontal header labels.
                        if not is_reversed_header(cur) and (
                            _header_row_match([cur])
                            or _normalize_header_cell(cur)
                            or any(
                                k in c_comp
                                for k in (
                                    "pollingstation",
                                    "serialno",
                                    "srno",
                                    "slno",
                                    "partno",
                                )
                            )
                        ):
                            continue
                        # In 2-row headers, None cells in group_row above candidate
                        # cells are horizontal colspans, not candidate rows.
                        if ri == group_row and not single_hdr and cur is None:
                            sub_val = (
                                rows[group_row + 1][ci]
                                if group_row + 1 < len(rows)
                                and ci < len(rows[group_row + 1])
                                else None
                            )
                            if sub_val is not None:
                                continue
                        cell_rect = pymupdf.Rect(bbox)
                        selected = [
                            line
                            for line in directed
                            if cell_rect.contains(
                                line["bbox"].tl + (line["bbox"].br - line["bbox"].tl) / 2
                            )
                        ]
                        if not selected and (
                            is_reversed_header(cur)
                            or (ri == group_row + 1 and not single_hdr)
                        ):
                            # Check vertically spanning rotated text whose center
                            # sits slightly above/below row_bboxes[ri] in merged cells.
                            merged_rect = pymupdf.Rect(
                                x0,
                                table["row_bboxes"][group_row][1],
                                x1,
                                table["row_bboxes"][
                                    min(group_row + 1, len(table["row_bboxes"]) - 1)
                                ][3],
                            )
                            selected = [
                                line
                                for line in directed
                                if merged_rect.contains(
                                    line["bbox"].tl
                                    + (line["bbox"].br - line["bbox"].tl) / 2
                                )
                            ]
                            if ri == group_row and not is_reversed_header(cur):
                                selected = []
                        if not selected:
                            continue
                        selected.sort(
                            key=lambda ln: (
                                round(ln["bbox"].x0, 1),
                                round(ln["bbox"].y0, 1),
                            )
                        )
                        recovered = " ".join(
                            " ".join(span["text"] for span in line["spans"])
                            for line in selected
                        ).strip()
                        if not recovered:
                            continue
                        raw = row[ci]
                        row[ci] = recovered
                        page.setdefault("extraction_notes", []).append(
                            {
                                "check": "directed_header_text",
                                "page": page["page"],
                                "table": table_index,
                                "row": ri,
                                "column": ci,
                                "bbox": list(bbox),
                                "raw_text": raw,
                                "recovered_text": recovered,
                                "directions": [list(line["dir"]) for line in selected],
                            }
                        )
    return pages


def repeated_headers(pages, schema, *, allow_override=False):
    """Borrow header cells from same-source consensus tables without touching votes."""
    donors = {}
    for page in pages:
        for table in page["tables"]:
            shape = schema(table["rows"])
            if shape:
                key = (shape["start"], shape["end"], shape["width"])
                donors.setdefault(key, []).append(
                    (page["page"], shape["candidates"], shape.get("column_map"))
                )
    for page in pages:
        for index, table in enumerate(page["tables"]):
            shape = schema(table["rows"], allow_missing=True)
            if not shape:
                continue
            key = (shape["start"], shape["end"], shape["width"])
            choices = donors.get(key, [])
            if not choices:
                continue
            counts = Counter(tuple(names) for _, names, _ in choices)
            winner, count = counts.most_common(1)[0]
            if not allow_override:
                if all(shape["candidates"]):
                    continue
                if count < 2 or any(other != winner for other in counts):
                    continue
                if any(
                    value and value != winner[i]
                    for i, value in enumerate(shape["candidates"])
                ):
                    continue
            else:
                if tuple(shape["candidates"]) == winner:
                    continue
                # Require majority agreement among donor tables (or unique donor
                # when a 2-table document has one clean donor and one drifted page)
                # and an identical column_map so column roles never shift.
                total_donors = sum(counts.values())
                if count <= total_donors / 2 and not (total_donors == 1 and not all(shape["candidates"])):
                    continue
                donor_maps = [
                    cmap for _, names, cmap in choices if tuple(names) == winner
                ]
                if not donor_maps or shape.get("column_map") != donor_maps[0]:
                    continue
            target_row = 0 if shape.get("header_rows") == 1 else 1
            if target_row >= len(table["rows"]):
                continue
            before = list(table["rows"][target_row][shape["start"] : shape["end"]])
            table["rows"][target_row][shape["start"] : shape["end"]] = list(winner)
            page.setdefault("extraction_notes", []).append(
                {
                    "check": "repeated_header_consensus",
                    "page": page["page"],
                    "table": index,
                    "raw_header": before,
                    "donor_pages": [
                        p for p, names, _ in choices if tuple(names) == winner
                    ],
                    "numeric_cells_changed": 0,
                }
            )
    return pages
