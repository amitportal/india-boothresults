"""Conservative table parsing: preserve cells, fail closed on unfamiliar layouts."""

from __future__ import annotations

import csv
import difflib
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path

from .utils import atomic_json, now, sha256

PARSER_VERSION = "0.8.1"
LEGACY_REVIEW_VERSION = "1.3.0"


def parenthetical_booth(value):
    """Retain a literal printed booth suffix; never collapse it onto its number."""
    return bool(re.fullmatch(r"\d+\([A-Za-z]\)", clean(value)))


def station_name_column(top, names, start, review=False):
    if start == 3:
        return True
    if start != 2:
        return False
    if clean(names[1]).lower() == "name":
        return True
    labels = {re.sub(r"[^a-z]", "", clean(row[1]).lower()) for row in (top, names)}
    return review and (
        bool(
            labels
            & {
                "nameofps",
                "nameofpollingstation",
                "pollingstationnoandname",
                "pollingstationnoname",
                "partname",
            }
        )
        or any("name" in lbl for lbl in labels)
    )


def clean(value):
    return " ".join((value or "").split())


def integer(value):
    from .layout_classification import normalize_digits

    text = clean(normalize_digits(value))
    # Accept all Indian Unicode digit scripts, but never guess OCR substitutions or blank=zero.
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{2,3})+)", text):
        raise ValueError(f"Not a nonnegative integer: {value!r}")
    return int(text.replace(",", ""))


_PARTY_WORDS = {
    "bjp",
    "inc",
    "bsp",
    "aap",
    "aaap",
    "sp",
    "ncp",
    "cpi",
    "cpm",
    "cpim",
    "ind",
    "jdu",
    "jd(u)",
    "jds",
    "shs",
    "ss",
    "aimim",
    "btp",
    "ggp",
    "ljp",
    "rjd",
    "nota",
}


def _same_candidate_columns_ocr(expected: list[str], observed: list[str]) -> bool:
    """Allow minor 1-2 char OCR header typos across repeated pages without allowing column swaps."""
    if len(expected) != len(observed) or len(expected) < 2:
        return False

    def _norm(val: str) -> str:
        return re.sub(r"[^a-z0-9\u0a80-\u0aff]", "", clean(val).lower())

    def _sim(a: str, b: str) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return difflib.SequenceMatcher(None, a, b).ratio()

    ex = [_norm(v) for v in expected]
    ob = [_norm(v) for v in observed]
    sims = [_sim(a, b) for a, b in zip(ex, ob)]
    mean_sim = sum(sims) / len(sims)
    high_ratio = sum(1 for s in sims if s >= 0.65) / len(sims)
    if mean_sim < 0.72 or high_ratio < 0.60:
        return False
    # Reject adjacent column swaps where cross-similarity beats aligned similarity.
    for i in range(len(ex) - 1):
        aligned = _sim(ex[i], ob[i]) + _sim(ex[i + 1], ob[i + 1])
        swapped = _sim(ex[i], ob[i + 1]) + _sim(ex[i + 1], ob[i])
        if swapped > aligned + 0.25:
            return False
    return True


def _looks_like_party_row(cells):
    vals = [clean(v) for v in cells if clean(v)]
    if not vals:
        return False
    short_or_party = sum(
        1
        for v in vals
        if v.lower() in _PARTY_WORDS
        or (len(v) <= 8 and re.fullmatch(r"[A-Za-z0-9()./\s-]+", v))
    )
    return short_or_party >= max(2, int(len(vals) * 0.7)) and any(
        v.lower() in _PARTY_WORDS for v in vals
    )


def schema(table, allow_missing=False, allow_legacy=False):
    """Recognise modern headers; opt-in legacy extraction remains review-only."""
    if len(table) < 2:
        return None
    from .layout_classification import classify

    observed = classify(table)
    layout_name = observed["layout"]
    if layout_name == "unclassified":
        return None
    needs_legacy = bool(
        observed.get("absent_in_observed_layout")
        or layout_name
        in (
            "english_table_without_nota",
            "english_encore_without_tendered",
            "english_encore_without_rejected",
            "english_encore_without_total",
            "english_encore_redundant_nota",
            "english_omitted_valid_sum_to_total",
        )
        or layout_name.startswith("gujarati_")
    )
    if needs_legacy and not allow_legacy:
        return None
    top, names = table[:2]
    mapping = observed["column_map"]
    start = mapping["candidate_start"]
    end = mapping["candidate_end_exclusive"]
    header_rows = observed.get("header_rows", 2)
    if header_rows == 1:
        candidates = [clean(v) for v in top[start:end]]
    else:
        has_cast_in_favour = any(
            re.search(r"valid votes? cast in favour", clean(v), re.IGNORECASE)
            for v in top
        )
        if not has_cast_in_favour and all(clean(v) for v in top[start:end]) and _looks_like_party_row(names[start:end]):
            candidates = [clean(v) for v in top[start:end]]
        else:
            candidates = []
            for j in range(start, end):
                nm = clean(names[j])
                if (
                    not nm
                    and clean(top[j])
                    and not re.search(
                        r"valid votes? cast in favour|ઉમેદવાર.*મત|તરફેણ.*મત",
                        clean(top[j]),
                        re.IGNORECASE,
                    )
                ):
                    nm = clean(top[j])
                candidates.append(nm)
    if allow_legacy:
        digit_idxs = [i for i, v in enumerate(candidates) if v.isdigit()]
        alpha_cnt = sum(1 for v in candidates if re.search(r"[A-Za-z\u0900-\u0d7f]{2,}", v))
        if digit_idxs and len(digit_idxs) <= 2 and alpha_cnt >= 2:
            for di in digit_idxs:
                candidates[di] = f"Candidate {di + 1}"
    has_dup_names = len({v for v in candidates if v}) != len([v for v in candidates if v])
    if (
        (not allow_missing and not all(candidates))
        or (has_dup_names and not (allow_legacy and all(candidates)))
        or any(v.isdigit() for v in candidates)
    ):
        return None
    result = {
        "start": start,
        "end": end,
        "width": len(top),
        "candidates": candidates,
        "station_name_column": station_name_column(
            top, names, start, review=allow_legacy
        ),
        "header_rows": header_rows,
        "layout_name": layout_name,
        "column_map": mapping,
    }
    if needs_legacy:
        result["legacy"] = observed
    return result


def _normalize_summary_key(text):
    value = clean(text).lower()
    # Strip statutory parenthetical notes like "(To be filled in the case of...)"
    value = re.sub(r"\([^)]*to\s+be\s+filled[^)]*\)", "", value)
    value = re.sub(r"to\s+be\s+filled.*$", "", value)
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return " ".join(value.split())


def _classify_summary_label(label):
    key = _normalize_summary_key(label)
    if not key:
        return None
    if key in {
        "total evm votes",
        "total no of votes recorded at polling stations",
        "total no of votes recorded at the polling stations",
        "total no of votes recorded at polling station",
        "total no of votes recorded at p s",
        "total no of voters recorded at polling station",
        "total no of voters recorded at polling stations",
        "total no of votes recoded at polling station",
        "total no of votes recoded at polling stations",
        "total number of votes recorded",
        "total no of votes recorded",
        "total votes recorded at polling stations",
        "total votes polled at polling station",
        "total votes polled at polling stations",
        "total for a c",
        "total for ac",
        "total of votes recorded at polling stations",
    } or re.fullmatch(
        r"total\s+(?:no\s+of\s+|number\s+of\s+)?vote[rs]?\s+recod?r?ded(?:\s+at\s+(?:the\s+)?(?:polling\s+stations?|p\s*s))?",
        key,
    ):
        return "evm_total"
    if key in {
        "total postal ballot votes",
        "postal ballot votes",
        "postal votes",
        "postal ballot",
        "postal",
        "p b",
        "pb",
        "no of votes recorded on postal ballot papers",
        "no of votes recoreded on postal ballot papers",
        "total no of votes recorded on postal ballot papers",
        "total no of votes recorded on postal ballot paper",
        "no of votes recorded on postal ballot paper",
        "total votes polled by postal ballot",
        "no of votes recorded on",
    } or (
        "postal" in key
        and "grand" not in key
        and ("vote" in key or "ballot" in key or key == "postal")
    ):
        return "postal_total"
    if key in {
        "total votes polled",
        "total voted polled",
        "total of votes polled",
        "total no of votes polled",
        "grand total",
        "postalballot grand total",
        "postal ballot grand total",
    }:
        return "grand_total"
    if re.search(
        r"\b(?:roun[dt]|page|sub|cumulative|progr?es+ive)\s*[-:]?\s*\d*\s*total\b|\bup\s+to\s+previous\s+round\b|\blast\s+p\s*s\s+no\b|\btotal\s*[-:]?\s*\d+\b|\bc\s*o\b.*page|\bbrought\s+forward\b|\bcarried\s+forward\b",
        key,
    ):
        return "subtotal"
    if key in {"total", "total votes", "total no of votes"}:
        return "ambiguous_total"
    return None


def _is_guide_row(cells, layout, row_index):
    cleaned = [clean(v) for v in cells]
    if cleaned == [str(i) for i in range(1, len(cells) + 1)]:
        return "column_number_guide"
    # Parenthetical, bracketed, or alphanumeric-suffix column number guides: (1), [2], 2-A, 2(A)...
    stripped_brackets = [
        re.sub(r"^[\[(]?(\d{1,3})(?:[-/]?[A-Za-z]|\([A-Za-z]\))?[\])]?$", r"\1", v)
        if row_index <= 4
        else re.sub(r"^[\[(](\d+)[\])]$", r"\1", v)
        for v in cleaned
    ]
    if stripped_brackets != cleaned and stripped_brackets == [
        str(i) for i in range(1, len(cells) + 1)
    ]:
        return "column_number_guide"
    # Guide numbering columns with blank leading/second cells (e.g. ['1','', '2',..,'19'] or ['1','2','2-A','3',...]).
    non_empty = [v for v in stripped_brackets if v]
    if (
        row_index <= 4
        and len(non_empty) >= max(2, layout["end"] - layout["start"])
        and all(v.isdigit() for v in non_empty)
    ):
        nums = [int(v) for v in non_empty]
        is_consec = nums[0] in (1, 2) and nums == list(range(nums[0], nums[0] + len(nums)))
        is_strict_inc_small = (
            nums[0] in (1, 2)
            and all(a <= b <= a + 3 for a, b in itertools.pairwise(nums))
            and nums[-1] >= nums[0] + 3
            and nums[-1] <= len(cells) + 3
        )
        if (is_consec or is_strict_inc_small) and (
            not cleaned[0]
            or (len(cleaned) > 1 and not cleaned[1])
            or (
                len(cleaned) > 1
                and stripped_brackets[0] == "1"
                and stripped_brackets[1] == "2"
            )
        ):
            if not cleaned[0] or (len(cleaned) > 1 and not cleaned[1]):
                return "column_number_guide"
            # Confirm it is not a real reconciled booth row whose sums happen to match.
            end_col = layout["column_map"].get("valid_votes")
            end_val = (
                int(cleaned[end_col])
                if isinstance(end_col, int) and end_col < len(cleaned) and cleaned[end_col].isdigit()
                else None
            )
            c_vals = [int(c) for c in cleaned[layout["start"] : layout["end"]] if c.isdigit()]
            tot_col = layout["column_map"].get("total_votes")
            tot_val = int(cleaned[tot_col]) if tot_col is not None and tot_col < len(cleaned) and cleaned[tot_col].isdigit() else None
            if end_val is None or sum(c_vals) != end_val or (tot_val is not None and tot_val < end_val):
                return "column_number_guide"
    # Legacy guide with two omitted source columns.
    guide = [str(i) for i in range(1, layout["end"] + 1)] + [
        str(i) for i in range(layout["end"] + 3, layout["end"] + 8)
    ]
    if row_index <= 3 and cleaned == guide:
        return "legacy_column_number_guide"
    # Repeated column header row like "Booth No." or "Name of Polling Station".
    if row_index <= 4 and (
        "nameofpollingstation" in re.sub(r"[^a-z]", "", clean(cells[1]).lower() if len(cells) > 1 else "")
        or clean(cells[0]).lower() in {"booth no.", "booth no", "sr. no.", "sr.no.", "sl. no."}
    ):
        return "station_name_header_guide"
    return None


def _is_signature_or_certificate_table(table):
    if not table or not table[0] or len(table[0]) > 3:
        return False
    texts = [clean(c) for row in table for c in row if clean(c)]
    if not texts:
        return True
    if any(sum(1 for c in row if re.fullmatch(r"\d[\d,]*", clean(c))) >= 3 for row in table):
        return False
    joined = " ".join(texts)
    return bool(
        re.search(
            r"RETURNING\s+OFFICER|SIGNATURE|PARLIAMENTARY\s+CONSTITUENCY|ASSEMBLY\s+CONSTITUENCY|PLACE\s*[:.-]|DATE\s*[:.-]|PART\s*[-:]?\s*I\b|CERTIFIED|PRESIDING",
            joined,
            re.IGNORECASE,
        )
    )


def _is_empty_header_only_table(table, layout):
    data_start = layout.get("header_rows", 2)
    for ri, cells in enumerate(table[data_start:], data_start):
        if len(cells) != layout["width"]:
            return False
        if not any(clean(v) for v in cells):
            continue
        if _is_guide_row(cells, layout, ri):
            continue
        return False
    return True


def _merge_split_summary_rows(table, start, row_bboxes=None):
    merged = []
    bboxes = []
    merged_indices = []
    i = 0
    while i < len(table):
        row = table[i]
        bbox = row_bboxes[i] if row_bboxes and i < len(row_bboxes) else None
        if len(row) > start and i + 1 < len(table) and len(table[i + 1]) == len(row):
            lbl = clean(row[0])
            comb = clean(" ".join(clean(c) for c in row[:start] if clean(c)))
            ckind = _classify_summary_label(lbl) or (
                _classify_summary_label(comb) if comb != lbl else None
            )
            nxt = table[i + 1]
            if (
                ckind in ("evm_total", "postal_total", "grand_total", "ambiguous_total")
                and all(not clean(v) for v in row[start:])
                and all(not clean(v) for v in nxt[:start])
                and sum(1 for v in nxt[start:] if re.fullmatch(r"\d[\d,]*", clean(v))) >= 3
            ):
                merged.append(list(row[:start]) + list(nxt[start:]))
                nxt_bbox = row_bboxes[i + 1] if row_bboxes and i + 1 < len(row_bboxes) else None
                bboxes.append(nxt_bbox or bbox)
                merged_indices.append(i)
                i += 2
                continue
        merged.append(row)
        bboxes.append(bbox)
        i += 1
    return merged, bboxes, merged_indices


def _parse_unlabeled_summary_row(cells, layout):
    start, end = layout["start"], layout["end"]
    mapping = layout["column_map"]
    valid_idx = mapping.get("valid_votes")
    tot_idx = mapping.get("total_votes")
    try:
        cand_vals = [integer(v) for v in cells[start:end]]
        nota_val = None if mapping["nota"] is None else integer(cells[mapping["nota"]])
        if valid_idx is not None:
            valid_val = integer(cells[valid_idx])
        elif tot_idx is not None:
            tot_val = integer(cells[tot_idx])
            rej_val = 0 if mapping["rejected_votes"] is None else integer(cells[mapping["rejected_votes"]])
            valid_val = tot_val - rej_val - (nota_val or 0)
        else:
            return None
    except ValueError:
        return None
    nota_before = layout["layout_name"] == "english_form20a_nota_before_valid"
    if nota_before and nota_val is not None:
        if sum(cand_vals) != valid_val and sum(cand_vals) + nota_val != valid_val:
            return None
    elif sum(cand_vals) != valid_val:
        return None
    return cand_vals


def _looks_like_continuation_table(table, active_layout):
    width = active_layout["width"]
    start, end = active_layout["start"], active_layout["end"]
    if not table or any(len(r) != width for r in table):
        return False
    valid_data_rows = 0
    for ri, cells in enumerate(table):
        if not any(clean(v) for v in cells):
            continue
        if _is_guide_row(cells, active_layout, ri):
            continue
        lbl = clean(cells[0])
        comb = clean(" ".join(clean(c) for c in cells[:start] if clean(c)))
        ser = re.sub(r"\s+Page(?: \d+)?$", "", lbl)
        if _classify_summary_label(ser) or (comb != ser and _classify_summary_label(comb)):
            valid_data_rows += 1
            continue
        if all(not clean(v) for v in cells[start:]) and re.search(
            r"RETURNING OFFICER|^\s*(?:roun[dt]\b|c/o\b|part\s*[-:]|page\s*[-:])",
            comb,
            re.IGNORECASE,
        ):
            continue
        is_serial = bool(
            re.fullmatch(r"\d+", ser)
            or re.fullmatch(r"\d+\s*/\s*\d+", ser)
            or re.fullmatch(r"\d+\s*(?:\([A-Za-z]{1,2}\)|[A-Za-z]{1,2})", ser)
        )
        if is_serial and any(re.fullmatch(r"\d[\d,]*", clean(v)) for v in cells[start:end]):
            valid_data_rows += 1
            continue
        return False
    return valid_data_rows >= 1


def parse_pages(pages, receipt, backend="pdfplumber", *, legacy_review=False):
    from .layout import canonical_tables, repeated_headers
    from .layout_classification import classify

    table_layouts = []
    for page in pages:
        for index, item in enumerate(page.get("tables", [])):
            table_layouts.append(
                {
                    **classify(item["rows"]),
                    "source_sha256": receipt.get("sha256")
                    or receipt.get("source_sha256"),
                    "document_id": receipt.get("document_id"),
                    "page": page["page"],
                    "table": index,
                    "backend": backend,
                    "input_kind": "extracted_before_layout_normalization",
                    "header_bboxes": item.get("row_bboxes", [])[:2],
                }
            )

    def selected_schema(table, allow_missing=False):
        return schema(table, allow_missing=allow_missing, allow_legacy=legacy_review)

    pages = repeated_headers(
        canonical_tables(pages), selected_schema, allow_override=legacy_review
    )
    issues = []
    notes = []
    booths, summaries = [], []
    candidates = None
    active_layout = None
    electors = set()
    identity_seen = False
    house_seen = False
    blank_aux_noted = False

    def issue(code, **details):
        issues.append({"check": code, **details})

    # Pre-scan last numeric booth position and last explicit EVM summary position
    # so intermediate or final-page "Total" subtotals are never misclassified as
    # final AC summaries or unclassified errors.
    last_booth_pos = None
    last_explicit_evm_pos = None
    pre_layout = None
    for page in pages:
        pno = page["page"]
        for ti, item in enumerate(page.get("tables", [])):
            table = item["rows"]
            lay = selected_schema(table)
            dstart = lay.get("header_rows", 2) if lay is not None else 0
            if lay is not None:
                pre_layout = lay
            elif legacy_review and pre_layout is not None and _looks_like_continuation_table(table, pre_layout):
                lay = pre_layout
                dstart = 0
            else:
                continue
            for ri, cells in enumerate(table[dstart:], dstart):
                if len(cells) != lay["width"]:
                    continue
                if _is_guide_row(cells, lay, ri):
                    continue
                lbl = clean(cells[0])
                comb = clean(
                    " ".join(clean(c) for c in cells[: lay["start"]] if clean(c))
                )
                ser = re.sub(r"\s+Page(?: \d+)?$", "", lbl)
                ckind = _classify_summary_label(ser) or (
                    _classify_summary_label(comb) if comb != ser else None
                )
                if ckind == "evm_total":
                    last_explicit_evm_pos = (pno, ti, ri)
                if (
                    re.fullmatch(r"\d+", ser)
                    or (
                        legacy_review
                        and (
                            re.fullmatch(r"\d+\s*/\s*\d+", ser)
                            or re.fullmatch(
                                r"\d+\s*(?:\([A-Za-z]{1,2}\)|[A-Za-z]{1,2})", ser
                            )
                        )
                    )
                ) and any(clean(v) for v in cells[lay["start"] :]):
                    last_booth_pos = (pno, ti, ri)

    for page in pages:
        number = page["page"]
        text = page.get("text", "")
        text_no_boilerplate = re.sub(
            r"\(\s*To\s+be\s+used\s+both\s+for\s+Parliamentary\s+and\s+Assembly[^)]*\)",
            "",
            text,
            flags=re.IGNORECASE,
        )
        for match in re.finditer(
            r"(?:Total\s+No\.?\s*(?:of\s+)?(?:the\s+)?Electors(?:\s+in\s+(?:the\s+)?(?:Legislative\s+)?(?:Assembly|Part?liamentary|Parliamentary)\s*(?:Constituency|Segment)?(?:\s*/\s*segment)?)?)\s*[.:=-]*\s*(\d[\d,]{2,})",
            text,
            re.IGNORECASE,
        ):
            electors.add(int(match[1].replace(",", "")))
        if not electors:
            # Handle value printed on the line immediately preceding "Total No. of Electors"
            for match in re.finditer(
                r"(?:^|\n)\s*(\d[\d,]{3,})\s*\n\s*Total\s+No\.?\s*(?:of\s+)?(?:the\s+)?Electors",
                text,
                re.IGNORECASE,
            ):
                electors.add(int(match[1].replace(",", "")))
        ac_patterns = (
            r"Name\s+of\s+(?:the\s+)?Assembly(?:\s*/\s*segment|\s+Segment|\s+Constituency)?\s*[.: -]*\s*0*(\d{1,3})(?:\s*[-–]|\s+(?=[^\d\s])|$)",
            r"(?:^|\n|\s|[(\[])0*(\d{1,3})\s*[-–‐—]\s*[A-Za-z][A-Za-z\s().-]{1,40}?\s+(?:Legislative\s+)?Assembly\s+(?:Constituency|Segment)",
            r"BYE[\s-]*ELECTION\s*[-:]+\s*0*(\d{1,3})\s*[-–:]",
            r"(?:^|\n)\s*0*(\d{1,3})\s*[-–]\s*[A-Za-z][A-Za-z\s().-]{1,35}\s*\n\s*Name\s+of\s+(?:the\s+)?Assembly",
        )
        ac = None
        for pat in ac_patterns:
            ac = re.search(pat, text, re.IGNORECASE)
            if ac:
                break
        if legacy_review:
            found_acs = {
                int(m[1])
                for pat in (
                    *ac_patterns,
                    r"\b0*(\d{1,3})\s*[-–‐—]\s*[A-Za-z][A-Za-z\s().-]{2,35}",
                )
                for m in re.finditer(pat, text, re.IGNORECASE)
            }
            if receipt["ac_no"] in found_acs:
                identity_seen = True
                if ac and int(ac[1]) != receipt["ac_no"]:
                    notes.append(
                        {
                            "check": "boilerplate_ac_number_ignored_target_ac_present",
                            "page": number,
                            "boilerplate_found": int(ac[1]),
                            "target_ac": receipt["ac_no"],
                            "numeric_cells_changed": 0,
                        }
                    )
            else:
                if ac:
                    found_ac_int = int(ac[1])
                    if (
                        identity_seen
                        and number > 1
                        and found_ac_int != receipt["ac_no"]
                        and str(found_ac_int) in str(receipt["ac_no"])
                    ):
                        notes.append(
                            {
                                "check": "later_page_ocr_dropped_ac_digit_ignored",
                                "page": number,
                                "found": found_ac_int,
                                "target_ac": receipt["ac_no"],
                            }
                        )
                    else:
                        identity_seen = True
                        if found_ac_int != receipt["ac_no"]:
                            issue(
                                "ac_identity_mismatch",
                                page=number,
                                found=found_ac_int,
                                expected=receipt["ac_no"],
                            )
        else:
            if ac:
                identity_seen = True
            if ac and int(ac[1]) != receipt["ac_no"]:
                issue(
                    "ac_identity_mismatch",
                    page=number,
                    found=int(ac[1]),
                    expected=receipt["ac_no"],
                )
        detected_house = (
            "assembly"
            if re.search(
                r"ELECTIONS?\s+(?:TO|OF)\s+(?:THE\s+)?(?:GUJARAT\s+(?:STATE\s+)?(?:FROM\s+(?:THE\s+)?)?)?(?:\d+\s*[-–]?\s*[A-Za-z\s().-]{0,35}?\s+)?(?:LEGISLATIVE\s+)?ASSEM(?:E)?BLY|VIDHAN\s+SABHA|વિધાનસભા",
                text_no_boilerplate,
                re.IGNORECASE,
            )
            else (
                "parliament"
                if re.search(
                    r"HOUSE\s+OF\s+(?:THE\s+)?(?:PARLIAMENT|PEOPLE)|LOK\s*SH?ABHA|PARLIAMENTARY\s+CONSTITUENCY|લોકસભા",
                    text_no_boilerplate,
                    re.IGNORECASE,
                )
                else (
                    "assembly"
                    if receipt.get("house") == "assembly"
                    and re.search(
                        r"BYE[\s-]*ELECTION|FORM\s*[-:]?\s*20\s*A\b|ASSEMBLY\s+ELECTION",
                        text_no_boilerplate,
                        re.IGNORECASE,
                    )
                    else None
                )
            )
        )
        if detected_house:
            if (
                detected_house == "assembly"
                and receipt.get("house") == "parliament"
                and re.search(
                    r"Assembly\s*(?:Constituency\s*/\s*|\s*/\s*)segment|Parliamentary\s+Constituency",
                    text_no_boilerplate,
                    re.IGNORECASE,
                )
            ):
                detected_house = "parliament"
                notes.append(
                    {
                        "check": "parliament_ac_segment_on_assembly_template",
                        "page": number,
                        "numeric_cells_changed": 0,
                    }
                )
            house_seen = True
            if detected_house != receipt["house"]:
                issue("house_identity_mismatch", page=number, found=detected_house)
        notes.extend(page.get("extraction_notes", []))
        if not page["tables"]:
            if page.get("visual_evidence", {}).get("signature_only"):
                notes.append(
                    {
                        "check": "signature_only_page",
                        "page": number,
                        "evidence": page["visual_evidence"],
                    }
                )
            else:
                issue("no_table_on_page", page=number, needs_ocr=len(text.strip()) < 40)
        for table_index, item in enumerate(page["tables"]):
            table = item["rows"]
            classification = classify(table)
            layout = selected_schema(table)
            inherited_kind = None
            forced_summary_kind = None
            if layout is None:
                if _is_signature_or_certificate_table(table) and (
                    active_layout is not None or len(page["tables"]) > 1
                ):
                    notes.append(
                        {
                            "check": "signature_or_certificate_box_ignored",
                            "page": number,
                            "table": table_index,
                            "numeric_cells_changed": 0,
                        }
                    )
                    continue
                if legacy_review and active_layout is not None and table and all(
                    len(r) == active_layout["width"] for r in table
                ):
                    if _looks_like_continuation_table(table, active_layout):
                        layout = active_layout
                        inherited_kind = "continuation"
                        notes.append(
                            {
                                "check": "continuation_header_inherited",
                                "page": number,
                                "table": table_index,
                                "numeric_cells_changed": 0,
                            }
                        )
                    elif (
                        len(table) == 1
                        and booths
                        and all(not clean(c) for c in table[0][: active_layout["start"]])
                    ):
                        cand_vals = _parse_unlabeled_summary_row(table[0], active_layout)
                        if cand_vals is not None:
                            booth_sums = [
                                sum(b["candidate_votes"][i] for b in booths)
                                for i in range(len(cand_vals))
                            ]
                            evm_s = next(
                                (s for s in summaries if s["kind"] == "evm_total"), None
                            )
                            postal_s = next(
                                (s for s in summaries if s["kind"] == "postal_total"),
                                None,
                            )
                            grand_s = next(
                                (s for s in summaries if s["kind"] == "grand_total"),
                                None,
                            )
                            if evm_s is None and cand_vals == booth_sums:
                                forced_summary_kind = "evm_total"
                            elif (
                                evm_s is not None
                                and postal_s is not None
                                and grand_s is None
                                and cand_vals
                                == [
                                    e + p
                                    for e, p in zip(
                                        evm_s["candidate_votes"],
                                        postal_s["candidate_votes"],
                                    )
                                ]
                            ):
                                forced_summary_kind = "grand_total"
                            elif (
                                evm_s is not None
                                and postal_s is None
                                and grand_s is None
                                and table_index + 1 < len(page["tables"])
                                and len(page["tables"][table_index + 1]["rows"]) == 1
                                and len(page["tables"][table_index + 1]["rows"][0])
                                == active_layout["width"]
                            ):
                                nxt_vals = _parse_unlabeled_summary_row(
                                    page["tables"][table_index + 1]["rows"][0],
                                    active_layout,
                                )
                                if nxt_vals == [
                                    e + p
                                    for e, p in zip(evm_s["candidate_votes"], cand_vals)
                                ]:
                                    forced_summary_kind = "postal_total"
                            if forced_summary_kind is not None:
                                layout = active_layout
                                inherited_kind = "split_summary"
                                notes.append(
                                    {
                                        "check": "split_summary_table_attached",
                                        "page": number,
                                        "table": table_index,
                                        "kind": forced_summary_kind,
                                        "numeric_cells_changed": 0,
                                    }
                                )
                if layout is None:
                    issue(
                        "unsupported_table_header",
                        page=number,
                        table=table_index,
                        layout_class=classification["layout"],
                        nota_status=classification["nota_status"],
                    )
                    continue
            if (
                inherited_kind is None
                and number == pages[-1]["page"]
                and booths
                and _is_empty_header_only_table(table, layout)
            ):
                notes.append(
                    {
                        "check": "empty_trailing_header_table_ignored",
                        "page": number,
                        "table": table_index,
                        "numeric_cells_changed": 0,
                    }
                )
                continue
            if inherited_kind is None and layout.get("legacy"):
                issue(
                    "legacy_layout_requires_source_review",
                    page=number,
                    table=table_index,
                    absent_metrics=layout["legacy"]["absent_in_observed_layout"],
                )
            if candidates is None:
                candidates = layout["candidates"]
                active_layout = layout
            if candidates != layout["candidates"]:
                if (
                    legacy_review
                    and backend != "pdfplumber"
                    and active_layout is not None
                    and layout["start"] == active_layout["start"]
                    and layout["width"] == active_layout["width"]
                    and _same_candidate_columns_ocr(candidates, layout["candidates"])
                ):
                    layout = {**layout, "candidates": candidates}
                    notes.append(
                        {
                            "check": "ocr_repeated_header_minor_typo_aligned",
                            "page": number,
                            "table": table_index,
                            "numeric_cells_changed": 0,
                        }
                    )
                else:
                    issue("candidate_column_drift", page=number, table=table_index)
                    continue
            data_start = 0 if inherited_kind is not None else layout.get("header_rows", 2)
            row_bboxes = item.get("row_bboxes", [None] * len(table))
            merged_tail, merged_bboxes, merged_idx = _merge_split_summary_rows(
                table[data_start:],
                layout["start"],
                row_bboxes[data_start:] if len(row_bboxes) >= len(table) else None,
            )
            for mi in merged_idx:
                notes.append(
                    {
                        "check": "split_summary_row_merged",
                        "page": number,
                        "table": table_index,
                        "row": data_start + mi,
                        "numeric_cells_changed": 0,
                    }
                )
            for offset_i, cells in enumerate(merged_tail):
                row_index = data_start + offset_i
                source = {
                    "page": number,
                    "table": table_index,
                    "row": row_index,
                    "bbox": merged_bboxes[offset_i]
                    if offset_i < len(merged_bboxes)
                    else None,
                }
                if len(cells) != layout["width"]:
                    issue("row_width", **source)
                    continue
                cells = list(cells)
                if not any(clean(v) for v in cells):
                    notes.append({"check": "empty_source_grid_row", **source})
                    continue
                guide_note = _is_guide_row(cells, layout, row_index)
                if guide_note:
                    notes.append({"check": guide_note, **source})
                    continue
                if (
                    row_index <= 4
                    and layout["station_name_column"]
                    and len(cells) > 1
                    and not clean(cells[1])
                    and [clean(v) for v in cells if clean(v)]
                    == [str(i) for i in range(1, len(cells))]
                ):
                    notes.append(
                        {"check": "station_name_column_number_guide", **source}
                    )
                    continue
                label = clean(cells[0])
                if label in {"##", "---"} and all(
                    not clean(v) or clean(v) in {"##", "-", "---"}
                    for v in cells[layout["start"] :]
                ):
                    notes.append({"check": "section_divider_row", "raw_label": label, **source})
                    continue
                combined_label = clean(
                    " ".join(clean(c) for c in cells[: layout["start"]] if clean(c))
                )
                # Empty numeric body with round/section divider text (e.g. "ROUND :- 1").
                if all(not clean(v) for v in cells[layout["start"] :]):
                    if re.search(r"RETURNING OFFICER", combined_label, re.IGNORECASE):
                        notes.append({"check": "signature_table_footer", **source})
                        continue
                    if re.search(
                        r"^\s*(?:roun[dt]\b|c/o\b|part\s*[-:]|page\s*[-:])",
                        combined_label,
                        re.IGNORECASE,
                    ):
                        notes.append(
                            {
                                "check": "section_divider_row",
                                "raw_label": combined_label,
                                **source,
                            }
                        )
                        continue
                # Page footer can straddle the serial and booth cells in mPDF.
                serial = re.sub(r"\s+Page(?: \d+)?$", "", label)
                if serial != label:
                    notes.append(
                        {
                            "check": "page_footer_removed_from_serial",
                            **source,
                            "raw": label,
                        }
                    )
                    if label.endswith("Page") and layout["start"] == 2:
                        lines = (cells[1] or "").splitlines()
                        if len(lines) == 2 and lines[1].strip() == str(number):
                            cells[1] = lines[0]
                        else:
                            issue("ambiguous_split_page_footer", **source)
                kind = forced_summary_kind or _classify_summary_label(serial)
                if kind is None and combined_label != serial:
                    kind = _classify_summary_label(combined_label)
                if kind == "subtotal":
                    notes.append(
                        {
                            "check": "page_or_round_subtotal_ignored",
                            "raw_label": combined_label or label,
                            **source,
                        }
                    )
                    continue
                if kind == "ambiguous_total":
                    pos = (number, table_index, row_index)
                    if (last_booth_pos is not None and pos < last_booth_pos) or (
                        last_explicit_evm_pos is not None
                        and pos < last_explicit_evm_pos
                    ):
                        notes.append(
                            {
                                "check": "page_or_round_subtotal_ignored",
                                "raw_label": combined_label or label,
                                **source,
                            }
                        )
                        continue
                    has_evm = any(s["kind"] == "evm_total" for s in summaries)
                    has_postal = any(s["kind"] == "postal_total" for s in summaries)
                    if has_evm or has_postal:
                        kind = "grand_total"
                    else:
                        kind = "evm_total"
                aux_match = None
                slash_match = None
                combined_station_match = None
                bracket_serial = re.fullmatch(r"[\[(]\s*(\d+)\s*[\])]", serial) if legacy_review else None
                if bracket_serial:
                    serial = bracket_serial.group(1)
                if kind is None and not re.fullmatch(r"\d+", serial):
                    if (
                        legacy_review
                        and not label
                        and not combined_label
                        and booths
                    ):
                        unlabeled_cands = _parse_unlabeled_summary_row(cells, layout)
                        if unlabeled_cands is not None:
                            pos = (number, table_index, row_index)
                            running_sums = [
                                sum(b["candidate_votes"][i] for b in booths)
                                for i in range(len(unlabeled_cands))
                            ]
                            if last_booth_pos is not None and pos < last_booth_pos:
                                page_booths = [
                                    b for b in booths if b["page"] == number
                                ]
                                page_sums = (
                                    [
                                        sum(
                                            b["candidate_votes"][i]
                                            for b in page_booths
                                        )
                                        for i in range(len(unlabeled_cands))
                                    ]
                                    if len(page_booths) >= 2
                                    else None
                                )
                                if (
                                    len(booths) >= 2
                                    and sum(unlabeled_cands) > 0
                                    and (
                                        unlabeled_cands == running_sums
                                        or (
                                            page_sums is not None
                                            and unlabeled_cands == page_sums
                                        )
                                    )
                                ):
                                    notes.append(
                                        {
                                            "check": "unlabeled_page_subtotal_ignored",
                                            **source,
                                        }
                                    )
                                    continue
                            else:
                                evm_s = next(
                                    (s for s in summaries if s["kind"] == "evm_total"),
                                    None,
                                )
                                postal_s = next(
                                    (
                                        s
                                        for s in summaries
                                        if s["kind"] == "postal_total"
                                    ),
                                    None,
                                )
                                grand_s = next(
                                    (
                                        s
                                        for s in summaries
                                        if s["kind"] == "grand_total"
                                    ),
                                    None,
                                )
                                if evm_s is None and unlabeled_cands == running_sums:
                                    kind = "evm_total"
                                    notes.append(
                                        {
                                            "check": "unlabeled_final_evm_total_proved_by_booth_sum",
                                            **source,
                                        }
                                    )
                                elif (
                                    evm_s is not None
                                    and postal_s is not None
                                    and grand_s is None
                                    and unlabeled_cands
                                    == [
                                        e + p
                                        for e, p in zip(
                                            evm_s["candidate_votes"],
                                            postal_s["candidate_votes"],
                                        )
                                    ]
                                ):
                                    kind = "grand_total"
                                    notes.append(
                                        {
                                            "check": "unlabeled_final_grand_total_proved_by_sum",
                                            **source,
                                        }
                                    )
                                elif (
                                    evm_s is not None
                                    and postal_s is None
                                    and grand_s is None
                                    and offset_i + 1 < len(merged_tail)
                                ):
                                    nxt_cells = merged_tail[offset_i + 1]
                                    if len(nxt_cells) == layout["width"]:
                                        nxt_lbl = clean(
                                            " ".join(
                                                clean(c)
                                                for c in nxt_cells[: layout["start"]]
                                                if clean(c)
                                            )
                                        )
                                        nxt_kind = (
                                            _classify_summary_label(nxt_lbl)
                                            if nxt_lbl
                                            else None
                                        )
                                        if not nxt_lbl or nxt_kind in (
                                            "grand_total",
                                            "ambiguous_total",
                                        ):
                                            nxt_vals = _parse_unlabeled_summary_row(
                                                nxt_cells, layout
                                            )
                                            if nxt_vals is not None and nxt_vals == [
                                                e + p
                                                for e, p in zip(
                                                    evm_s["candidate_votes"],
                                                    unlabeled_cands,
                                                )
                                            ]:
                                                kind = "postal_total"
                                                notes.append(
                                                    {
                                                        "check": "unlabeled_final_postal_total_proved_by_grand_sum",
                                                        **source,
                                                    }
                                                )
                    if kind is None and legacy_review:
                        slash_match = re.fullmatch(r"(\d+)\s*/\s*(\d+)", serial)
                        if not slash_match:
                            aux_match = re.fullmatch(
                                r"(\d+)\s*(?:[-–‐—]\s*([A-Za-z]{1,2})|\(([A-Za-z]{1,2})\)|([A-Za-z]{1,2}))",
                                serial,
                            )
                        if not slash_match and not aux_match and layout["start"] == 1:
                            combined_station_match = re.fullmatch(
                                r"(\d+(?:\s*[-–‐—/]\s*[A-Za-z]{1,2}|\s*\([A-Za-z]{1,2}\)|[A-Za-z])?)\s*[-–‐—:]\s*([A-Za-z\u0900-\u0d7f].*)",
                                serial,
                            )
                    if kind is None and not aux_match and not slash_match and not combined_station_match:
                        issue("unclassified_row", raw_label=label, **source)
                        continue
                start, end = layout["start"], layout["end"]
                row_body_text = " ".join(clean(c) for c in cells[start:] if clean(c)).lower()
                if (
                    kind == "postal_total"
                    and receipt["house"] == "parliament"
                    and (
                        "to be filled" in row_body_text
                        or "not applicable" in row_body_text
                        or (
                            all(
                                not clean(v)
                                or clean(v).lower() in {"-", "--", "\xad", "nil", "n.a.", "na", "n/a", "not applicable"}
                                for v in cells[start:end]
                            )
                            and all(
                                not clean(v)
                                or clean(v).lower() in {"0", "-", "--", "\xad", "nil", "n.a.", "na", "n/a", "not applicable"}
                                for v in cells[end:]
                            )
                        )
                    )
                ):
                    notes.append({"check": "postal_not_attributable_to_ac", **source})
                    continue
                mapping = layout["column_map"]
                legacy = layout.get("legacy")
                nota_before_valid = layout["layout_name"] == "english_form20a_nota_before_valid"
                row_metric_status = {}

                def _parse_int_cell(raw_val, *, allow_spaced=False, strip_page_footer=False):
                    txt = clean(raw_val)
                    if strip_page_footer:
                        txt = re.sub(r"\s+Page(?: \d+)?$", "", txt)
                    if allow_spaced and re.fullmatch(r"(?:\d\s+){2,}\d", txt):
                        txt = txt.replace(" ", "")
                    return integer(txt)

                _AUX_NA_TOKENS = {"", "-", "--", "\xad", "n", "i", "l", "n.a.", "na", "n/a", "not applicable"}
                probable_cause = None
                is_zero_turnout_booth = (
                    legacy_review
                    and kind is None
                    and mapping["valid_votes"] is not None
                    and clean(cells[mapping["valid_votes"]]) == "0"
                    and (
                        mapping["total_votes"] is None
                        or clean(cells[mapping["total_votes"]]) in ("", "0")
                    )
                    and (
                        mapping["rejected_votes"] is None
                        or clean(cells[mapping["rejected_votes"]]).lower()
                        in (_AUX_NA_TOKENS | {"0"})
                    )
                    and (
                        mapping["nota"] is None
                        or clean(cells[mapping["nota"]]) in ("", "0")
                    )
                    and any(not clean(v) for v in cells[start:end])
                    and all(clean(v) in ("", "0") for v in cells[start:end])
                )
                try:
                    if is_zero_turnout_booth:
                        cand_vals = [0] * (end - start)
                        valid_val = 0
                        nota_val = 0 if mapping["nota"] is not None else None
                        total_val = 0 if mapping["total_votes"] is not None else None
                        rej_val = (
                            None
                            if mapping["rejected_votes"] is None
                            else (
                                0
                                if clean(cells[mapping["rejected_votes"]]) in ("0", "nil", "NIL")
                                else None
                            )
                        )
                        if mapping["rejected_votes"] is not None and rej_val is None:
                            row_metric_status["rejected_votes"] = "blank_in_source"
                        ten_val = (
                            None
                            if mapping["tendered_votes"] is None
                            else (
                                0
                                if clean(cells[mapping["tendered_votes"]]) in ("0", "nil", "NIL")
                                else None
                            )
                        )
                        if mapping["tendered_votes"] is not None and ten_val is None:
                            row_metric_status["tendered_votes"] = "blank_in_source"
                        probable_cause = "unfunctional_or_zero_turnout_booth"
                        notes.append(
                            {
                                "check": "unfunctional_or_zero_turnout_booth_proved_by_zero_totals",
                                "probable_cause": (
                                    "Unfunctional, boycotted, or zero-turnout polling station "
                                    "(Valid=0, Total=0; blank candidate cells mathematically proved 0)"
                                ),
                                **source,
                                "numeric_cells_changed": 0,
                            }
                        )
                    else:
                        if legacy_review and any(clean(v).lower() in ("-", "--", "—", "nil") for v in cells[start:end]):
                            cand_vals = [
                                0 if clean(v).lower() in ("-", "--", "—", "nil") else _parse_int_cell(v, allow_spaced=bool(kind))
                                for v in cells[start:end]
                            ]
                            if mapping["valid_votes"] is not None:
                                _vv_check = _parse_int_cell(cells[mapping["valid_votes"]], allow_spaced=bool(kind))
                                if sum(cand_vals) != _vv_check:
                                    # Revert dash-as-zero if it does not satisfy exact row conservation
                                    cand_vals = [_parse_int_cell(v, allow_spaced=bool(kind)) for v in cells[start:end]]
                        else:
                            cand_vals = [_parse_int_cell(v, allow_spaced=bool(kind)) for v in cells[start:end]]
                        if mapping["valid_votes"] is None:
                            valid_val = sum(cand_vals)
                            row_metric_status["valid_votes"] = "derived_from_candidates_omitted_in_source"
                        else:
                            valid_val = _parse_int_cell(cells[mapping["valid_votes"]], allow_spaced=bool(kind))
                        if mapping["nota"] is None:
                            nota_val = None
                        else:
                            nota_raw = cells[mapping["nota"]]
                            if legacy_review and not clean(nota_raw):
                                nota_val = None
                                row_metric_status["nota"] = "blank_in_source"
                            else:
                                nota_val = _parse_int_cell(nota_raw, allow_spaced=bool(kind))
                        if mapping["total_votes"] is None:
                            total_val = None
                        else:
                            tot_raw = cells[mapping["total_votes"]]
                            if legacy_review and not clean(tot_raw):
                                total_val = None
                                row_metric_status["total_votes"] = "blank_in_source"
                            else:
                                total_val = _parse_int_cell(tot_raw, allow_spaced=bool(kind))
                        if mapping["rejected_votes"] is None:
                            rej_val = None
                        else:
                            rej_raw = cells[mapping["rejected_votes"]]
                            rej_clean = clean(rej_raw).lower()
                            if legacy_review and rej_clean == "nil":
                                rej_val = 0
                            elif legacy_review and (not rej_clean or rej_clean in _AUX_NA_TOKENS):
                                rej_val = None
                                row_metric_status["rejected_votes"] = "blank_in_source"
                            else:
                                rej_val = _parse_int_cell(rej_raw, allow_spaced=bool(kind), strip_page_footer=True)
                        if mapping["tendered_votes"] is None:
                            ten_val = None
                        else:
                            ten_raw = cells[mapping["tendered_votes"]]
                            ten_clean = clean(ten_raw).lower()
                            if legacy_review and ten_clean == "nil":
                                ten_val = 0
                            elif legacy_review and (not ten_clean or ten_clean in _AUX_NA_TOKENS):
                                ten_val = None
                                row_metric_status["tendered_votes"] = "blank_in_source"
                            else:
                                ten_val = _parse_int_cell(ten_raw, allow_spaced=bool(kind), strip_page_footer=True)
                except ValueError as exc:
                    issue("invalid_numeric_cell", error=str(exc), **source)
                    continue
                if row_metric_status and not blank_aux_noted:
                    blank_aux_noted = True
                    issue(
                        "source_blank_auxiliary_metric_requires_review",
                        fields=sorted(row_metric_status),
                        page=number,
                        table=table_index,
                    )
                record = dict(
                    kind=kind or "booth",
                    candidate_votes=cand_vals,
                    valid_votes=valid_val,
                    rejected_votes=rej_val,
                    nota=nota_val,
                    total_votes=total_val,
                    tendered_votes=ten_val,
                    **source,
                )
                if probable_cause:
                    record["probable_cause"] = probable_cause
                if legacy or row_metric_status:
                    original_layout = next(
                        (
                            item
                            for item in table_layouts
                            if item["page"] == number and item["table"] == table_index
                        ),
                        None,
                    )
                    m_status = {
                        key: (
                            row_metric_status[key]
                            if key in row_metric_status
                            else (
                                "absent_in_observed_layout"
                                if mapping[key] is None
                                else "present"
                            )
                        )
                        for key in (
                            "valid_votes",
                            "rejected_votes",
                            "nota",
                            "total_votes",
                            "tendered_votes",
                        )
                    }
                    record["metric_status"] = m_status
                    if legacy:
                        record.update(
                            layout_class=legacy["layout"],
                            header_sha256=original_layout["header_sha256"]
                            if original_layout
                            else None,
                            normalized_header_sha256=legacy["header_sha256"],
                            legacy_review_version=LEGACY_REVIEW_VERSION,
                        )
                if nota_before_valid:
                    nota_in_valid = (
                        record["nota"] is not None
                        and sum(record["candidate_votes"]) + record["nota"]
                        == record["valid_votes"]
                    )
                    nota_excl_valid = (
                        sum(record["candidate_votes"]) == record["valid_votes"]
                    )
                    if nota_in_valid and not nota_excl_valid and not any(
                        i["check"] == "form20a_nota_in_valid_requires_source_review"
                        and i.get("page") == number
                        and i.get("table") == table_index
                        for i in issues
                    ):
                        issue(
                            "form20a_nota_in_valid_requires_source_review",
                            page=number,
                            table=table_index,
                        )
                    if not (nota_in_valid or nota_excl_valid):
                        issue("row_candidate_sum", **source)
                    if record["rejected_votes"] is None or record["total_votes"] is None:
                        notes.append(
                            {
                                "check": "metric_arithmetic_unavailable",
                                "operation": "row_total_sum",
                                "fields": [
                                    f
                                    for f in ("rejected_votes", "total_votes")
                                    if record[f] is None
                                ],
                                **source,
                            }
                        )
                    else:
                        expected_total = (
                            record["valid_votes"] + record["rejected_votes"]
                            if nota_in_valid
                            else record["valid_votes"]
                            + record["rejected_votes"]
                            + record["nota"]
                        )
                        if expected_total != record["total_votes"]:
                            issue("row_total_sum", **source)
                else:
                    if sum(record["candidate_votes"]) != record["valid_votes"]:
                        issue("row_candidate_sum", **source)
                    if (
                        record["nota"] is None
                        or record["total_votes"] is None
                        or record["rejected_votes"] is None
                    ):
                        notes.append(
                            {
                                "check": "metric_arithmetic_unavailable",
                                "operation": "row_total_sum",
                                "fields": [
                                    f
                                    for f in ("rejected_votes", "nota", "total_votes")
                                    if record[f] is None
                                ],
                                **source,
                            }
                        )
                    elif (
                        record["valid_votes"]
                        + record["rejected_votes"]
                        + record["nota"]
                        != record["total_votes"]
                    ):
                        issue("row_total_sum", **source)
                if kind:
                    summaries.append(record)
                else:
                    if start == 3:
                        raw_c1 = clean(cells[1])
                        raw_c2 = clean(cells[2])
                        if (
                            legacy_review
                            and re.fullmatch(r"\d+(?:\s*/\s*\d+|\s*[-/]?\s*[A-Za-z]{1,2})?", raw_c2)
                            and re.search(r"[A-Za-z\u0900-\u0d7f]{2,}", raw_c1)
                        ):
                            booth = raw_c2
                            st_name = raw_c1 or None
                        elif legacy_review and (
                            m_c1 := re.match(
                                r"^(\d+[A-Za-z]?)\s*[-–‐—]\s*[A-Za-z\u0900-\u0d7f]{2,}",
                                raw_c1,
                            )
                        ):
                            booth = m_c1.group(1)
                            st_name = raw_c1
                        else:
                            booth = raw_c1
                            st_name = raw_c2 or None
                    elif start == 2 and layout["station_name_column"]:
                        booth = serial
                        st_name = clean(cells[1]) or None
                    elif start == 2:
                        raw_b = clean(cells[1])
                        combined_m = (
                            re.match(
                                r"^(\d+[A-Za-z]?)\s*[-–‐—]\s*[A-Za-z\u0900-\u0d7f]{2,}",
                                raw_b,
                            )
                            if legacy_review
                            else None
                        )
                        if combined_m:
                            booth = combined_m.group(1)
                            st_name = raw_b
                        elif (
                            legacy_review
                            and re.fullmatch(r"\d+", serial)
                            and re.match(r"^[A-Za-z\u0900-\u0d7f]", raw_b)
                        ):
                            booth = serial
                            st_name = raw_b
                        else:
                            booth = raw_b
                            st_name = None
                    elif combined_station_match:
                        booth = clean(combined_station_match.group(1))
                        st_name = clean(combined_station_match.group(2)) or None
                    else:
                        booth = serial
                        st_name = None
                    if not re.fullmatch(
                        r"\d+(?:\s*/\s*\d+|\s*[-/]?\s*[A-Za-z]+)?", booth
                    ) and not (
                        legacy_review
                        and (
                            parenthetical_booth(booth)
                            or re.fullmatch(
                                r"\d+\s*(?:[([][A-Za-z]{1,2}[\])〕]?|[A-Za-z]{1,2})?(?:\s*/\s*\d+)?",
                                booth,
                            )
                        )
                    ):
                        issue("booth_id_unreadable", value=booth, **source)
                    if aux_match:
                        base_no = int(aux_match.group(1))
                        suffix = (
                            aux_match.group(2)
                            or aux_match.group(3)
                            or aux_match.group(4)
                        ).upper()
                        record.update(
                            serial_no=base_no,
                            booth_id=booth,
                            station_name=st_name,
                            _aux_key=(base_no, suffix),
                        )
                    elif slash_match:
                        base_no = int(slash_match.group(1))
                        record.update(
                            serial_no=base_no,
                            booth_id=booth,
                            station_name=st_name,
                            _aux_key=(base_no, ""),
                        )
                    elif combined_station_match:
                        base_m = re.match(r"(\d+)", booth)
                        base_no = int(base_m.group(1)) if base_m else 0
                        suf_m = re.search(r"([A-Za-z]{1,2})$", booth)
                        record.update(
                            serial_no=base_no,
                            booth_id=booth,
                            station_name=st_name,
                            _aux_key=(base_no, suf_m.group(1).upper() if suf_m else ""),
                        )
                    else:
                        record.update(
                            serial_no=int(serial),
                            booth_id=booth,
                            station_name=st_name,
                            _aux_key=(int(serial), ""),
                        )
                    booths.append(record)
    if not identity_seen:
        issue("ac_identity_unreadable")
    if not house_seen:
        issue("house_identity_unreadable")
    candidates = candidates or []
    if not booths:
        issue("no_booth_rows")
    has_aux_booths = any(b.get("_aux_key", (0, ""))[1] for b in booths)
    if has_aux_booths:
        keys = [b["_aux_key"] for b in booths]
        base_nums = {k[0] for k in keys}
        missing_bases = sorted(set(range(1, max(base_nums) + 1)) - base_nums)
        if missing_bases:
            issue("missing_booth_serials", values=missing_bases)
        if keys != sorted(keys):
            issue("booth_order")
        dup_keys = [k for k, v in Counter(keys).items() if v > 1]
        if dup_keys:
            issue("duplicate_serial_no", values=[f"{a}{b}" for a, b in dup_keys])
        else:
            for idx, b in enumerate(booths, 1):
                b["serial_no"] = idx
        dup_booths = [k for k, v in Counter(b["booth_id"] for b in booths).items() if v > 1]
        if dup_booths:
            issue("duplicate_booth_id", values=dup_booths)
    else:
        for key in ("serial_no", "booth_id"):
            duplicates = [k for k, v in Counter(b[key] for b in booths).items() if v > 1]
            if duplicates:
                issue("duplicate_" + key, values=duplicates)
        if booths:
            serials = {b["serial_no"] for b in booths}
            missing = sorted(set(range(1, max(serials) + 1)) - serials)
            if missing:
                issue("missing_booth_serials", values=missing)
            if [b["serial_no"] for b in booths] != sorted(b["serial_no"] for b in booths):
                issue("booth_order")
    for b in booths:
        b.pop("_aux_key", None)
    totals = {}
    for kind in ("evm_total", "postal_total", "grand_total"):
        found = [s for s in summaries if s["kind"] == kind]
        if len(found) == 1:
            totals[kind] = found[0]
        elif len(found) > 1:
            issue("duplicate_summary", kind=kind)
    combined_grand_reclassified = False
    if (
        legacy_review
        and booths
        and candidates
        and "postal_total" in totals
        and "evm_total" in totals
        and "grand_total" not in totals
    ):
        evm_cand = totals["evm_total"]
        postal_cand = totals["postal_total"]
        evm_pos = (evm_cand["page"], evm_cand["table"], evm_cand["row"])
        postal_pos = (postal_cand["page"], postal_cand["table"], postal_cand["row"])
        if (
            evm_pos > postal_pos
            and any(v > 0 for v in postal_cand["candidate_votes"])
            and all(
                sum(b["candidate_votes"][i] for b in booths)
                + postal_cand["candidate_votes"][i]
                == evm_cand["candidate_votes"][i]
                for i in range(len(candidates))
            )
        ):
            evm_cand["kind"] = "grand_total"
            totals["grand_total"] = totals.pop("evm_total")
            combined_grand_reclassified = True
            notes.append(
                {
                    "check": "combined_evm_plus_postal_row_reclassified_to_grand_total",
                    "page": evm_cand["page"],
                    "table": evm_cand["table"],
                    "row": evm_cand["row"],
                }
            )
    if (
        legacy_review
        and receipt.get("house") == "parliament"
        and booths
        and candidates
        and "evm_total" not in totals
        and "postal_total" not in totals
        and "grand_total" in totals
        and all(
            sum(b["candidate_votes"][i] for b in booths)
            == totals["grand_total"]["candidate_votes"][i]
            for i in range(len(candidates))
        )
    ):
        totals["evm_total"] = totals["grand_total"]
        notes.append({"check": "parliamentary_single_total_proved_as_evm_total"})
    if "evm_total" not in totals and not combined_grand_reclassified:
        issue("missing_evm_total")
    if "grand_total" not in totals:
        if (
            receipt.get("house") == "parliament"
            and "evm_total" in totals
            and (
                any(n.get("check") == "postal_not_attributable_to_ac" for n in notes)
                or (legacy_review and "postal_total" not in totals)
            )
        ):
            notes.append({"check": "grand_total_not_printed_for_parliamentary_ac_segment"})
        else:
            issue("missing_grand_total")
    if receipt["house"] == "assembly" and "postal_total" not in totals:
        issue("missing_postal_total")
    metrics = ["valid_votes", "rejected_votes", "nota", "total_votes", "tendered_votes"]
    if "evm_total" in totals:
        evm = totals["evm_total"]
        for i in range(len(candidates)):
            actual = sum(b["candidate_votes"][i] for b in booths)
            if actual != evm["candidate_votes"][i]:
                issue(
                    "candidate_evm_sum",
                    candidate=i + 1,
                    actual=actual,
                    expected=evm["candidate_votes"][i],
                )
        for field in metrics:
            if evm[field] is None or any(b[field] is None for b in booths):
                notes.append(
                    {
                        "check": "metric_arithmetic_unavailable",
                        "operation": "evm_metric_sum",
                        "field": field,
                    }
                )
                continue
            actual = sum(b[field] for b in booths)
            if actual != evm[field]:
                issue("evm_metric_sum", field=field, actual=actual, expected=evm[field])
    if "evm_total" in totals and "grand_total" in totals:
        evm, grand, postal = (
            totals["evm_total"],
            totals["grand_total"],
            totals.get("postal_total"),
        )
        for field in metrics:
            if (
                evm[field] is None
                or grand[field] is None
                or (postal and postal[field] is None)
            ):
                notes.append(
                    {
                        "check": "metric_arithmetic_unavailable",
                        "operation": "grand_total_sum",
                        "field": field,
                    }
                )
                continue
            if evm[field] + (postal[field] if postal else 0) != grand[field]:
                issue("grand_total_sum", field=field)
        for i in range(len(candidates)):
            if (
                evm["candidate_votes"][i]
                + (postal["candidate_votes"][i] if postal else 0)
                != grand["candidate_votes"][i]
            ):
                issue("candidate_grand_sum", candidate=i + 1)
    if len(electors) != 1:
        issue("elector_count_missing_or_inconsistent", values=sorted(electors))
    elif (
        totals.get("grand_total", {}).get("total_votes") is None
        and "grand_total" in totals
    ):
        notes.append(
            {
                "check": "metric_arithmetic_unavailable",
                "operation": "votes_exceed_electors",
                "field": "total_votes",
            }
        )
    elif totals.get("grand_total", {}).get("total_votes", 0) > next(iter(electors)):
        issue("votes_exceed_electors")
    if backend != "pdfplumber":
        issue("ocr_requires_independent_review", backend=backend)
    return {
        "schema_version": 1,
        "parser_version": PARSER_VERSION,
        "legacy_review_version": LEGACY_REVIEW_VERSION if legacy_review else None,
        "parsed_at": now(),
        "document": receipt,
        "backend": backend,
        "status": "needs_review" if issues else "reconciled",
        "page_count": len(pages),
        "candidates": candidates,
        "booths": booths,
        "summaries": summaries,
        "issues": issues,
        "notes": notes,
        "table_layouts": table_layouts,
        "electors": next(iter(electors)) if len(electors) == 1 else None,
        "verification_scope": "Internal arithmetic and table coverage only; no independent ECI totals or polling-station roster verification.",
    }


def extract_pages(path):
    import pdfplumber

    pages = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            # Remove only a positively identified 'Page N' text layer. Its glyphs
            # sometimes overlap numeric cells in the PDF; no vote glyph is edited.
            from collections import defaultdict

            groups = defaultdict(list)
            for char in page.chars:
                groups[
                    (
                        round(char["top"], 1),
                        char["fontname"],
                        round(char["size"], 1),
                    )
                ].append(char)
            removed = []
            for chars in groups.values():
                ordered = sorted(chars, key=lambda c: c["x0"])
                txt = "".join(c["text"] for c in ordered)
                idx = txt.find(f"Page {number}")
                if idx >= 0:
                    end_idx = idx + len(f"Page {number}")
                    # Match exact "Page N" token (not "Page 10" when number is 1).
                    if end_idx == len(ordered) or not ordered[end_idx]["text"].isdigit():
                        removed.extend(ordered[idx:end_idx])
            ids = {id(c) for c in removed}
            filtered = page.filter(lambda obj, ids=ids: id(obj) not in ids)
            extraction_notes = (
                [
                    {
                        "check": "removed_identified_page_footer",
                        "page": number,
                        "text": f"Page {number}",
                        "glyphs": removed,
                    }
                ]
                if removed
                else []
            )
            tables = []
            for table in filtered.find_tables():
                tables.append(
                    {
                        "bbox": list(table.bbox),
                        "rows": table.extract(),
                        "row_bboxes": [list(r.bbox) for r in table.rows],
                    }
                )
            pages.append(
                {
                    "page": number,
                    "width": page.width,
                    "height": page.height,
                    "text": page.extract_text() or "",
                    "tables": tables,
                    "extraction_notes": extraction_notes,
                }
            )
            page.close()
    from .layout import augment_geometry

    return augment_geometry(pages, path)


def write_csv(path, fields, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def export(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "result.json").unlink(missing_ok=True)
    # Remove old reconciled output if reprocessing later quarantines this document.
    for folder in ("reconciled", "review"):
        for p in (output / folder).glob("*.csv"):
            p.unlink()
    folder = output / ("reconciled" if result["status"] == "reconciled" else "review")
    folder.mkdir(exist_ok=True)
    doc = result["document"]
    base = {
        k: doc.get(k)
        for k in ("election_id", "document_id", "ac_no", "pc_no", "sha256")
    }
    base["quality_status"] = result["status"]
    vote_rows, metrics, summaries = [], [], []
    for row in result["booths"] + result["summaries"]:
        context = dict(
            base,
            row_kind=row["kind"],
            serial_no=row.get("serial_no"),
            booth_id=row.get("booth_id"),
            station_name=row.get("station_name"),
            page=row["page"],
            table=row["table"],
            row=row["row"],
        )
        for i, (candidate, votes) in enumerate(
            zip(result["candidates"], row["candidate_votes"]), 1
        ):
            record = dict(context, candidate_number=i, candidate=candidate, votes=votes)
            (vote_rows if row["kind"] == "booth" else summaries).append(record)
        metrics.append(
            dict(
                context,
                **{
                    k: row[k]
                    for k in (
                        "valid_votes",
                        "rejected_votes",
                        "nota",
                        "total_votes",
                        "tendered_votes",
                    )
                },
            )
        )
    context_fields = list(base) + [
        "row_kind",
        "serial_no",
        "booth_id",
        "station_name",
        "page",
        "table",
        "row",
    ]
    fields = context_fields + ["candidate_number", "candidate", "votes"]
    write_csv(folder / "candidate_booth_votes.csv", fields, vote_rows)
    write_csv(folder / "candidate_summaries.csv", fields, summaries)
    write_csv(
        folder / "booth_and_summary_metrics.csv",
        context_fields
        + ["valid_votes", "rejected_votes", "nota", "total_votes", "tendered_votes"],
        metrics,
    )
    atomic_json(
        output / "artifacts.json",
        {
            "result_sha256": hashlib.sha256(
                (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
            ).hexdigest(),
            "pages_sha256": (
                sha256(output / "pages.json")
                if (output / "pages.json").exists()
                else None
            ),
            "files": [
                {"path": str(p.relative_to(output)), "sha256": sha256(p)}
                for p in sorted(folder.glob("*.csv"))
            ],
        },
    )
    atomic_json(output / "result.json", result)


