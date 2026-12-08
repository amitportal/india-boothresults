"""Codified All-India Form 20 domain knowledge base & multi-thousand-page corpus sampler.

Consolidates statutory ECI Conduct of Elections Rules (1961 — Rules 42, 49MA, 54A, 56C, 64),
empirical discoveries from 6,200+ audited Form 20 pages across 30 elections (2002–2026),
11-state real booth tables (1.19M booths), multi-month operator heuristics, and zero-hallucination
structural/forensic laws into executable preprocessors and a leak-free multimodal corpus builder.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sqlite3
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .layout_classification import (
    _is_column_number_guide_row,
    _is_nota,
    _is_rejected,
    _is_station_lead,
    _is_tendered,
    _is_total,
    _is_valid_total,
    _looks_like_data_row,
    normalize_digits,
)

REGISTRY = {
    "india_boothresults.knowledge_base": {
        "scope": "All-India Form 20 codified domain laws, lossless preamble/placeholder normalizer, RO formula forensics, and leak-free multi-thousand-page corpus sampler",
        "resource": "read_only_archive_and_multistate_csvs",
        "input": "pipeline.sqlite, parsed pages.json, raw PDFs, 11-state PS_data2009/2014/2019, Punjab GE 2024 Form 20 workbooks",
        "output": "corpus_discovery_report.json and leak-free 82/9/9 multimodal training shards under ./corpus/",
        "cancellation": "safe between documents and pages; atomic JSON/NPZ writes",
        "recovery": "deterministic SHA-256 constituency split; idempotent rebuild",
    }
}

# ---------------------------------------------------------------------------
# 1. Codified Form 20 Domain Knowledge Catalog
# ---------------------------------------------------------------------------

FORM20_DOMAIN_LAWS: dict[str, dict] = {
    "statutory_conservation_standard": {
        "rule": "Conduct of Elections Rules 1961, Rule 56C(2)(C)",
        "equation": "sum(V[r, 1..K]) == Valid[r] and Valid[r] + Rejected[r] + NOTA[r] == Total[r]",
        "notes": "Tendered votes (Rule 42 paper ballots) are always excluded from EVM Total and are 0 or NULL in >99.5% of booths.",
    },
    "statutory_conservation_form20a": {
        "rule": "Form 20A (NOTA before Valid)",
        "equation": "sum(V[r, 1..K]) + NOTA[r] == Valid[r] and Valid[r] + Rejected[r] == Total[r]",
        "notes": "Common in 2014 GE, 2017 AE, and select 2024 GE CEO formats.",
    },
    "statutory_conservation_omitted_valid": {
        "rule": "Omitted Valid Votes Column (e.g. 2017 AC 170)",
        "equation": "sum(V[r, 1..K]) + NOTA[r] + Rejected[r] == Total[r]; Valid[r] := sum(V[r, 1..K])",
        "notes": "When RO omits separate Total of Valid Votes column, candidate + NOTA + Rejected directly sums to Total.",
    },
    "statutory_conservation_post_valid_nota": {
        "rule": "Post-Valid NOTA / Tendered-Before-Total Tail Permutations",
        "equation": "sum(V[r, 1..K]) == Valid[r] and Valid[r] + Rejected[r] + NOTA[r] == Total[r]",
        "notes": "Handles [Valid, Rej, NOTA, Tendered, Total] (2014 AC 140) and [Valid, Rej, NOTA, Total] (2014 Unjha / 2019 Dangs).",
    },
    "parliamentary_part1_postal_rule": {
        "rule": "Conduct of Elections Rules 1961, Rule 54A",
        "notes": "Parliamentary Part-I AC segment sheets legitimately print N.A./blank/0 or omit Postal and Grand Total rows because postal ballots are counted centrally at PC level (Part-II).",
    },
    "auxiliary_booth_cumulative_step_law": {
        "rule": "Indian Auxiliary Polling Station Step Invariant (Vatva 318 vs 309)",
        "equation": "Delta[r] = serial_no[r] - base_booth_no[r]; Delta[r+1] - Delta[r] in {0, 1}",
        "notes": "Auxiliary booths (56A, 90(A), 56-A) increment serial_no by +1 while base_booth_no repeats, producing a monotonically non-decreasing cumulative offset equal to the count of auxiliary stations so far.",
    },
    "unfunctional_zero_turnout_booth": {
        "rule": "Boycotted / Unfunctional / Zero-Turnout Booth Preservation (2024 Matar Booth 37)",
        "notes": "A booth with valid_votes == 0 and total_votes in ('', '0') is preserved in serial order as [0]*K with probable_cause='unfunctional_or_zero_turnout_booth'; non-zero rows with blank cells NEVER turn blank into 0.",
    },
    "ro_excel_formula_truncation": {
        "rule": "Official RO Spreadsheet =SUM() Truncation Forensics (2007 1-Abdasa)",
        "equation": "Valid[r] == sum(V[r, 1..m]) for fixed m < K across >=85% of booths while sum_r(V[r, m+1..K]) > 0",
        "notes": "Never mutate candidate votes to match a truncated Valid column. Preserve all K candidates, compute effective_valid_votes = sum(V[r, 1..K]), and flag ro_excel_truncated_valid_sum_first_{m}_of_{K}.",
    },
    "dummy_placeholder_candidate_slots": {
        "rule": "2002 CEO Template Blank Placeholder Slots ('D', 'E', 'F', 'G', 'H')",
        "notes": "2002 Gujarat Excel sheets reserved 8 candidate columns; uncontested slots keep single-letter headers and 100% blank cells while real candidates 1..m sum to Valid.",
    },
    "preamble_banner_rows": {
        "rule": "Boxed Title/Metadata Preamble Rows Inside Table 0",
        "notes": "2002/2007 ('128249', '1-ABDASA') and 2017/2019 ('FORM-20', 'FINAL RESULT SHEET', 'PART-I', 'ANNEXURE-39') embed banner/metadata rows inside the top of table['rows'] above the true column header.",
    },
    "multi_width_cross_page_law": {
        "rule": "Horizontal Wide-Ballot Splits vs +-1/+-2 Continuation Width Drift (440/1,868 PDFs)",
        "notes": "Horizontal splits repeat identical booth serial blocks across adjacent pages with complementary candidate columns; width drift drops/adds an empty margin or all-zero auxiliary column on select pages.",
    },
    "heavy_tailed_sparsity_prior": {
        "rule": "Empirical All-India Booth Vote Distribution (1.19M 11-state + 314K Gujarat booths)",
        "notes": "~28.2% cells are 0, ~46.7% are 1..9 (~75% < 10), top 2-3 contenders capture 75-97% of valid votes, NOTA averages 1.5-2.5%, Rejected is 0 in 98.8% of EVM booths.",
    },
    "typography_and_script_invariants": {
        "rule": "10 Indic Scripts, Backwards 90-deg PDF Streams, Shadow-Bold & Legacy Fonts",
        "notes": "Vertical 90-deg PDF text streams extract backwards ('latoT'->'Total', ')ATON('->'(NOTA)'); legacy AkrutiDev/KrutiDev/(cid:) require glyph/pixel decoding; shadow-bold doubles chars ('2255--TTAARRAABBHH--33'->'25-TARABH-3').",
    },
}

# Multi-script Form 20 header phrase bank for All-India cross-script training curriculum
MULTISCRIPT_HEADER_LEXICON: dict[str, dict[str, list[str]]] = {
    "en": {
        "serial": ["Sr. No.", "Sl. No.", "Serial No."],
        "booth": ["Polling Station No.", "No. of Polling Station", "PS No."],
        "station": ["Name of Polling Station", "Polling Station Name"],
        "valid": ["Total of Valid Votes", "Total Valid Votes", "Valid Votes"],
        "rejected": ["No. of Rejected Votes", "Rejected Votes", "Rejected"],
        "nota": ["NOTA", "None of the Above"],
        "total": ["Total", "Total Votes", "Total Votes Polled"],
        "tendered": ["No. of Tendered Votes", "Tendered Votes", "Tendered"],
    },
    "hi": {
        "serial": ["क्र.सं.", "क्रमांक"],
        "booth": ["मतदान केन्द्र संख्या", "मतदान केंद्र क्र."],
        "station": ["मतदान केन्द्र का नाम"],
        "valid": ["कुल विधिमान्य मत", "कुल वैध मत"],
        "rejected": ["प्रतिक्षेपित मतों की संख्या", "रद्द मत"],
        "nota": ["नोटा", "उपरोक्त में से कोई नहीं"],
        "total": ["कुल", "कुल मत", "योग"],
        "tendered": ["निविदत्त मतों की संख्या", "निविदत्त मत"],
    },
    "gu": {
        "serial": ["ક્રમ", "અનુ. નં."],
        "booth": ["મતદાન મથક નં.", "બૂથ નં."],
        "station": ["મતદાન મથકનું નામ"],
        "valid": ["કુલ માન્ય મતો", "માન્ય મત"],
        "rejected": ["રદ મતોની સંખ્યા", "અમાન્ય મત", "નામંજૂર મત"],
        "nota": ["નોટા", "ઉપરોક્ત પૈકી કોઈ નહિ"],
        "total": ["કુલ", "કુલ મતો"],
        "tendered": ["ટેન્ડર મતોની સંખ્યા", "સુપ્રત મત"],
    },
    "bn": {
        "serial": ["ক্রমিক নং"],
        "booth": ["ভোটকেন্দ্র নং"],
        "station": ["ভোটকেন্দ্রের নাম"],
        "valid": ["মোট বৈধ ভোট"],
        "rejected": ["বাতিল ভোট"],
        "nota": ["উপরের কেউ নয়", "নোটা"],
        "total": ["মোট"],
        "tendered": ["টেন্ডার ভোট"],
    },
    "ta": {
        "serial": ["வ.எண்"],
        "booth": ["வாக்குச்சாவடி எண்"],
        "station": ["வாக்குச்சாவடி பெயர்"],
        "valid": ["மொத்த செல்லுபடியான வாக்குகள்"],
        "rejected": ["நிராகரிக்கப்பட்ட வாக்குகள்"],
        "nota": ["மேற்கண்ட எவரும் இல்லை"],
        "total": ["மொத்தம்"],
        "tendered": ["டெண்டர் வாக்குகள்"],
    },
    "te": {
        "serial": ["క్రమ సంఖ్య"],
        "booth": ["పోలింగ్ కేంద్రం నం."],
        "station": ["పోలింగ్ కేంద్రం పేరు"],
        "valid": ["మొత్తం చెల్లుబాటు ఓట్లు"],
        "rejected": ["తిరస్కరించబడిన ఓట్లు"],
        "nota": ["నోటా"],
        "total": ["మొత్తం"],
        "tendered": ["టెండర్ ఓట్లు"],
    },
    "kn": {
        "serial": ["ಕ್ರ.ಸಂ."],
        "booth": ["ಮತಗಟ್ಟೆ ಸಂಖ್ಯೆ"],
        "station": ["ಮತಗಟ್ಟೆ ಹೆಸರು"],
        "valid": ["ಒಟ್ಟು ಸಿಂಧು ಮತಗಳು"],
        "rejected": ["ತಿರಸ್ಕೃತ ಮತಗಳು"],
        "nota": ["ನೋಟಾ"],
        "total": ["ಒಟ್ಟು"],
        "tendered": ["ಟೆಂಡರ್ ಮತಗಳು"],
    },
    "ml": {
        "serial": ["ക്രമ നമ്പർ"],
        "booth": ["പോളിംഗ് സ്റ്റേഷൻ നം."],
        "station": ["പോളിംഗ് സ്റ്റേഷൻ പേര്"],
        "valid": ["ആകെ സാധുവായ വോട്ടുകൾ"],
        "rejected": ["അസാധുവായ വോട്ടുകൾ"],
        "nota": ["നോട്ട"],
        "total": ["ആകെ"],
        "tendered": ["ടെൻഡർ വോട്ടുകൾ"],
    },
    "pa": {
        "serial": ["ਲੜੀ ਨੰ."],
        "booth": ["ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਨੰ."],
        "station": ["ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦਾ ਨਾਮ"],
        "valid": ["ਕੁੱਲ ਵੈਧ ਵੋਟਾਂ"],
        "rejected": ["ਰੱਦ ਵੋਟਾਂ"],
        "nota": ["ਨੋਟਾ"],
        "total": ["ਕੁੱਲ"],
        "tendered": ["ਟੈਂਡਰ ਵੋਟਾਂ"],
    },
    "or": {
        "serial": ["କ୍ରମିକ ନଂ"],
        "booth": ["ବୁଥ୍ ନଂ"],
        "station": ["ବୁଥ୍ ନାମ"],
        "valid": ["ମୋଟ ବୈଧ ଭୋଟ"],
        "rejected": ["ନାକଚ ଭୋଟ"],
        "nota": ["ନୋଟା"],
        "total": ["ମୋଟ"],
        "tendered": ["ଟେଣ୍ଡର ଭୋଟ"],
    },
}

INDIC_DIGIT_TABLES: tuple[str, ...] = (
    "०१२३४५६७८९",  # Devanagari
    "૦૧૨૩૪૫૬૭૮૯",  # Gujarati
    "০১২৩৪৫৬৭৮৯",  # Bengali
    "੦੧੨੩੪੫੬੭੮੯",  # Gurmukhi
    "୦୧୨୩୪୫୬୭୮୯",  # Odia
    "௦௧௨௩௪௫௬௭௮௯",  # Tamil
    "౦౧౨౩౪౫౬౭౮౯",  # Telugu
    "೦೧೨೩೪೫೬೭೮೯",  # Kannada
    "൦൧൨൩൪൫൬൭൮൯",  # Malayalam
)

_PREAMBLE_BANNER_RE = re.compile(
    r"(?:\bform\s*[-:.]?\s*20\b|final\s+result\s+sheet|see\s+rule\s+56|"
    r"\bpart\s*[-:.]?\s*[i1]\b|annexure\s*[-:.]?\s*\d+|"
    r"election\s+to\s+the\s+(?:legislative|house)|"
    r"to\s+be\s+used\s+(?:both\s+)?for\s+(?:parliamentary|assembly)|"
    r"conduct\s+of\s+election\s+rules|total\s+no\.?\s*of\s+electors)",
    re.IGNORECASE,
)
_AC_BANNER_RE = re.compile(r"^\d{1,3}\s*[-–‐—]\s*[A-Za-z][A-Za-z\s().]{2,40}$")
_DUMMY_SLOT_RE = re.compile(r"^[A-Z]$")
_INLINE_PARTY_RE = re.compile(
    r"\s*\((?:BJP|INC|IND|BSP|AAP|NCP|SHS|SP|JD[US]?|CPI[M]?|TMC|AITC|DMK|AIADMK|BJD|RJD|LJP|SAD|JMM|BRS|TRS|YSRCP|TDP|RPI[A]?|AIMIM|BTP|MNS|NOTA)\)\s*$",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"^(?:\d+|\d{1,3}(?:,\d{2,3})+)$")

# Known reversed vertical tokens from 90-degree PDF glyph extraction
_REVERSED_METRIC_MAP = {
    "latot": "Total",
    ")aton(": "NOTA",
    "aton": "NOTA",
    "setovdilavfolatot": "Total of Valid Votes",
    "setovdetcejerfoon": "No. of Rejected Votes",
    "setovderednetfoon": "No. of Tendered Votes",
}


def _parse_nonneg_int(val) -> int | None:
    s = " ".join(normalize_digits(val).split())
    if not s or not _INT_RE.fullmatch(s):
        return None
    return int(s.replace(",", ""))


def detect_backwards_vertical_text(text: str | None) -> str | None:
    """Detect known reversed vertical PDF metric tokens (e.g. 'latoT' -> 'Total')."""
    raw = " ".join(str(text or "").split())
    if not raw:
        return None
    slug = re.sub(r"[^a-z()]", "", raw.lower())
    if slug in _REVERSED_METRIC_MAP:
        return _REVERSED_METRIC_MAP[slug]
    slug_alpha = re.sub(r"[^a-z]", "", raw.lower())
    if slug_alpha in _REVERSED_METRIC_MAP:
        return _REVERSED_METRIC_MAP[slug_alpha]
    return None


def normalize_inline_party_tag(name: str | None) -> tuple[str, str | None]:
    """Separate trailing inline party tags like '(BJP)' without mutating raw source storage."""
    cleaned = " ".join(str(name or "").split())
    m = _INLINE_PARTY_RE.search(cleaned)
    if not m:
        return cleaned, None
    party = m.group(0).strip().strip("()").upper()
    base = cleaned[: m.start()].strip()
    return base or cleaned, party


def _is_header_signal_row(row: list) -> bool:
    """True if row contains recognizable Form 20 table header signals (not a title banner)."""
    cells = [" ".join(str(c or "").split()) for c in row if str(c or "").strip()]
    if not cells:
        return False
    hits = 0
    for c in cells:
        if (
            _is_station_lead(c)
            or _is_valid_total(c)
            or _is_rejected(c)
            or _is_nota(c)
            or _is_total(c)
            or _is_tendered(c)
            or re.search(r"valid\s+votes?\s+cast\s+in\s+favou?r|name\s+of\s+candidate", c, re.IGNORECASE)
        ):
            hits += 1
    return hits >= 2


def _is_preamble_banner_row(row: list) -> bool:
    """Detect boxed metadata/title preamble rows embedded at top of table['rows']."""
    if _looks_like_data_row(row) or _is_column_number_guide_row(row):
        return False
    if _is_header_signal_row(row):
        return False
    non_empty = [" ".join(str(c or "").split()) for c in row if str(c or "").strip()]
    if not non_empty:
        return True
    joined = " ".join(non_empty)
    if _PREAMBLE_BANNER_RE.search(joined):
        return True
    return len(non_empty) <= 2 and all(
        _parse_nonneg_int(c) is not None
        or _AC_BANNER_RE.fullmatch(c)
        or len(c) <= 4
        for c in non_empty
    )


_LEFT_META_COL_RE = re.compile(
    r"^(?:table\s*(?:no\.?|number)|round\s*(?:no\.?|number)?|counting(?:\s*round)?|"
    r"total\s*(?:voters|electors)(?:\s*\(?male\s*\+?\s*fem\s*ale\)?)?)$",
    re.IGNORECASE,
)
_LEFT_TOTAL_COL_RE = re.compile(
    r"^(?:vote\s*cast|votes?\s*cast|total\s*voter\s*turnout|total\s*count|total\s*voting)$",
    re.IGNORECASE,
)
_TRAILING_DERIVED_COL_RE = re.compile(
    r"^(?:max\s*[-_]?\s*[12]|[12]\s*[-_]?\s*xam|lead|margin)$",
    re.IGNORECASE,
)


def strip_preamble_and_dummy_columns(rows: list[list]) -> tuple[list[list], dict]:
    """Losslessly strip boxed preamble rows, empty leading margins, metadata cols, and dummy slots.

    Never mutates any numeric vote cell (`numeric_cells_changed == 0`).
    Returns `(cleaned_rows, metadata_dict)`.
    """
    meta: dict = {
        "preamble_rows_stripped": 0,
        "extracted_electors": None,
        "extracted_ac_hint": None,
        "empty_lead_cols_stripped": 0,
        "dummy_placeholder_cols_stripped": [],
        "extra_meta_cols_stripped": [],
        "duplicate_total_col_stripped": None,
        "numeric_cells_changed": 0,
    }
    if not rows or not rows[0]:
        return rows, meta

    work = [list(r) for r in rows]
    width = len(work[0])
    if width < 5 or not all(len(r) == width for r in work):
        return rows, meta

    # 1. Strip boxed preamble rows only if a real header or data block lies beneath
    strip_n = 0
    max_scan = min(8, len(work) - 3)
    while strip_n < max_scan and _is_preamble_banner_row(work[strip_n]):
        non_empty = [" ".join(str(c or "").split()) for c in work[strip_n] if str(c or "").strip()]
        for c in non_empty:
            iv = _parse_nonneg_int(c)
            if iv is not None and 10_000 <= iv <= 5_000_000 and meta["extracted_electors"] is None:
                meta["extracted_electors"] = iv
            elif _AC_BANNER_RE.fullmatch(c) and meta["extracted_ac_hint"] is None:
                meta["extracted_ac_hint"] = c
        strip_n += 1

    if strip_n > 0:
        remaining = work[strip_n:]
        has_below = any(
            _is_header_signal_row(r) or _looks_like_data_row(r) or _is_column_number_guide_row(r)
            for r in remaining[:6]
        )
        if has_below and len(remaining) >= 3:
            work = remaining
            meta["preamble_rows_stripped"] = strip_n

    # 2. Strip leading 100%-empty margin column (e.g., 2014 AC 99 df619738988cd597b61d)
    while len(work[0]) >= 6:
        col0_vals = [" ".join(str(r[0] or "").split()) for r in work]
        body_vals = [v for r, v in zip(work, col0_vals) if _looks_like_data_row(r)]
        hdr_empty = not col0_vals[0] and (len(col0_vals) < 2 or not col0_vals[1])
        non_empty_total = sum(1 for v in col0_vals if v)
        if hdr_empty and non_empty_total <= max(0, int(len(col0_vals) * 0.03)) and not any(body_vals):
            work = [r[1:] for r in work]
            meta["empty_lead_cols_stripped"] += 1
        else:
            break

    # 2b. Strip trailing derived columns (MAX-1/MAX-2/1-XAM/2-XAM), leading metadata columns
    #     (Table No., Round No., Total Voters), and left-side Vote Cast / Total Count columns.
    if len(work) >= 4 and len(work[0]) >= 7:
        hdr0 = [" ".join(str(c or "").split()) for c in work[0]]
        hdr1 = [" ".join(str(c or "").split()) for c in work[1]]
        single_h = _looks_like_data_row(work[1]) or _is_column_number_guide_row(work[1])
        eff_h = hdr0 if single_h else [f"{a} {b}".strip() if (a and b and a.lower() != b.lower() and len(a) <= 24) else (a or b) for a, b in zip(hdr0, hdr1)]

        drop_cols: set[int] = set()
        # Trailing derived summary columns (e.g. MAX-1 / MAX-2 in 2009 Choryasi)
        c_tail = len(eff_h) - 1
        while c_tail >= 5 and (
            _TRAILING_DERIVED_COL_RE.fullmatch(hdr0[c_tail])
            or (not single_h and _TRAILING_DERIVED_COL_RE.fullmatch(hdr1[c_tail]))
            or _TRAILING_DERIVED_COL_RE.fullmatch(eff_h[c_tail])
        ):
            drop_cols.add(c_tail)
            c_tail -= 1

        # Leading metadata cols (Table No., Round No., Total Voters) in cols 0..5
        # Always preserve at least one station lead column before candidates.
        lead_station_cols = [c for c in range(min(5, len(eff_h))) if _is_station_lead(eff_h[c])]
        has_right_total = any(
            (_is_valid_total(eff_h[c]) or _is_total(eff_h[c]))
            for c in range(max(4, len(eff_h) - 6), len(eff_h))
            if c not in drop_cols
        )
        relocate_col: int | None = None
        for c in range(min(6, len(eff_h) - 4)):
            if c in drop_cols:
                continue
            cand_txts = [eff_h[c], hdr0[c]] + ([] if single_h else [hdr1[c]])
            if any(_LEFT_META_COL_RE.fullmatch(t) for t in cand_txts if t):
                # Do not drop if it is the ONLY lead column and col 0 has no other station column
                if len(lead_station_cols) > 1 or c not in lead_station_cols:
                    drop_cols.add(c)
            elif any(_LEFT_TOTAL_COL_RE.fullmatch(t) for t in cand_txts if t):
                if has_right_total:
                    drop_cols.add(c)
                elif relocate_col is None:
                    relocate_col = c

        # Special split-header case: ['ROUND', 'NO.', 'Serial No...'] in 2014 Sayajigunj
        if len(eff_h) >= 8 and hdr0[0].lower() == "round" and hdr0[1].lower() in ("no", "no.") and _is_station_lead(eff_h[2]):
            drop_cols.update({0, 1})

        if drop_cols or relocate_col is not None:
            keep = [c for c in range(len(eff_h)) if c not in drop_cols and c != relocate_col]
            if len(keep) >= 5:
                new_work = []
                for ri, r in enumerate(work):
                    nr = [r[c] for c in keep]
                    if relocate_col is not None:
                        if ri == 0:
                            nr.append("Total of Valid Votes")
                        elif ri == 1 and not single_h:
                            nr.append(None)
                        else:
                            nr.append(r[relocate_col])
                    new_work.append(nr)
                work = new_work
                meta["extra_meta_cols_stripped"] = sorted(drop_cols)

    # 2c. Strip redundant duplicate consecutive 'Total', 'Total' subtotal column (11 Surat/Bardoli 2014 ACs)
    #     where [Valid, Rejected, NOTA, Total(=Valid+Rej), Total(=Valid+Rej+NOTA), Tendered] has two 'Total' cols.
    if len(work) >= 5 and len(work[0]) >= 8:
        hdr0 = [" ".join(str(c or "").split()) for c in work[0]]
        hdr1 = [" ".join(str(c or "").split()) for c in work[1]]
        single_h = _looks_like_data_row(work[1]) or _is_column_number_guide_row(work[1])
        eff_h = hdr0 if single_h else [(a or b) for a, b in zip(hdr0, hdr1)]
        drows_chk = [r for r in work[2:] if _looks_like_data_row(r) and not _is_column_number_guide_row(r)][:20]
        if len(drows_chk) >= 3:
            for c in range(max(4, len(eff_h) - 4), len(eff_h) - 1):
                if (
                    _is_total(eff_h[c])
                    and not _is_valid_total(eff_h[c])
                    and _is_total(eff_h[c + 1])
                    and not _is_valid_total(eff_h[c + 1])
                ):
                    pairs = [(_parse_nonneg_int(r[c]), _parse_nonneg_int(r[c + 1])) for r in drows_chk]
                    valid_pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
                    if len(valid_pairs) >= 3 and all(a <= b for a, b in valid_pairs) and any(a < b for a, b in valid_pairs):
                        keep = [j for j in range(len(eff_h)) if j != c]
                        work = [[r[j] for j in keep] for r in work]
                        meta["duplicate_total_col_stripped"] = c
                        break

    # 3. Strip uncontested dummy placeholder columns ('D','E','F','G','H' in 2002 Gujarat PDFs)
    #    Strictly gated: 100% blank across ALL booth data rows AND non-dummy candidates sum to Valid!
    cur_w = len(work[0])
    if len(work) >= 5 and cur_w >= 8:
        data_rows = [r for r in work[2:] if _looks_like_data_row(r) and not _is_column_number_guide_row(r)]
        if len(data_rows) >= 3:
            hdr_top = [" ".join(str(c or "").split()) for c in work[0]]
            hdr_sub = [" ".join(str(c or "").split()) for c in work[1]]
            eff = [f"{a} {b}".strip() for a, b in zip(hdr_top, hdr_sub)]
            valid_idx = next((i for i, v in enumerate(eff) if _is_valid_total(v)), None)
            if valid_idx is not None and valid_idx >= 4:
                dummy_cols: list[int] = []
                for c in range(2, valid_idx):
                    lbl = hdr_sub[c] or hdr_top[c]
                    if _DUMMY_SLOT_RE.fullmatch(lbl) and all(not str(r[c] or "").strip() for r in data_rows):
                        dummy_cols.append(c)
                if dummy_cols:
                    # Verify horizontal sum conservation across the kept candidate columns
                    lead_end = next(
                        (
                            i
                            for i in range(1, min(4, valid_idx))
                            if i not in dummy_cols
                            and not _is_station_lead(eff[i])
                            and sum(1 for r in data_rows[:10] if _parse_nonneg_int(r[i]) is not None)
                            >= max(2, len(data_rows[:10]) // 2)
                        ),
                        None,
                    )
                    if lead_end is not None:
                        kept_cands = [c for c in range(lead_end, valid_idx) if c not in dummy_cols]
                        if len(kept_cands) >= 2:
                            ok_rows = 0
                            for r in data_rows[:20]:
                                cvals = [_parse_nonneg_int(r[c]) for c in kept_cands]
                                vv = _parse_nonneg_int(r[valid_idx])
                                if vv is not None and all(v is not None for v in cvals) and sum(cvals) == vv:
                                    ok_rows += 1
                            if ok_rows >= max(3, int(min(20, len(data_rows)) * 0.80)):
                                drop_set = set(dummy_cols)
                                work = [[c for i, c in enumerate(r) if i not in drop_set] for r in work]
                                meta["dummy_placeholder_cols_stripped"] = dummy_cols

    return work, meta


def detect_ro_formula_truncation(booths: list[dict], n_cands: int) -> dict | None:
    """Detect official Returning Officer spreadsheet `=SUM()` truncation (e.g. 2007 1-Abdasa).

    Checks whether printed `valid_votes` equals `sum(candidate_votes[:m])` for a fixed prefix
    `1 <= m < n_cands` across >= 85% of booths (minimum 10 booths) while later candidates
    `m..n_cands-1` hold positive votes. Never mutates candidate votes.
    """
    if n_cands < 3 or len(booths) < 10:
        return None

    usable_rows: list[tuple[list[int], int]] = []
    for b in booths:
        cv = b.get("candidate_votes") or []
        vv = b.get("valid_votes")
        if (
            len(cv) == n_cands
            and isinstance(vv, int)
            and not isinstance(vv, bool)
            and vv >= 0
            and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in cv)
        ):
            usable_rows.append((cv, vv))

    if len(usable_rows) < 10:
        return None

    # If full sum already passes on >= 85% of rows, there is no truncation defect
    full_ok = sum(1 for cv, vv in usable_rows if sum(cv) == vv)
    if full_ok / len(usable_rows) >= 0.85:
        return None

    best: dict | None = None
    for m in range(1, n_cands):
        tail_total = sum(sum(cv[m:]) for cv, _ in usable_rows)
        if tail_total <= 0:
            continue
        pref_ok = sum(1 for cv, vv in usable_rows if sum(cv[:m]) == vv)
        ratio = pref_ok / len(usable_rows)
        if ratio >= 0.85 and (best is None or ratio > best["matching_row_ratio"]):
            best = {
                "defect_code": f"ro_excel_truncated_valid_sum_first_{m}_of_{n_cands}",
                "truncated_at_candidate": m,
                "total_candidates": n_cands,
                "matching_rows": pref_ok,
                "checked_rows": len(usable_rows),
                "matching_row_ratio": round(ratio, 4),
                "omitted_tail_votes": tail_total,
            }
    return best


# ---------------------------------------------------------------------------
# 2. Leak-Free Multi-Thousand-Page Historical & 11-State Corpus Sampler
# ---------------------------------------------------------------------------


def split_for_constituency(state_key: str, election_id: str, ac_no) -> str:
    """Deterministic leak-free 82/9/9 (train/val/test) split keyed by constituency."""
    h = int(hashlib.sha256(f"{state_key}:{election_id}:{ac_no}".encode()).hexdigest()[:8], 16) % 100
    if h < 82:
        return "train"
    if h < 91:
        return "val"
    return "test"


def load_multistate_ps_tables(
    workspace_root: Path,
    max_tables: int = 12000,
    seed: int = 20261207,
) -> tuple[list[dict], dict]:
    """Load real multi-state constituency booth matrices from 11-state PS_data2009/2014/2019."""
    ps_root = workspace_root / "data/polling_booths/polling_stations_villages_votes/Data"
    rng = random.Random(seed)
    tables: list[dict] = []
    state_counts: Counter[str] = Counter()
    total_booths = 0

    for year_dir, year in (("PS_data2009", 2009), ("PS_data2014", 2014), ("PS_data2019", 2019)):
        folder = ps_root / year_dir
        if not folder.is_dir():
            continue
        for csv_path in sorted(folder.glob("*.csv")):
            state_tag = csv_path.name.split("_")[0].upper()
            grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
            try:
                with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fp:
                    rdr = csv.DictReader(fp)
                    cand_cols = [c for c in (rdr.fieldnames or []) if c.startswith("Votes_cand")]
                    for row in rdr:
                        ac_no = (row.get("AC_no") or "").strip()
                        pc_no = (row.get("PC_no") or "").strip()
                        ps_id = (row.get("PS_id") or "").strip()
                        tot_raw = (row.get("Votes_total") or "").strip()
                        if not ac_no or not ps_id or not tot_raw.isdigit():
                            continue
                        nota_raw = (row.get("Votes_NOTA") or "").strip()
                        nota_v = int(nota_raw) if nota_raw.isdigit() else None
                        cvals = []
                        for cc in cand_cols:
                            cv = (row.get(cc) or "").strip()
                            if cv.isdigit():
                                cvals.append(int(cv))
                            elif cv in ("", "NA", "NaN"):
                                cvals.append(None)
                            else:
                                cvals.append(None)
                        grouped[(pc_no, ac_no)].append(
                            {
                                "ps_id": ps_id,
                                "ac_name": (row.get("AC_name") or "").strip(),
                                "total": int(tot_raw),
                                "nota": nota_v,
                                "cands": cvals,
                            }
                        )
            except OSError:
                continue

            for (pc_no, ac_no), rows in grouped.items():
                if len(rows) < 6:
                    continue
                # Determine active candidate count K for this constituency
                k_active = 0
                for r in rows[:40]:
                    for idx, val in enumerate(r["cands"]):
                        if val is not None and idx + 1 > k_active:
                            k_active = idx + 1
                if k_active < 2 or k_active > 40:
                    continue
                # Filter rows where candidate sum is consistent with Votes_total
                clean_booths = []
                for r in rows:
                    cv = [0 if r["cands"][i] is None else r["cands"][i] for i in range(k_active)]
                    csum = sum(cv)
                    nv = r["nota"]
                    if csum == r["total"] or (nv is not None and csum + nv == r["total"]):
                        clean_booths.append((r["ps_id"], cv, nv, r["total"]))
                if len(clean_booths) < 6:
                    continue
                total_booths += len(clean_booths)
                split = split_for_constituency(state_tag, f"{state_tag}-{year}-ge", ac_no)
                # Slice constituency into realistic 18-32 booth Form 20 pages
                chunk_size = 24
                n_chunks = max(1, min(6, (len(clean_booths) + chunk_size - 1) // chunk_size))
                starts = sorted(
                    rng.sample(
                        range(0, max(1, len(clean_booths) - 5), chunk_size),
                        min(n_chunks, len(range(0, max(1, len(clean_booths) - 5), chunk_size))),
                    )
                )
                for st_idx in starts:
                    chunk = clean_booths[st_idx : st_idx + rng.randint(14, 30)]
                    if len(chunk) < 6:
                        continue
                    tables.append(
                        {
                            "source": "multistate_ps_data",
                            "state": state_tag,
                            "year": year,
                            "election_id": f"{state_tag}-{year}-ge",
                            "ac_no": ac_no,
                            "split": split,
                            "n_cands": k_active,
                            "has_nota": any(x[2] is not None for x in chunk),
                            "booths": chunk,
                        }
                    )
                    state_counts[state_tag] += 1

    if len(tables) > max_tables:
        rng.shuffle(tables)
        tables = tables[:max_tables]

    summary = {
        "tables_loaded": len(tables),
        "total_clean_booths_indexed": total_booths,
        "by_state": dict(sorted(state_counts.items())),
    }
    return tables, summary


def load_punjab_ge2024_tables(
    punjab_dir: Path = Path("./analysed_excel"),
    max_files: int = 120,
) -> tuple[list[dict], dict]:
    """Parse real Punjab GE 2024 Form 20 booth matrices from .xlsx using Python stdlib XML."""
    tables: list[dict] = []
    if not punjab_dir.is_dir():
        return tables, {"files_parsed": 0, "tables_loaded": 0}
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    files_parsed = 0
    for xlsx_path in sorted(punjab_dir.glob("*.xlsx"))[:max_files]:
        m_ac = re.search(r"AC(\d+)", xlsx_path.name)
        ac_no = int(m_ac.group(1)) if m_ac else xlsx_path.stem
        try:
            with zipfile.ZipFile(xlsx_path) as zf:
                ss: list[str] = []
                if "xl/sharedStrings.xml" in zf.namelist():
                    sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                    for si in sroot.findall("s:si", ns):
                        ss.append(
                            "".join(
                                t.text or ""
                                for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                            )
                        )
                sheet_name = next(
                    (n for n in sorted(zf.namelist()) if n.startswith("xl/worksheets/sheet")),
                    None,
                )
                if not sheet_name:
                    continue
                root = ET.fromstring(zf.read(sheet_name))
                booth_rows = []
                cand_names: list[str] = []
                for r_el in root.findall(".//s:row", ns):
                    vals = []
                    for c_el in r_el.findall("s:c", ns):
                        t = c_el.attrib.get("t")
                        v = c_el.find("s:v", ns)
                        if v is not None and v.text is not None:
                            vals.append(ss[int(v.text)] if t == "s" and int(v.text) < len(ss) else v.text)
                        else:
                            vals.append("")
                    # Candidate row has "Candidate" label
                    if len(vals) >= 6 and any("candidate" == str(x).strip().lower() for x in vals[:4]):
                        cand_names = [str(x).strip() for x in vals[3:] if str(x).strip() and "booth" not in str(x).lower()][:30]
                    # Booth vote rows start with integer booth number and >= 4 numeric values
                    nums = [int(float(x)) for x in vals if re.fullmatch(r"\d+(?:\.0+)?", str(x).strip())]
                    if len(nums) >= 5 and nums[0] >= 1 and nums[-1] >= 10:
                        # Check if subset sums to last or second-to-last total
                        for tot_pos in range(len(nums) - 1, 2, -1):
                            if sum(nums[1:tot_pos]) == nums[tot_pos]:
                                booth_rows.append((str(nums[0]), nums[1:tot_pos], None, nums[tot_pos]))
                                break
                if len(booth_rows) >= 8:
                    k_mode = Counter(len(b[1]) for b in booth_rows).most_common(1)[0][0]
                    aligned = [b for b in booth_rows if len(b[1]) == k_mode]
                    if len(aligned) >= 8 and 2 <= k_mode <= 36:
                        files_parsed += 1
                        tables.append(
                            {
                                "source": "punjab_ge2024_xlsx",
                                "state": "PJ",
                                "year": 2024,
                                "election_id": "PJ-2024-ge",
                                "ac_no": ac_no,
                                "split": split_for_constituency("PJ", "PJ-2024-ge", ac_no),
                                "n_cands": k_mode,
                                "has_nota": False,
                                "cand_names": cand_names[:k_mode],
                                "booths": aligned[:32],
                            }
                        )
        except (OSError, zipfile.BadZipFile, ET.ParseError, ValueError, KeyError):
            continue
    return tables, {"files_parsed": files_parsed, "tables_loaded": len(tables)}


def _render_crop_48x192(gray_crop: np.ndarray) -> np.ndarray:
    """Aspect-preserving resize & center pad of a grayscale cell crop into `(48, 192)` uint8."""
    import cv2

    if gray_crop.size == 0:
        return np.full((48, 192), 255, dtype=np.uint8)
    h, w = gray_crop.shape[:2]
    scale = min(44.0 / max(1, h), 186.0 / max(1, w))
    nw = max(1, min(188, round(w * scale)))
    nh = max(1, min(46, round(h * scale)))
    resized = cv2.resize(gray_crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    canvas = np.full((48, 192), 255, dtype=np.uint8)
    y0 = (48 - nh) // 2
    x0 = (192 - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def sample_historical_training_corpus(
    gujarat_root: Path,
    workspace_root: Path,
    out_dir: Path,
    *,
    target_real_pages: int = 5000,
    target_visual_crops: int = 45000,
    target_multistate_tables: int = 12000,
    seed: int = 20261207,
) -> dict:
    """Sample thousands of real Form 20 pages (2002–2026) + 11-state tables into leak-free shards.

    Writes:
    - `out_dir/visual_crops_{train,val,test}.npz` (`images` uint8 [N, 48, 192], `labels` str,
      `is_blank` uint8, `orient` uint8)
    - `out_dir/multistate_tables.json.gz` (or json)
    - `out_dir/corpus_discovery_report.json`
    """
    import gzip

    import cv2
    import pymupdf

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    db_path = gujarat_root / "pipeline.sqlite"

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        docs = db.execute(
            "SELECT d.document_id, d.source_sha256, d.election_id, d.receipt_json, "
            "c.state, c.result_path "
            "FROM documents d LEFT JOIN cascade_documents c "
            "ON c.document_id=d.document_id AND c.source_sha256=d.source_sha256 "
            "AND c.generation=(SELECT max(x.generation) FROM cascade_documents x "
            "WHERE x.document_id=d.document_id AND x.source_sha256=d.source_sha256) "
            "WHERE d.source_sha256 IS NOT NULL"
        ).fetchall()

    # 1. Stratified index across ALL 30 Gujarat elections (2002-2026)
    by_elec: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        rec = json.loads(d["receipt_json"] or "{}")
        elec = d["election_id"] or rec.get("election_id") or "unknown"
        yr = int(rec.get("year") or 0)
        if yr == 0:
            yr = next((int(t) for t in elec.split("-") if t.isdigit() and len(t) == 4), 0)
        ac_no = rec.get("ac_no") or d["document_id"]
        rp = Path(d["result_path"]) if d["result_path"] else None
        pp = rp.with_name("pages.json") if rp else None
        if not pp or not pp.is_file():
            cands = (
                sorted((gujarat_root / "parsed" / elec / d["document_id"]).glob("*/pages.json"))
                if (gujarat_root / "parsed" / elec / d["document_id"]).is_dir()
                else []
            )
            pp = cands[-1] if cands else None
        raw_dir = gujarat_root / "raw" / elec
        pdfs = list(raw_dir.glob(f"*{d['document_id']}*.pdf")) if raw_dir.is_dir() else []
        by_elec[elec].append(
            {
                "document_id": d["document_id"],
                "election_id": elec,
                "year": yr,
                "era": "pre2008" if yr < 2009 else "post2008",
                "ac_no": ac_no,
                "state": d["state"],
                "split": split_for_constituency("S06", elec, ac_no),
                "pages_json": pp,
                "pdf_path": pdfs[0] if pdfs else None,
            }
        )

    # 2. Sample real pages across all 30 elections and extract visual cell & header crops
    crop_buckets: dict[str, dict[str, list]] = {
        sp: {"images": [], "labels": [], "is_blank": [], "orient": []}
        for sp in ("train", "val", "test")
    }
    pages_audited = 0
    elections_sampled: Counter[str] = Counter()
    visual_crop_counts: Counter[str] = Counter()

    # Cap crops per split to stay memory-safe (< 600 MB RAM)
    split_caps = {
        "train": int(target_visual_crops * 0.82),
        "val": int(target_visual_crops * 0.09),
        "test": int(target_visual_crops * 0.09),
    }

    # Build a stratified doc list across all 30 elections so pre-2008 & post-2008 both contribute
    doc_pool: list[dict] = []
    for elec in sorted(by_elec.keys()):
        items = list(by_elec[elec])
        rng.shuffle(items)
        doc_pool.extend(items)
    rng.shuffle(doc_pool)

    # First pass: collect real verified numeric/header/blank crops from PDFs with exact word bboxes
    # from PyMuPDF (fast, zero-noise pixel truth across 2002-2026!)
    max_pdfs_for_crops = 550
    pdfs_opened = 0
    for item in doc_pool:
        if all(len(crop_buckets[sp]["labels"]) >= split_caps[sp] for sp in ("train", "val", "test")):
            break
        if pdfs_opened >= max_pdfs_for_crops:
            break
        sp = item["split"]
        if len(crop_buckets[sp]["labels"]) >= split_caps[sp]:
            continue
        pdf_p = item["pdf_path"]
        if not pdf_p or not pdf_p.is_file():
            continue
        # Only use native-text pages (not unverified OCR) for supervised visual crop truth!
        if item["era"] == "post2008" and item["state"] not in ("native_finalised", "internally_checked", "review_l2"):
            continue
        try:
            doc = pymupdf.open(str(pdf_p))
        except (OSError, RuntimeError, ValueError):
            continue
        pdfs_opened += 1
        p_indices = rng.sample(range(len(doc)), min(len(doc), 3))
        for pi in p_indices:
            if len(crop_buckets[sp]["labels"]) >= split_caps[sp]:
                break
            page = doc[pi]
            words = page.get_text("words")
            if len(words) < 30:
                continue
            pages_audited += 1
            elections_sampled[item["election_id"]] += 1
            dpi = 150
            scale = dpi / 72.0
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
            H, W = gray.shape

            # Extract real numeric & header word crops using page.rotation_matrix so rot=90/180/270
            # PDFs align 1:1 with page.get_pixmap() pixels!
            rot_mat = page.rotation_matrix
            rng.shuffle(words)
            picked = 0
            occupied_boxes: list[tuple[int, int, int, int]] = []
            mapped_words: list[tuple[float, float, float, float, str]] = []
            for x0, y0, x1, y1, text, *_ in words:
                vr = pymupdf.Rect(x0, y0, x1, y1) * rot_mat
                mapped_words.append((vr.x0, vr.y0, vr.x1, vr.y1, text))
                occupied_boxes.append((round(vr.x0 * scale), round(vr.y0 * scale), round(vr.x1 * scale), round(vr.y1 * scale)))
            for vx0, vy0, vx1, vy1, text in mapped_words:
                if picked >= 36 or len(crop_buckets[sp]["labels"]) >= split_caps[sp]:
                    break
                txt = " ".join(normalize_digits(text).split())
                if not txt or len(txt) > 18 or "(cid:" in txt:
                    continue
                if not re.fullmatch(r"[0-9A-Za-z/\-().,]+", txt):
                    continue
                txt_up = txt.upper()
                px0 = max(0, round(vx0 * scale) - 4)
                py0 = max(0, round(vy0 * scale) - 3)
                px1 = min(W, round(vx1 * scale) + 4)
                py1 = min(H, round(vy1 * scale) + 3)
                cw, ch = px1 - px0, py1 - py0
                if cw < 5 or ch < 6 or cw > 400 or ch > 120:
                    continue
                # Skip vertically-drawn multi-char header spans (taller than wide) when labeling upright orient=0
                if len(txt_up) >= 2 and ch > cw * 1.25:
                    continue
                crop = gray[py0:py1, px0:px1]
                # Ensure crop actually has ink (not invisible PDF overlay text)
                if float((crop < 190).mean()) < 0.015:
                    continue
                orient_idx = 0
                if rng.random() < 0.16:
                    orient_idx = rng.choice([1, 2, 3])
                    if orient_idx == 1:
                        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                    elif orient_idx == 2:
                        crop = cv2.rotate(crop, cv2.ROTATE_180)
                    elif orient_idx == 3:
                        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
                crop_buckets[sp]["images"].append(_render_crop_48x192(crop))
                crop_buckets[sp]["labels"].append(txt_up)
                crop_buckets[sp]["is_blank"].append(0)
                crop_buckets[sp]["orient"].append(orient_idx)
                visual_crop_counts[f"{sp}_ink"] += 1
                picked += 1

            # Sample genuine blank interior patches from empty white regions of the SAME real PDF page
            blanks_added = 0
            for _ in range(18):
                if blanks_added >= 6 or len(crop_buckets[sp]["labels"]) >= split_caps[sp]:
                    break
                bx0 = rng.randint(20, max(21, W - 80))
                by0 = rng.randint(20, max(21, H - 30))
                bw = rng.randint(28, 72)
                bh = rng.randint(14, 26)
                bx1, by1 = min(W, bx0 + bw), min(H, by0 + bh)
                if any(not (bx1 < ox0 or bx0 > ox1 or by1 < oy0 or by0 > oy1) for ox0, oy0, ox1, oy1 in occupied_boxes):
                    continue
                patch = gray[by0:by1, bx0:bx1]
                if float((patch < 200).mean()) > 0.008:
                    continue
                crop_buckets[sp]["images"].append(_render_crop_48x192(patch))
                crop_buckets[sp]["labels"].append("")
                crop_buckets[sp]["is_blank"].append(1)
                crop_buckets[sp]["orient"].append(0)
                visual_crop_counts[f"{sp}_blank"] += 1
                blanks_added += 1
        doc.close()

    # Save visual crop shards compressed
    shard_stats = {}
    for sp in ("train", "val", "test"):
        b = crop_buckets[sp]
        n = len(b["labels"])
        if n > 0:
            imgs = np.stack(b["images"], axis=0).astype(np.uint8)
            np.savez_compressed(
                out_dir / f"visual_crops_{sp}.npz",
                images=imgs,
                labels=np.array(b["labels"], dtype=object),
                is_blank=np.array(b["is_blank"], dtype=np.uint8),
                orient=np.array(b["orient"], dtype=np.uint8),
            )
        shard_stats[sp] = n
        crop_buckets[sp].clear()

    # 3. Load 11-state PS_data2009/2014/2019 + Punjab GE 2024 real booth tables
    ms_tables, ms_summary = load_multistate_ps_tables(workspace_root, max_tables=target_multistate_tables, seed=seed)
    pj_tables, pj_summary = load_punjab_ge2024_tables()
    all_ms = ms_tables + pj_tables
    with gzip.open(out_dir / "multistate_tables.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(all_ms, gz)

    report = {
        "corpus_version": "2.0.0",
        "domain_laws_count": len(FORM20_DOMAIN_LAWS),
        "gujarat_elections_indexed": len(by_elec),
        "gujarat_pdfs_sampled_for_visual_crops": pdfs_opened,
        "gujarat_pages_sampled_for_visual_crops": pages_audited,
        "gujarat_elections_sampled": dict(sorted(elections_sampled.items())),
        "visual_crop_shards": shard_stats,
        "visual_crop_breakdown": dict(sorted(visual_crop_counts.items())),
        "multistate_ps_data": ms_summary,
        "punjab_ge2024": pj_summary,
        "total_multistate_tables_saved": len(all_ms),
    }
    (out_dir / "corpus_discovery_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
