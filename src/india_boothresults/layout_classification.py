"""Observed header lineage, independent of vote acceptance or election-year guesses."""

import copy
import difflib
import hashlib
import json
import re

VERSION = "1.9.1"

# All-India Unicode Indic decimal digits -> ASCII 0-9 for numeric cell checks
INDIC_DIGIT_TRANS = str.maketrans(
    "०१२३४५६७८९"  # Devanagari (Hindi / Marathi / Nepali)
    "૦૧૨૩૪૫૬૭૮૯"  # Gujarati
    "০১২৩৪৫৬৭৮৯"  # Bengali / Assamese
    "੦੧੨੩੪੫੬੭੮੯"  # Gurmukhi (Punjabi)
    "୦୧୨୩୪୫୬୭୮୯"  # Odia
    "௦௧௨௩௪௫௬௭௮௯"  # Tamil
    "౦౧౨౩౪౫౬౭౮౯"  # Telugu
    "೦೧೨೩೪೫೬೭೮೯"  # Kannada
    "൦൧൨൩൪൫൬൭൮൯",  # Malayalam
    "0123456789" * 9,
)


def normalize_digits(value) -> str:
    return str(value or "").translate(INDIC_DIGIT_TRANS)


def _fuzzy_has(slug_val: str, targets: tuple[str, ...], cutoff: float = 0.82) -> bool:
    if not (5 <= len(slug_val) <= 34):
        return False
    return any(
        difflib.SequenceMatcher(None, slug_val, target).ratio() >= cutoff
        for target in targets
    )


def _slug(value):
    return re.sub(r"[^a-z]", "", str(value or "").lower())


def _guj(value):
    return " ".join(str(value or "").split())


def _has_gujarati(rows):
    return any(
        re.search(r"[\u0a80-\u0aff]", str(c or ""))
        for row in rows
        for c in row
    )


def _is_nota(value):
    text = " ".join(str(value or "").split()).lower()
    s = _slug(value)
    return bool(
        re.search(r"\bnota\b", text)
        or "noneoftheabove" in s
        or "noneoftheavove" in s
        or "noneoftheabvoe" in s
        or "noneofabove" in s
        or s == "aton"
        or ")aton(" in text
        or "નોટા" in text
        or "ઉપરોક્ત પૈકી" in text
        or "કોઈ નહિ" in text
        or "કોઇ નહિ" in text
        or "नोटा" in text
        or "उपरोक्त में से कोई नहीं" in text
        or "वरीलपैकी कोणीही नाही" in text
        or "উপরের কেউ নয়" in text
        or "மேற்கண்ட எவரும் இல்லை" in text
        or "నోటా" in text
        or "ನೋಟಾ" in text
        or "നോട്ട" in text
    )


def _is_valid_total(value):
    text = " ".join(str(value or "").split()).lower()
    s = _slug(value)
    if "castinfavour" in s or "castinfavor" in s or "invalid" in s or "અમાન્ય" in text or "अविधिमान्य" in text:
        return False
    return bool(
        re.search(r"total.*val+id.*vote", text)
        or "totalforpollingstation" in s
        or s in ("valid", "validvotes")
        or _fuzzy_has(
            s,
            ("totalofvalidvotes", "totalvalidvotes", "totalforpollingstation"),
            cutoff=0.82,
        )
        or ("માન્ય" in text and "મત" in text and "તરફેણ" not in text and "ઉમેદવાર" not in text)
        or ("विधिमान्य" in text and ("कुल" in text or "योग" in text) and "पक्ष" not in text)
        or ("वैध" in text and "मत" in text and "कुल" in text)
        or ("বৈধ" in text and "মোট" in text)
        or ("செல்லுபடியான" in text and "மொத்த" in text)
        or ("చెల్లుబాటు" in text and "మొత్తం" in text)
        or ("ಸಿಂಧು" in text and "ಒಟ್ಟು" in text)
        or ("സാധുവായ" in text and "ആകെ" in text)
    )


def _is_rejected(value):
    text = _guj(value)
    s = _slug(value)
    return bool(
        "reject" in s
        or _fuzzy_has(s, ("noofrejectedvotes", "rejectedvotes"), cutoff=0.82)
        or "રદ" in text
        or "નામંજૂર" in text
        or "નામંજુર" in text
        or "અમાન્ય" in text
        or "प्रतिक्षेपित" in text
        or "अविधिमान्य" in text
        or "रद्द" in text
        or "বাতিল" in text
        or "நிராகரிக்கப்பட்ட" in text
        or "తిరస్కరించబడిన" in text
        or "ತಿರಸ್ಕೃತ" in text
        or "അസാധുവായ" in text
    )


def _is_total(value):
    s = _slug(value)
    text = _guj(value)
    return bool(
        s
        in (
            "total",
            "totalvotes",
            "totalvotespolled",
            "latot",
            "totalvotesinevm",
            "totalnoofvotesrecordedatpollingstation",
            "totalvotesrecordedatpollingstation",
            "totalvotesrecorded",
        )
        or (
            "કુલ" in text
            and "માન્ય" not in text
            and "અમાન્ય" not in text
            and "ટેન્ડર" not in text
            and "રદ" not in text
            and "નામંજૂર" not in text
        )
        or (
            any(k in text for k in ("कुल", "योग", "মোট", "மொத்தம்", "మొత్తం", "ಒಟ್ಟು", "ആകെ"))
            and not any(
                k in text
                for k in (
                    "विधिमान्य",
                    "वैध",
                    "निविदत्त",
                    "प्रतिक्षेपित",
                    "बৈধ",
                    "বাতিল",
                    "செல்லுபடியான",
                    "చెల్లుబాటు",
                    "ಸಿಂಧು",
                    "സാധുവായ",
                )
            )
        )
    )


def _is_tendered(value):
    text = _guj(value)
    s = _slug(value)
    return bool(
        re.search(r"tender[ae]*d", s)
        or s == "tender"
        or _fuzzy_has(
            s,
            ("nooftenderedvotes", "tenderedvotes", "totalnooftenderedvotes"),
            cutoff=0.82,
        )
        or "ટેન્ડર" in text
        or "ટેંડર" in text
        or "સુપ્રત" in text
        or "निविदत्त" in text
        or "টেন্ডার" in text
        or "டெண்டர்" in text
        or "టెండర్" in text
        or "ಟೆಂಡರ್" in text
        or "ടെൻഡർ" in text
    )


def _is_test_or_invalid_aux(value):
    s = _slug(value)
    return any(
        k in s for k in ("testvote", "vvpat", "setovtset", "tapvv", "invalidvote")
    )


def _is_station_lead(value):
    s = _slug(value)
    text = _guj(value)
    return bool(
        s in ("sr", "sno", "sl", "slno", "no", "name", "psno", "psname", "nameofps", "noofps", "onrs", "tableno")
        or any(
            k in s
            for k in (
                "pollingstation",
                "pollingstata",
                "pollingstat",
                "polingstation",
                "namepollingstation",
                "partno",
                "partname",
                "srno",
                "serialno",
                "boothno",
                "boothname",
                "stationname",
                "psno",
                "psname",
                "boothnumber",
            )
        )
        or any(
            k in text
            for k in (
                "મતદાન મથક",
                "ક્રમ",
                "અનુ",
                "બૂથ",
                "मतदान केंद्र",
                "मतदान केन्द्र",
                "क्र.",
                "ভোটকেন্দ্র",
                "வாக்குச்சாவடி",
                "పోలింగ్ కేంద్రం",
                "ಮತಗಟ್ಟೆ",
                "പോളിംഗ് സ്റ്റേഷൻ",
            )
        )
    )


def _is_column_number_guide_row(row):
    non_empty = [" ".join(normalize_digits(c).split()) for c in row if str(c or "").strip()]
    if len(non_empty) < 5:
        return False
    check_cells = non_empty[1:] if _is_station_lead(non_empty[0]) else non_empty
    nums = []
    for v in check_cells:
        stripped = re.sub(r"^[\[(]+|[\]).]+$", "", v)
        if re.fullmatch(r"\d{1,3}", stripped):
            nums.append(int(stripped))
    if len(nums) < max(5, int(len(check_cells) * 0.7)):
        return False
    return nums[0] in (1, 2) and all(
        nums[i] <= nums[i + 1] <= nums[i] + 3 for i in range(len(nums) - 1)
    ) and nums[-1] <= len(row) + 5


def _looks_like_data_row(row):
    non_empty = [" ".join(normalize_digits(c).split()) for c in row if str(c or "").strip()]
    if len(non_empty) < 5:
        return False
    digits = sum(1 for v in non_empty if re.fullmatch(r"\d[\d,]*", v))
    return digits >= max(4, len(non_empty) // 2) and bool(
        re.match(
            r"^\d+(?:\s*[-/.]\s*\S+|\s*\([A-Za-z0-9]+\)|[A-Za-z])?$",
            normalize_digits(row[0]).strip(),
        )
    )


def classify(rows):
    """A missing OCR column is not proof that the source itself omitted NOTA."""
    headers = copy.deepcopy(rows[:2])
    result = {
        "classifier_version": VERSION,
        "layout": "unclassified",
        "nota_status": "unknown",
        "nota_column": None,
        "nota_value": None,
        "headers": headers,
        "header_sha256": hashlib.sha256(
            json.dumps(headers, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest(),
        "accepted": False,
        "review_required": True,
        "evidence_scope": "Observed extraction header; source absence requires source review, not model agreement.",
    }
    if len(headers) != 2 or len(headers[0]) != len(headers[1]):
        return result
    single_row = _looks_like_data_row(headers[1]) or (
        _is_column_number_guide_row(headers[1])
        and any(_is_valid_total(v) for v in headers[0])
    )
    top = [" ".join(str(v or "").split()).lower() for v in headers[0]]
    sub = (
        [""] * len(top)
        if single_row
        else [" ".join(str(v or "").split()).lower() for v in headers[1]]
    )
    eff = [
        (
            f"{t} {s}".strip()
            if (
                t
                and s
                and t != s
                and len(t) <= 22
                and not re.search(r"valid\s+votes?\s+cast\s+in\s+favou?r", t)
            )
            else (t or s)
        )
        for t, s in zip(top, sub)
    ]
    nota = [i for i, value in enumerate(eff) if _is_nota(value)]
    if len(nota) == 1:
        result.update(nota_status="present", nota_column=nota[0])
    starts = [
        i
        for i, value in enumerate(top)
        if re.search(r"(?:total\s+)?valid\s+votes?\s+cast\s+in\s+favou?r", value)
        or ("ઉમેદવાર" in value and "મત" in value)
        or ("તરફેણ" in value and "મત" in value)
        or ("पक्ष में" in value and "मत" in value)
    ]
    ends = [i for i, value in enumerate(eff) if _is_valid_total(value)]
    if len(ends) == 0 and len(nota) == 1:
        # 0) Part-I / 2017 EVM-only layout omitting separate Valid/Rejected columns
        #    OR duplicate [Total, Total Votes in EVM, Rejected, Tendered]:
        nc = nota[0]
        if len(starts) == 1:
            st0 = starts[0]
        elif single_row or (
            len(starts) == 0 and any(_is_station_lead(eff[i]) for i in range(min(3, nc)))
        ):
            lead = 0
            while lead < min(3, nc) and (not eff[lead] or _is_station_lead(eff[lead])):
                lead += 1
            st0 = lead
        else:
            st0 = -1
        if st0 in (1, 2, 3) and nc > st0 + 1 and nc + 1 < len(eff) and _is_total(eff[nc + 1]):
            tail = eff[nc + 2 :]
            rejected_col = None
            total_col = None
            tendered_col = None
            ok_tail = False
            if len(tail) == 0:
                ok_tail = True
            elif len(tail) == 1 and _is_tendered(tail[0]):
                tendered_col, ok_tail = nc + 2, True
            elif len(tail) == 1 and _is_total(tail[0]):
                total_col, ok_tail = nc + 2, True
            elif len(tail) == 2 and _is_total(tail[0]) and _is_tendered(tail[1]):
                total_col, tendered_col, ok_tail = nc + 2, nc + 3, True
            elif len(tail) == 2 and _is_rejected(tail[0]) and _is_tendered(tail[1]):
                rejected_col, tendered_col, ok_tail = nc + 2, nc + 3, True
            elif len(tail) == 2 and _is_total(tail[0]) and _is_rejected(tail[1]):
                total_col, rejected_col, ok_tail = nc + 2, nc + 3, True
            elif (
                len(tail) == 3
                and _is_total(tail[0])
                and _is_rejected(tail[1])
                and _is_tendered(tail[2])
            ):
                total_col, rejected_col, tendered_col, ok_tail = nc + 2, nc + 3, nc + 4, True
            if ok_tail:
                guj0 = _has_gujarati(headers[:1] if single_row else headers) and any(
                    re.search(r"[\u0a80-\u0aff]", eff[i]) for i in (0, nc + 1)
                )
                absent = []
                if rejected_col is None:
                    absent.append("rejected_votes")
                if total_col is None:
                    absent.append("total_votes")
                if tendered_col is None:
                    absent.append("tendered_votes")
                result.update(
                    layout="gujarati_table_with_nota" if guj0 else "english_form20a_nota_before_valid",
                    nota_status="present",
                    nota_column=nc,
                    header_rows=1 if single_row else 2,
                    column_map={
                        "candidate_start": st0,
                        "candidate_end_exclusive": nc,
                        "nota": nc,
                        "valid_votes": nc + 1,
                        "rejected_votes": rejected_col,
                        "total_votes": total_col,
                        "tendered_votes": tendered_col,
                    },
                    columns=len(eff),
                    absent_in_observed_layout=absent,
                )
                return result
        # 0b) Omitted Valid Votes layout: [Lead, Cands..., NOTA, Rejected, Total, (Tendered)]
        #     OR [Lead, Cands..., Rejected, NOTA, Total, (Tendered)] (e.g. 2017 AC 170 ad0b629e).
        if st0 in (1, 2, 3) and nc > st0 + 1:
            if (
                nc + 2 < len(eff)
                and _is_rejected(eff[nc + 1])
                and _is_total(eff[nc + 2])
                and (len(eff) == nc + 3 or (len(eff) == nc + 4 and _is_tendered(eff[nc + 3])))
            ):
                has_ten = len(eff) == nc + 4
                guj0 = _has_gujarati(headers[:1] if single_row else headers)
                absent = ["valid_votes"] + ([] if has_ten else ["tendered_votes"])
                result.update(
                    layout="gujarati_table_with_nota" if guj0 else "english_omitted_valid_sum_to_total",
                    nota_status="present",
                    nota_column=nc,
                    header_rows=1 if single_row else 2,
                    valid_omitted_sum_to_total=True,
                    column_map={
                        "candidate_start": st0,
                        "candidate_end_exclusive": nc,
                        "nota": nc,
                        "valid_votes": None,
                        "rejected_votes": nc + 1,
                        "total_votes": nc + 2,
                        "tendered_votes": nc + 3 if has_ten else None,
                    },
                    columns=len(eff),
                    absent_in_observed_layout=absent,
                )
                return result
            if (
                nc - 1 > st0 + 1
                and _is_rejected(eff[nc - 1])
                and nc + 1 < len(eff)
                and _is_total(eff[nc + 1])
                and (len(eff) == nc + 2 or (len(eff) == nc + 3 and _is_tendered(eff[nc + 2])))
            ):
                has_ten = len(eff) == nc + 3
                guj0 = _has_gujarati(headers[:1] if single_row else headers)
                absent = ["valid_votes"] + ([] if has_ten else ["tendered_votes"])
                result.update(
                    layout="gujarati_table_with_nota" if guj0 else "english_omitted_valid_sum_to_total",
                    nota_status="present",
                    nota_column=nc,
                    header_rows=1 if single_row else 2,
                    valid_omitted_sum_to_total=True,
                    column_map={
                        "candidate_start": st0,
                        "candidate_end_exclusive": nc - 1,
                        "nota": nc,
                        "valid_votes": None,
                        "rejected_votes": nc - 1,
                        "total_votes": nc + 1,
                        "tendered_votes": nc + 2 if has_ten else None,
                    },
                    columns=len(eff),
                    absent_in_observed_layout=absent,
                )
                return result
        return result
    if len(ends) == 0 and len(nota) == 0:
        # 0c) Pre-NOTA omitted Valid Votes layout: [Lead, Cands..., Rejected, Total, (Tendered)]
        #     (e.g. 2002 024-Jodiya borderless digital PDF)
        rej_idxs = [i for i, v in enumerate(eff) if _is_rejected(v)]
        if len(rej_idxs) == 1:
            rc = rej_idxs[0]
            if len(starts) == 1:
                st0 = starts[0]
            elif single_row or (
                len(starts) == 0 and any(_is_station_lead(eff[i]) for i in range(min(3, rc)))
            ):
                lead = 0
                while lead < min(3, rc) and (not eff[lead] or _is_station_lead(eff[lead])):
                    lead += 1
                st0 = lead
            else:
                st0 = -1
            if (
                st0 in (1, 2, 3)
                and rc > st0 + 1
                and rc + 1 < len(eff)
                and _is_total(eff[rc + 1])
                and (len(eff) == rc + 2 or (len(eff) == rc + 3 and _is_tendered(eff[rc + 2])))
            ):
                has_ten = len(eff) == rc + 3
                guj0 = _has_gujarati(headers[:1] if single_row else headers)
                absent = ["valid_votes", "nota"] + ([] if has_ten else ["tendered_votes"])
                result.update(
                    layout="gujarati_table_without_nota" if guj0 else "english_omitted_valid_sum_to_total",
                    nota_status="absent_in_observed_layout",
                    header_rows=1 if single_row else 2,
                    valid_omitted_sum_to_total=True,
                    column_map={
                        "candidate_start": st0,
                        "candidate_end_exclusive": rc,
                        "nota": None,
                        "valid_votes": None,
                        "rejected_votes": rc,
                        "total_votes": rc + 1,
                        "tendered_votes": rc + 2 if has_ten else None,
                    },
                    columns=len(eff),
                    absent_in_observed_layout=absent,
                )
                return result
        return result
    if len(ends) != 1:
        return result
    end = ends[0]
    if len(starts) == 1:
        start = starts[0]
    elif single_row or (
        len(starts) == 0 and any(_is_station_lead(eff[i]) for i in range(min(3, end)))
    ):
        # Single-row or candidate+party header without "Valid votes cast in favour".
        lead = 0
        while lead < min(3, end) and (
            not eff[lead]
            or _is_station_lead(eff[lead])
            or (
                lead == 1
                and _slug(eff[lead]) == "totalvoting"
                and len(rows) > 2
                and bool(re.search(r"[A-Za-z\u0900-\u0d7f]", str(rows[2][1] or "")))
            )
        ):
            lead += 1
        start = lead
    else:
        return result
    if start not in (1, 2, 3) or end <= start:
        return result

    gujarati = _has_gujarati(headers[:1] if single_row else headers) and any(
        re.search(r"[\u0a80-\u0aff]", eff[i]) for i in (0, end)
    )

    # 1) Form 20A layout where NOTA precedes Total of Valid Votes (e.g. 2017 AE, 2014/2024 GE).
    if nota == [end - 1] and end - 1 > start and len(eff) == end + 1:
        result.update(
            layout=(
                "gujarati_table_with_nota"
                if gujarati
                else "english_form20a_nota_before_valid"
            ),
            nota_status="present",
            nota_column=end - 1,
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end - 1,
                "nota": end - 1,
                "valid_votes": end,
                "rejected_votes": None,
                "total_votes": None,
                "tendered_votes": None,
            },
            columns=len(eff),
            absent_in_observed_layout=["rejected_votes", "total_votes", "tendered_votes"],
        )
        return result
    if (
        nota == [end - 1]
        and end - 1 > start
        and len(eff) in (end + 2, end + 3, end + 4, end + 5)
        and _is_rejected(eff[end + 1])
    ):
        tail = eff[end + 2 :]
        total_col = None
        tendered_col = None
        valid_tail = False
        if (
            len(tail) == 3
            and _is_total(tail[0])
            and _is_test_or_invalid_aux(tail[1])
            and _is_tendered(tail[2])
        ):
            total_col, tendered_col, valid_tail = end + 2, end + 4, True
        elif len(tail) == 2 and _is_total(tail[0]) and _is_tendered(tail[1]):
            total_col, tendered_col, valid_tail = end + 2, end + 3, True
        elif len(tail) == 2 and _is_tendered(tail[0]) and _is_total(tail[1]):
            tendered_col, total_col, valid_tail = end + 2, end + 3, True
        elif len(tail) == 1 and _is_total(tail[0]):
            total_col, valid_tail = end + 2, True
        elif len(tail) == 1 and _is_tendered(tail[0]):
            tendered_col, valid_tail = end + 2, True
        elif len(tail) == 0:
            valid_tail = True
        if valid_tail:
            absent = []
            if total_col is None:
                absent.append("total_votes")
            if tendered_col is None:
                absent.append("tendered_votes")
            result.update(
                layout=(
                    "gujarati_table_with_nota"
                    if gujarati
                    else "english_form20a_nota_before_valid"
                ),
                nota_status="present",
                nota_column=end - 1,
                header_rows=1 if single_row else 2,
                column_map={
                    "candidate_start": start,
                    "candidate_end_exclusive": end - 1,
                    "nota": end - 1,
                    "valid_votes": end,
                    "rejected_votes": end + 1,
                    "total_votes": total_col,
                    "tendered_votes": tendered_col,
                },
                columns=len(eff),
                absent_in_observed_layout=absent,
            )
            return result

    # 1b) ENCORE layout with redundant NOTA column both before Total of Valid Votes
    # and after Rejected Votes (e.g. 2024 GE Encore prints where col end-1 repeats col end+2).
    if (
        nota == [end - 1, end + 2]
        and end - 1 > start
        and len(eff) in (end + 4, end + 5)
        and _is_rejected(eff[end + 1])
        and _is_total(eff[end + 3])
        and (len(eff) == end + 4 or _is_tendered(eff[end + 4]))
    ):
        has_ten = len(eff) == end + 5
        result.update(
            layout=(
                "gujarati_table_with_nota"
                if gujarati
                else "english_encore_redundant_nota"
            ),
            nota_status="present",
            nota_column=end + 2,
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end - 1,
                "valid_votes": end,
                "rejected_votes": end + 1,
                "nota": end + 2,
                "total_votes": end + 3,
                "tendered_votes": end + 4 if has_ten else None,
            },
            columns=len(eff),
            absent_in_observed_layout=[] if has_ten else ["tendered_votes"],
        )
        return result

    # 1c) Swapped Rejected before Total of Valid Votes (with or without NOTA):
    #     [Cands..., (NOTA), Rejected, Total of Valid Votes, (Tendered)].
    if (
        end >= start + 2
        and _is_rejected(eff[end - 1])
        and len(eff) in (end + 1, end + 2)
        and (len(eff) == end + 1 or _is_tendered(eff[end + 1]))
    ):
        has_ten = len(eff) == end + 2
        if nota == [end - 2] and end - 2 > start:
            absent = ["total_votes"] + ([] if has_ten else ["tendered_votes"])
            result.update(
                layout="gujarati_table_with_nota" if gujarati else "english_form20a_nota_before_valid",
                nota_status="present",
                nota_column=end - 2,
                header_rows=1 if single_row else 2,
                column_map={
                    "candidate_start": start,
                    "candidate_end_exclusive": end - 2,
                    "nota": end - 2,
                    "rejected_votes": end - 1,
                    "valid_votes": end,
                    "total_votes": None,
                    "tendered_votes": end + 1 if has_ten else None,
                },
                columns=len(eff),
                absent_in_observed_layout=absent,
            )
            return result
        if not nota:
            absent = ["nota", "total_votes"] + ([] if has_ten else ["tendered_votes"])
            result.update(
                layout="gujarati_table_without_nota" if gujarati else "english_table_without_nota",
                nota_status="absent_in_observed_layout",
                header_rows=1 if single_row else 2,
                column_map={
                    "candidate_start": start,
                    "candidate_end_exclusive": end - 1,
                    "nota": None,
                    "rejected_votes": end - 1,
                    "valid_votes": end,
                    "total_votes": None,
                    "tendered_votes": end + 1 if has_ten else None,
                },
                columns=len(eff),
                absent_in_observed_layout=absent,
            )
            return result

    # 2) Standard ENCORE layout with NOTA after Rejected Votes (with or without VVPAT Test / Tendered Votes).
    modern_vvpat = (
        len(eff) == end + 6
        and nota == [end + 2]
        and _is_rejected(eff[end + 1])
        and _is_total(eff[end + 3])
        and _is_test_or_invalid_aux(eff[end + 4])
        and _is_tendered(eff[end + 5])
    )
    if modern_vvpat:
        result.update(
            layout="gujarati_table_with_nota" if gujarati else "english_encore_with_nota",
            nota_status="present",
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end,
                "valid_votes": end,
                "rejected_votes": end + 1,
                "nota": end + 2,
                "total_votes": end + 3,
                "tendered_votes": end + 5,
            },
            columns=len(eff),
            absent_in_observed_layout=[],
        )
        return result
    modern_full = len(eff) == end + 5 and nota == [end + 2]
    modern_no_tendered = (
        len(eff) == end + 4
        and nota == [end + 2]
        and _is_rejected(eff[end + 1])
        and _is_total(eff[end + 3])
    )
    if modern_full and _is_rejected(eff[end + 1]) and _is_total(eff[end + 3]) and _is_tendered(eff[end + 4]):
        result.update(
            layout="gujarati_table_with_nota" if gujarati else "english_encore_with_nota",
            nota_status="present",
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end,
                "valid_votes": end,
                "rejected_votes": end + 1,
                "nota": end + 2,
                "total_votes": end + 3,
                "tendered_votes": end + 4,
            },
            columns=len(eff),
            absent_in_observed_layout=[],
        )
        return result
    # 2-alt) ENCORE with Tendered placed BEFORE Total: Valid -> Rejected -> NOTA -> Tendered -> Total
    if (
        modern_full
        and _is_rejected(eff[end + 1])
        and _is_tendered(eff[end + 3])
        and _is_total(eff[end + 4])
    ):
        result.update(
            layout="gujarati_table_with_nota" if gujarati else "english_encore_with_nota",
            nota_status="present",
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end,
                "valid_votes": end,
                "rejected_votes": end + 1,
                "nota": end + 2,
                "total_votes": end + 4,
                "tendered_votes": end + 3,
            },
            columns=len(eff),
            absent_in_observed_layout=[],
        )
        return result
    if modern_no_tendered:
        result.update(
            layout="gujarati_table_with_nota" if gujarati else "english_encore_without_tendered",
            nota_status="present",
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end,
                "valid_votes": end,
                "rejected_votes": end + 1,
                "nota": end + 2,
                "total_votes": end + 3,
                "tendered_votes": None,
            },
            columns=len(eff),
            absent_in_observed_layout=["tendered_votes"],
        )
        return result

    # 2a) ENCORE/Part-I layout omitting Total column:
    #     Valid -> Rejected -> NOTA -> [Tendered or blank]
    #     OR Valid -> NOTA -> Rejected -> [Tendered or blank] (e.g. 2017 AC 128 Halol).
    if (
        nota == [end + 2]
        and _is_rejected(eff[end + 1])
        and len(eff) in (end + 3, end + 4)
        and (len(eff) == end + 3 or _is_tendered(eff[end + 3]) or not eff[end + 3])
    ):
        has_ten = len(eff) == end + 4 and _is_tendered(eff[end + 3])
        absent = ["total_votes"] + ([] if has_ten else ["tendered_votes"])
        result.update(
            layout="gujarati_table_with_nota" if gujarati else "english_encore_without_total",
            nota_status="present",
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end,
                "valid_votes": end,
                "rejected_votes": end + 1,
                "nota": end + 2,
                "total_votes": None,
                "tendered_votes": end + 3 if has_ten else None,
            },
            columns=len(eff),
            absent_in_observed_layout=absent,
        )
        return result
    if (
        nota == [end + 1]
        and end + 2 < len(eff)
        and _is_rejected(eff[end + 2])
        and len(eff) in (end + 3, end + 4)
        and (len(eff) == end + 3 or _is_tendered(eff[end + 3]) or not eff[end + 3])
    ):
        has_ten = len(eff) == end + 4 and _is_tendered(eff[end + 3])
        absent = ["total_votes"] + ([] if has_ten else ["tendered_votes"])
        result.update(
            layout="gujarati_table_with_nota" if gujarati else "english_encore_without_total",
            nota_status="present",
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end,
                "valid_votes": end,
                "rejected_votes": end + 2,
                "nota": end + 1,
                "total_votes": None,
                "tendered_votes": end + 3 if has_ten else None,
            },
            columns=len(eff),
            absent_in_observed_layout=absent,
        )
        return result

    # 2b) Swapped NOTA & Rejected: Valid -> NOTA -> Rejected -> Total -> [Tendered] -> [optional dup Total].
    if (
        nota == [end + 1]
        and len(eff) in (end + 4, end + 5, end + 6)
        and _is_rejected(eff[end + 2])
        and _is_total(eff[end + 3])
        and (len(eff) == end + 4 or _is_tendered(eff[end + 4]))
        and (len(eff) <= end + 5 or _is_total(eff[end + 5]))
    ):
        has_ten = len(eff) >= end + 5
        absent = [] if has_ten else ["tendered_votes"]
        result.update(
            layout="gujarati_table_with_nota" if gujarati else "english_encore_with_nota",
            nota_status="present",
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end,
                "valid_votes": end,
                "rejected_votes": end + 2,
                "nota": end + 1,
                "total_votes": end + 3,
                "tendered_votes": end + 4 if has_ten else None,
            },
            columns=len(eff),
            absent_in_observed_layout=absent,
        )
        return result

    # 2c) ENCORE/Part-I layout omitting Rejected Votes: Valid -> NOTA -> Total -> [Tendered].
    if (
        nota == [end + 1]
        and len(eff) in (end + 3, end + 4)
        and _is_total(eff[end + 2])
        and (len(eff) == end + 3 or _is_tendered(eff[end + 3]))
    ):
        has_ten = len(eff) == end + 4
        absent = ["rejected_votes"] + ([] if has_ten else ["tendered_votes"])
        result.update(
            layout="gujarati_table_with_nota" if gujarati else "english_encore_without_rejected",
            nota_status="present",
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end,
                "valid_votes": end,
                "rejected_votes": None,
                "nota": end + 1,
                "total_votes": end + 2,
                "tendered_votes": end + 3 if has_ten else None,
            },
            columns=len(eff),
            absent_in_observed_layout=absent,
        )
        return result

    # 3) Pre-NOTA legacy layout (2009–2013), with or without Rejected / Invalid-aux / Total / Tendered Votes.
    no_nota_anywhere = not nota and not any(
        "nota" in _slug(cell)
        or "noneoftheabove" in _slug(cell)
        or "નોટા" in str(cell or "")
        for row in (headers[:1] if single_row else headers)
        for cell in row
    )
    if no_nota_anywhere and len(eff) == end + 1:
        result.update(
            layout="gujarati_table_without_nota" if gujarati else "english_table_without_nota",
            nota_status="absent_in_observed_layout",
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end,
                "valid_votes": end,
                "rejected_votes": None,
                "nota": None,
                "total_votes": None,
                "tendered_votes": None,
            },
            columns=len(eff),
            absent_in_observed_layout=[
                "rejected_votes",
                "nota",
                "total_votes",
                "tendered_votes",
            ],
        )
        return result
    if (
        no_nota_anywhere
        and len(eff) == end + 5
        and _is_rejected(eff[end + 1])
        and _is_test_or_invalid_aux(eff[end + 2])
        and _is_total(eff[end + 3])
        and _is_tendered(eff[end + 4])
    ):
        result.update(
            layout="gujarati_table_without_nota" if gujarati else "english_table_without_nota",
            nota_status="absent_in_observed_layout",
            header_rows=1 if single_row else 2,
            column_map={
                "candidate_start": start,
                "candidate_end_exclusive": end,
                "valid_votes": end,
                "rejected_votes": end + 1,
                "nota": None,
                "total_votes": end + 3,
                "tendered_votes": end + 4,
            },
            columns=len(eff),
            absent_in_observed_layout=["nota"],
        )
        return result
    legacy = len(eff) in (end + 2, end + 3, end + 4) and no_nota_anywhere
    if not legacy or not _is_rejected(eff[end + 1]):
        return result
    tail = eff[end + 2 :]
    total_col = None
    tendered_col = None
    if len(tail) == 2 and _is_total(tail[0]) and _is_tendered(tail[1]):
        total_col, tendered_col = end + 2, end + 3
    elif len(tail) == 2 and _is_tendered(tail[0]) and _is_total(tail[1]):
        tendered_col, total_col = end + 2, end + 3
    elif len(tail) == 1 and _is_total(tail[0]):
        total_col = end + 2
    elif len(tail) == 1 and _is_tendered(tail[0]):
        tendered_col = end + 2
    elif len(tail) != 0:
        return result
    absent = ["nota"]
    if total_col is None:
        absent.append("total_votes")
    if tendered_col is None:
        absent.append("tendered_votes")
    result.update(
        layout="gujarati_table_without_nota" if gujarati else "english_table_without_nota",
        nota_status="absent_in_observed_layout",
        header_rows=1 if single_row else 2,
        column_map={
            "candidate_start": start,
            "candidate_end_exclusive": end,
            "valid_votes": end,
            "rejected_votes": end + 1,
            "nota": None,
            "total_votes": total_col,
            "tendered_votes": tendered_col,
        },
        columns=len(eff),
        absent_in_observed_layout=absent,
    )
    return result
