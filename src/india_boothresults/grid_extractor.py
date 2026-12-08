"""Universal multimodal PDF-to-Grid extractor for native, borderless-text & scanned Form 20 PDFs.

Handles the three physical PDF failure regimes where `pdfplumber.extract_tables()` returns 0 tables:
1. Coordinate-Stream Virtual Grid Reconstruction (`extract_coordinate_stream_tables`):
   Recovers crisp digital text PDFs that use ASCII underscores (`_____`) or omit vertical borders
   (e.g. 2002/2004 Jodiya, 2007 Tankara, and 20+ post-2008 pages) at native digital precision.
2. 4-Way Orientation + Adaptive Ruled/Projection Visual Grid (`extract_visual_grid_and_cells`):
   Automatically rotates sideways (`90°`/`270°`) portrait scans, deskews `-6°..+6°`, detects both
   narrow (`>= 5` cols) and ultra-wide (`<= 52` cols) grids, and computes deterministic pixel
   blankness features (`visual_blank`) so blank cells NEVER turn into hallucinated zeros.
3. Resilient PDF Rendering (`recover_unextracted_pdf_pages`):
   Uses `pymupdf` / `pypdfium2` to recover `%PDF-1.3` crashes (e.g. 2019 Kheralu) and pure-scan
   pre-2008 PDFs into additive `form20former_pages.json` sidecars without mutating raw `pages.json`.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np

from .layout_classification import normalize_digits

REGISTRY = {
    "india_boothresults.grid_extractor": {
        "scope": "Universal Form 20 PDF-to-Grid extractor (coordinate-stream + 4-way adaptive visual lattice + visual blankness guard)",
        "resource": "cpu_opencv_pymupdf_and_optional_gpu_cell_reader",
        "input": "Form 20 PDF path or BGR page image",
        "output": "canonical pages.json-compatible table dicts with row_bboxes, cell visual_blank flags, and zero mutation of raw PDFs",
        "cancellation": "safe between pages",
        "recovery": "pure stateless per-page geometry + additive sidecar output",
    }
}

_INT_TOKEN_RE = re.compile(r"^\d{1,6}(?:,\d{2,3})*$")
_BOOTH_LEAD_RE = re.compile(r"^\d{1,4}(?:[-/]?[A-Za-z]{1,2}|\([A-Za-z]{1,2}\))?$")
_UNDERSCORE_RE = re.compile(r"^[_=\-—–]{4,}$")
_SUMMARY_ROW_RE = re.compile(
    r"(?:\btotal\b|\bevm\b|\bpostal\b|\bgrand\b|polling\s+station|કુલ|ટપાલ|योग)",
    re.IGNORECASE,
)


def _cluster_1d(values: list[float], tol: float) -> list[float]:
    """Cluster sorted 1D coordinates within tolerance `tol` and return cluster medians."""
    if not values:
        return []
    sv = sorted(values)
    groups: list[list[float]] = [[sv[0]]]
    for v in sv[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.median(g)) for g in groups]


def extract_coordinate_stream_tables(
    pdf_path: Path | str,
    page_index: int,
) -> list[dict]:
    """Reconstruct table rows from PyMuPDF word coordinates on borderless/underscore digital PDFs.

    Returns a list of `pages.json`-compatible table dicts (`{"rows": ..., "row_bboxes": ...}`).
    """
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    try:
        if page_index < 0 or page_index >= len(doc):
            return []
        page = doc[page_index]
        raw_words = page.get_text("words")
        if len(raw_words) < 25:
            return []

        # Drop pure underscore/dash separator tokens and map rotated word coords into visual reading space
        rot = int(page.rotation or 0) % 360
        mb = page.mediabox
        mb_w, mb_h = float(mb.width), float(mb.height)

        def _to_visual_xy(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
            if rot == 90:
                # Visually left->right is decreasing raw-y, top->bottom is increasing raw-x
                return (mb_h - y1, x0, mb_h - y0, x1)
            if rot == 270:
                return (y0, mb_w - x1, y1, mb_w - x0)
            if rot == 180:
                return (mb_w - x1, mb_h - y1, mb_w - x0, mb_h - y0)
            return (x0, y0, x1, y1)

        # Auto-detect whether PyMuPDF already rotated words or kept raw mediabox coords
        raw_filtered = []
        for x0, y0, x1, y1, text, *_ in raw_words:
            t = " ".join(str(text or "").split())
            if not t or _UNDERSCORE_RE.fullmatch(t):
                continue
            raw_filtered.append((float(x0), float(y0), float(x1), float(y1), t))
        if len(raw_filtered) < 20:
            return []

        # On rot=90/270 pages, check if raw word boxes are taller than wide (meaning unrotated coords)
        need_rot_map = False
        if rot in (90, 270):
            tall_cnt = sum(1 for x0, y0, x1, y1, t in raw_filtered if len(t) >= 3 and (y1 - y0) > (x1 - x0) * 1.15)
            wide_cnt = sum(1 for x0, y0, x1, y1, t in raw_filtered if len(t) >= 3 and (x1 - x0) > (y1 - y0) * 1.15)
            need_rot_map = tall_cnt > wide_cnt
        elif rot == 180:
            need_rot_map = True

        words = []
        for x0, y0, x1, y1, t in raw_filtered:
            vx0, vy0, vx1, vy1 = _to_visual_xy(x0, y0, x1, y1) if need_rot_map else (x0, y0, x1, y1)
            words.append((vx0, vy0, vx1, vy1, t))
        if len(words) < 20:
            return []

        # 1. Group words into horizontal lines by y-center
        words.sort(key=lambda w: ((w[1] + w[3]) * 0.5, w[0]))
        heights = [max(4.0, w[3] - w[1]) for w in words]
        med_h = float(np.median(heights)) if heights else 8.0
        y_tol = max(3.0, med_h * 0.55)

        lines: list[list[tuple[float, float, float, float, str]]] = []
        line_ys: list[float] = []
        for w in words:
            yc = (w[1] + w[3]) * 0.5
            if lines and abs(yc - line_ys[-1]) <= y_tol:
                lines[-1].append(w)
                line_ys[-1] = float(np.mean([(x[1] + x[3]) * 0.5 for x in lines[-1]]))
            else:
                lines.append([w])
                line_ys.append(yc)
        for ln in lines:
            ln.sort(key=lambda w: w[0])

        # 2. Locate booth data lines: start with booth/serial token + >= 4 integer tokens
        data_line_idxs: list[int] = []
        for idx, ln in enumerate(lines):
            norm_toks = [normalize_digits(w[4]) for w in ln]
            int_cnt = sum(1 for t in norm_toks if _INT_TOKEN_RE.fullmatch(t))
            if int_cnt >= 5 and _BOOTH_LEAD_RE.fullmatch(norm_toks[0]):
                data_line_idxs.append(idx)

        if len(data_line_idxs) < 3:
            return []

        # 3. Estimate exact numeric column x-centers from right-aligned/center-aligned data tokens
        first_data = data_line_idxs[0]
        last_data = data_line_idxs[-1]

        # Compute modal number of right-hand integer/dash columns across data lines
        num_xs: list[float] = []
        lead_xs: list[float] = []
        for idx in data_line_idxs:
            ln = lines[idx]
            lead_xs.append(ln[0][0])
            for w in ln[1:]:
                nt = normalize_digits(w[4])
                if _INT_TOKEN_RE.fullmatch(nt) or nt in ("-", "–", "—"):
                    num_xs.append((w[0] + w[2]) * 0.5)

        if len(num_xs) < 12:
            return []

        # Adaptive x-tolerance from median inter-token gap on data lines
        gaps: list[float] = []
        for idx in data_line_idxs[:25]:
            ln = lines[idx]
            for a, b in itertools.pairwise(ln):
                if _INT_TOKEN_RE.fullmatch(normalize_digits(a[4])) and _INT_TOKEN_RE.fullmatch(normalize_digits(b[4])):
                    g = ((b[0] + b[2]) * 0.5) - ((a[0] + a[2]) * 0.5)
                    if g > 6.0:
                        gaps.append(g)
        min_gap = float(np.percentile(gaps, 15)) if gaps else 24.0
        x_tol = max(6.0, min(18.0, min_gap * 0.42))

        # Keep only clusters populated on >= 25% of data rows
        sv = sorted(num_xs)
        clusters: list[list[float]] = [[sv[0]]]
        for v in sv[1:]:
            if v - float(np.median(clusters[-1])) <= x_tol:
                clusters[-1].append(v)
            else:
                clusters.append([v])
        min_support = max(2, int(len(data_line_idxs) * 0.20))
        num_centers = [float(np.median(c)) for c in clusters if len(c) >= min_support]
        if len(num_centers) < 4:
            return []

        # Check whether there is a booth/station-name column between col 0 and first numeric column
        lead_x = float(np.median(lead_xs))
        has_mid_text = False
        mid_xs: list[float] = []
        for idx in data_line_idxs[:25]:
            for w in lines[idx][1:]:
                xc = (w[0] + w[2]) * 0.5
                if lead_x + 12.0 < xc < num_centers[0] - x_tol and re.search(r"[A-Za-z\u0900-\u0d7f]", w[4]):
                    mid_xs.append(xc)
        if len(mid_xs) >= max(2, int(min(25, len(data_line_idxs)) * 0.40)):
            has_mid_text = True

        col_centers = [lead_x] + ([float(np.median(mid_xs))] if has_mid_text else []) + num_centers
        n_cols = len(col_centers)
        if n_cols < 5 or n_cols > 52:
            return []

        # Column horizontal boundaries (midpoints between adjacent centers)
        bounds: list[tuple[float, float]] = []
        for ci, cx in enumerate(col_centers):
            left = 0.0 if ci == 0 else (col_centers[ci - 1] + cx) * 0.5
            right = float(page.rect.width) if ci == n_cols - 1 else (cx + col_centers[ci + 1]) * 0.5
            bounds.append((left, right))

        def _assign_line(ln: list[tuple[float, float, float, float, str]]) -> list[str | None]:
            cells: list[list[str]] = [[] for _ in range(n_cols)]
            for x0, y0, x1, y1, tok in ln:
                xc = (x0 + x1) * 0.5
                # Match column containing xc (fallback to nearest center)
                ci = next((i for i, (l, r) in enumerate(bounds) if l <= xc <= r), None)
                if ci is None:
                    ci = int(np.argmin([abs(xc - c) for c in col_centers]))
                cells[ci].append(tok)
            return [(" ".join(c).strip() if c else "") for c in cells]

        # 4. Collect header lines directly above first_data (skipping page title preamble)
        hdr_start = max(0, first_data - 8)
        # Keep lines within the table header vertical band (skip top page-header lines > 6*med_h gap)
        kept_hdr_lines: list[list[tuple[float, float, float, float, str]]] = []
        prev_y = line_ys[first_data]
        for h_idx in range(first_data - 1, hdr_start - 1, -1):
            ln = lines[h_idx]
            joined = " ".join(w[4] for w in ln)
            if re.search(
                r"conduct\s+of\s+election|statutory\s+rules|final\s+result\s+sheet|"
                r"election\s+to\s+the|total\s+no\.?\s*of\s+electors|\bform\s*[-:]?\s*20\b",
                joined,
                re.IGNORECASE,
            ):
                break
            if prev_y - line_ys[h_idx] > max(45.0, med_h * 5.5) and kept_hdr_lines:
                break
            kept_hdr_lines.append(ln)
            prev_y = line_ys[h_idx]
        kept_hdr_lines.reverse()

        # Merge wrapped multi-line header tokens into a clean 2-row header (r0 metrics/lead, r1 candidates)
        r0 = [""] * n_cols
        r1 = [""] * n_cols
        lead_cols = 2 if has_mid_text else 1
        r0[0] = "Serial No. of Polling Station"
        if has_mid_text:
            r0[1] = "Name of Polling Station"
        # Accumulate vertical words per column across kept_hdr_lines
        col_hdr_words: list[list[str]] = [[] for _ in range(n_cols)]
        for ln in kept_hdr_lines:
            assigned = _assign_line(ln)
            for ci, txt in enumerate(assigned):
                if txt and not re.fullmatch(r"total\s+valid\s+votes\s+cast\s+in\s+favou?r\s+of", txt, re.IGNORECASE):
                    col_hdr_words[ci].append(txt)
        for ci in range(n_cols):
            merged = " ".join(col_hdr_words[ci]).strip()
            if ci < lead_cols:
                if merged:
                    r0[ci] = merged
            else:
                # Metric columns go in r0, candidate names go in r1
                low = merged.lower()
                if any(k in low for k in ("valid", "reject", "nota", "total", "tender")):
                    r0[ci] = merged
                else:
                    r1[ci] = merged
        r0[lead_cols] = "No. of Valid votes cast in favour of"

        rows_out: list[list[str | None]] = [r0, r1]
        bboxes_out: list[list[float]] = [
            [0.0, float(line_ys[max(0, first_data - 2)]), float(page.rect.width), float(line_ys[first_data])],
            [0.0, float(line_ys[max(0, first_data - 1)]), float(page.rect.width), float(line_ys[first_data])],
        ]

        # 5. Append booth data rows + trailing summary lines (`Total`, `EVM`, `Postal`, `Grand Total`)
        end_idx = min(len(lines), last_data + 6)
        for idx in range(first_data, end_idx):
            ln = lines[idx]
            norm_toks = [normalize_digits(w[4]) for w in ln]
            int_cnt = sum(1 for t in norm_toks if _INT_TOKEN_RE.fullmatch(t))
            joined = " ".join(w[4] for w in ln)
            if idx <= last_data or (int_cnt >= 3 and _SUMMARY_ROW_RE.search(joined)):
                assigned = _assign_line(ln)
                # Convert empty string in numeric columns to None (preserving true blankness!)
                cleaned_row = [c if c != "" else None for c in assigned]
                rows_out.append(cleaned_row)
                bboxes_out.append(
                    [
                        min(w[0] for w in ln),
                        min(w[1] for w in ln),
                        max(w[2] for w in ln),
                        max(w[3] for w in ln),
                    ]
                )

        if len(rows_out) < 5:
            return []
        return [{"rows": rows_out, "row_bboxes": bboxes_out, "extraction_method": "coordinate_stream_virtual_grid"}]
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# 2. 4-Way Orientation + Adaptive Ruled/Projection Visual Grid & Blank Guard
# ---------------------------------------------------------------------------


def _bands(values: np.ndarray, threshold: float, gap: int = 4) -> list[int]:
    groups: list[list[int]] = []
    for i, val in enumerate(values):
        if val <= threshold:
            continue
        if not groups or i - groups[-1][-1] > gap:
            groups.append([i])
        else:
            groups[-1].append(i)
    return [round(sum(g) / len(g)) for g in groups]


def _detect_single_orientation_grid(image_bgr: np.ndarray) -> dict | None:
    """Detect ruled table grid with deskew, adaptive line thresholds, and support for 5..52 columns."""
    import cv2

    cv2.setNumThreads(1)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    H, W = gray.shape[:2]
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )

    # Fine deskew (-6..+6 degrees) from long horizontal rules
    lines = cv2.HoughLinesP(
        binary, 1, np.pi / 1800, 90, minLineLength=max(60, W // 4), maxLineGap=25
    )
    angles: list[float] = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            if abs(x2 - x1) > W // 5:
                ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
                if abs(ang) <= 6.0:
                    angles.append(ang)
    angle = float(np.median(angles)) if angles else 0.0
    if abs(angle) > 0.08:
        mat = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
        image_bgr = cv2.warpAffine(image_bgr, mat, (W, H), borderValue=(255, 255, 255))
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
        )

    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, W // 14), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, H // 14)))
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk)
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vk)

    # Adaptive coverage thresholds (handles faint pre-2008 scans down to 35% horizontal / 14% vertical)
    ys: list[int] = []
    xs: list[int] = []
    for h_frac in (0.48, 0.35, 0.25):
        ys = _bands((horiz > 0).sum(axis=1), W * h_frac, gap=4)
        if len(ys) >= 5:
            break
    for v_frac in (0.20, 0.14, 0.10):
        xs = _bands((vert > 0).sum(axis=0), H * v_frac, gap=4)
        if len(xs) >= 6:
            break

    # Clip vertical lines to horizontal table span
    counts = (horiz > 0).sum(axis=1)
    if ys and counts.max() > 0:
        longest = int(np.argmax(counts))
        pixels = np.flatnonzero(horiz[longest] > 0)
        if len(pixels) >= 2:
            xs = [x for x in xs if int(pixels[0]) - 8 <= x <= int(pixels[-1]) + 8]

    # Relaxed minimum x-boundaries: 6 boundaries = 5 columns (valid narrow pre-2008 Form 20!)
    if len(xs) < 6 or len(ys) < 5 or len(xs) > 56 or len(ys) > 170:
        return None

    # Erase detected gridlines for clean cell OCR
    cleaned_gray = gray.copy()
    grid_mask = cv2.dilate(horiz | vert, np.ones((3, 3), np.uint8)) > 0
    cleaned_gray[grid_mask] = 255
    return {
        "image_bgr": image_bgr,
        "cleaned_gray": cleaned_gray,
        "xs": xs,
        "ys": ys,
        "deskew_degrees": round(angle, 3),
        "n_cols": len(xs) - 1,
        "n_rows": len(ys) - 1,
    }


def compute_cell_blankness(cleaned_gray: np.ndarray, box: tuple[int, int, int, int]) -> dict:
    """Compute deterministic pixel blankness features inside an inset cell crop.

    Ensures genuinely blank paper cells stay `None`/`NULL` and NEVER hallucinate `'0'`.
    Works with pure NumPy even when OpenCV is absent.
    """
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0
    if w <= 4 or h <= 4:
        return {"visual_blank": True, "ink_ratio": 0.0, "max_blob_area": 0, "crop": None}
    mx = max(2, min(6, w // 7))
    my = max(2, min(5, h // 7))
    sub = cleaned_gray[y0 + my : max(y0 + my + 1, y1 - my), x0 + mx : max(x0 + mx + 1, x1 - mx)]
    if sub.size == 0:
        return {"visual_blank": True, "ink_ratio": 0.0, "max_blob_area": 0, "crop": None}

    ink = (sub < 175).astype(np.uint8)
    ink_ratio = float(ink.mean())
    try:
        import cv2

        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        max_area = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_labels > 1 else 0
    except ImportError:
        max_area = int(ink.sum())
    # Strict blank criterion: virtually no ink and no character-sized connected component (>= 5 px)
    visual_blank = ink_ratio < 0.0025 or max_area < 5
    return {
        "visual_blank": visual_blank,
        "ink_ratio": round(ink_ratio, 5),
        "max_blob_area": max_area,
        "crop": None if visual_blank else sub,
    }


def extract_visual_grid_and_cells(
    image_bgr: np.ndarray,
    *,
    force_zero_deg: bool = False,
    rotation_deg: int | None = None,
) -> dict | None:
    """Detect ruled grid at a fixed rotation or best of 0°/90°/270°/180° and mask blank cells."""
    import cv2

    rot_map = {
        0: None,
        90: cv2.ROTATE_90_CLOCKWISE,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
        180: cv2.ROTATE_180,
    }
    if rotation_deg is not None:
        rotations = [(rotation_deg, rot_map.get(rotation_deg))]
    elif force_zero_deg:
        rotations = [(0, None)]
    else:
        rotations = [(0, None), (90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE), (180, cv2.ROTATE_180)]

    best: dict | None = None
    best_score = -1.0

    for deg, code in rotations:
        im_r = image_bgr if code is None else cv2.rotate(image_bgr, code)
        g = _detect_single_orientation_grid(im_r)
        if g is None:
            continue
        aspect_bonus = 1.15 if im_r.shape[1] >= im_r.shape[0] else 1.0
        zero_deg_bonus = 1.05 if deg == 0 else 1.0
        score = float(g["n_cols"] * g["n_rows"]) * aspect_bonus * zero_deg_bonus
        if score > best_score:
            best_score = score
            g["rotation_degrees"] = deg
            best = g
        if rotation_deg is not None or force_zero_deg:
            break

    if best is None:
        return None

    xs, ys = best["xs"], best["ys"]
    cleaned = best["cleaned_gray"]
    cells: list[dict] = []
    for r in range(len(ys) - 1):
        for c in range(len(xs) - 1):
            box = (xs[c], ys[r], xs[c + 1], ys[r + 1])
            info = compute_cell_blankness(cleaned, box)
            cells.append(
                {
                    "row": r,
                    "col": c,
                    "bbox": list(box),
                    "visual_blank": info["visual_blank"],
                    "ink_ratio": info["ink_ratio"],
                    "max_blob_area": info["max_blob_area"],
                    "crop": info["crop"],
                }
            )
    best["cells"] = cells
    return best


def _crop_cell(image: np.ndarray, box: tuple[int, int, int, int], tight: bool = True) -> np.ndarray | None:
    import cv2

    x0, y0, x1, y1 = box
    margin = max(1, min(5, (y1 - y0) // 6, (x1 - x0) // 6))
    crop = image[y0 + margin : y1 - margin, x0 + margin : x1 - margin]
    if not crop.size:
        return None
    if tight:
        ink = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 170).astype("uint8")
        coords = cv2.findNonZero(ink)
        if coords is None:
            return None
        x, y, w, h = cv2.boundingRect(coords)
        crop = crop[y : y + h, x : x + w]
    return cv2.copyMakeBorder(crop, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def _numeric_retry_crops(crop: np.ndarray) -> list[np.ndarray]:
    """Suppress grey scan background and residual border marks in numeric crops."""
    import cv2

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if min(gray.shape) > 10:
        inset = 2 if min(gray.shape) > 20 else 1
        gray = gray[inset:-inset, inset:-inset]
    output = []
    for threshold in (100, 130, 150):
        binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
        coords = cv2.findNonZero((binary < 170).astype("uint8"))
        if coords is None:
            return []
        x, y, w, h = cv2.boundingRect(coords)
        binary = cv2.copyMakeBorder(
            binary[y : y + h, x : x + w], 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255
        )
        output.append(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))
    return output


class PrintedScanCellRecognizer:
    """Standalone 4-way printed-table cell reader (`RapidOCR` + threshold retries + blank guard)."""

    def __init__(self, *, threads: int = 2) -> None:
        self.backend = "rapidocr_4way"
        self.device = "cpu"
        self.threads = threads
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            from rapidocr import RapidOCR
        self._ocr = RapidOCR()

    @classmethod
    def load(cls, *, threads: int = 2) -> PrintedScanCellRecognizer | None:
        try:
            return cls(threads=threads)
        except (ImportError, OSError, RuntimeError):
            return None

    def _recognize_batch(self, crops: list[np.ndarray]) -> tuple[list[str], list[float]]:
        texts: list[str] = []
        scores: list[float] = []
        for crop in crops:
            res, _ = self._ocr(crop, use_det=False, use_cls=False, use_rec=True)
            if res:
                item = res[0]
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    texts.append(str(item[0] or ""))
                    scores.append(float(item[1] or 0.0))
                    continue
            texts.append("")
            scores.append(0.0)
        return texts, scores

    def recognize_grid(
        self,
        grid: dict,
        *,
        max_rows: int | None = None,
        retry_low_conf: bool = True,
    ) -> tuple[list[list[str | None]], list[list[bool]], float, int]:
        import cv2

        nr = grid["n_rows"] if max_rows is None else min(grid["n_rows"], max_rows)
        nc = grid["n_cols"]
        cleaned_bgr = cv2.cvtColor(grid["cleaned_gray"], cv2.COLOR_GRAY2BGR)
        rmat: list[list[str | None]] = [[None] * nc for _ in range(nr)]
        bmask: list[list[bool]] = [[True] * nc for _ in range(nr)]

        crops: list[np.ndarray] = []
        pos: list[tuple[int, int]] = []
        for cell in grid["cells"]:
            r, c = cell["row"], cell["col"]
            if r >= nr:
                continue
            bmask[r][c] = bool(cell["visual_blank"])
            if cell["visual_blank"]:
                continue
            cr = _crop_cell(cleaned_bgr, tuple(cell["bbox"]), tight=True)
            if cr is None:
                bmask[r][c] = True
                continue
            if r < 3 and cr.shape[0] > cr.shape[1] * 1.7:
                cr = cv2.rotate(cr, cv2.ROTATE_90_CLOCKWISE)
            crops.append(cr)
            pos.append((r, c))

        if not crops:
            return rmat, bmask, 0.0, 0

        txts, scores = self._recognize_batch(crops)
        retry_idx: list[int] = []
        for idx, ((r, c), txt, sc) in enumerate(zip(pos, txts, scores)):
            t_clean = " ".join(str(txt or "").split())
            rmat[r][c] = t_clean if t_clean else None
            if (
                retry_low_conf
                and r >= 2
                and c >= 1
                and not (c <= 2 and len(t_clean) >= 6 and any(ch.isalpha() for ch in t_clean))
                and (sc < 0.85 or (t_clean and not re.fullmatch(r"\d{1,5}|-|—", t_clean)))
            ):
                retry_idx.append(idx)

        if retry_low_conf and retry_idx:
            retry_crops: list[np.ndarray] = []
            retry_map: list[int] = []
            for idx in retry_idx:
                for rc in _numeric_retry_crops(crops[idx]):
                    retry_crops.append(rc)
                    retry_map.append(idx)
            if retry_crops:
                r_txts, r_scores = self._recognize_batch(retry_crops)
                best_by_idx: dict[int, tuple[float, str]] = {}
                for r_idx, rt, rsc in zip(retry_map, r_txts, r_scores):
                    rt_c = " ".join(str(rt or "").split())
                    if re.fullmatch(r"\d{1,5}", rt_c) and rsc >= 0.80:
                        prev_best = best_by_idx.get(r_idx)
                        if prev_best is None or rsc > prev_best[0]:
                            best_by_idx[r_idx] = (rsc, rt_c)
                for r_idx, (rsc, rt_c) in best_by_idx.items():
                    rr, cc = pos[r_idx]
                    old_t = rmat[rr][cc] or ""
                    if (not re.fullmatch(r"\d{1,5}", old_t)) or rsc > scores[r_idx] + 0.04:
                        rmat[rr][cc] = rt_c
                        scores[r_idx] = rsc

        pure_ints = sum(
            1
            for r in range(min(nr, len(rmat)))
            for c in range(nc)
            if rmat[r][c] and re.fullmatch(r"\d{1,5}", rmat[r][c])
        )
        mean_conf = float(np.mean(scores)) if scores else 0.0
        return rmat, bmask, mean_conf, pure_ints

    def close(self) -> None:
        return None


def _probe_score(rmat: list[list[str | None]], mean_conf: float, pure_ints: int) -> float:
    import math

    if not rmat or pure_ints < 4:
        return mean_conf * 0.5
    # Reward upright sequential column guide row (1,2,3...) or sequential booth serials (1,2,3...) in col 0
    bonus = 0.0
    for r in rmat[:5]:
        nums = [int(x) for x in r if x and re.fullmatch(r"\d{1,2}", x)]
        if len(nums) >= 5 and nums[:4] == [1, 2, 3, 4]:
            bonus += 0.45
            break
    col0 = [str(r[0] or "").strip() for r in rmat if r]
    if any(col0[i : i + 3] == ["1", "2", "3"] for i in range(max(0, len(col0) - 2))):
        bonus += 0.35
    return mean_conf * math.log1p(pure_ints) + bonus


def recover_unextracted_pdf_pages(
    pdf_path: Path | str,
    existing_pages: list[dict] | None = None,
    cell_recognizer=None,
    *,
    dpi: int = 200,
    max_pages: int | None = None,
) -> list[dict]:
    """Recover tables on zero-page crashes, borderless-text PDFs, and pure-scan PDFs.

    Never overwrites immutable source files; returns a complete list of `pages.json`-compatible
    page dicts suitable for saving to an additive `form20former_pages.json` sidecar.
    """
    import cv2
    import pymupdf

    existing_by_p = {int(p.get("page", i + 1)): p for i, p in enumerate(existing_pages or [])}
    doc = pymupdf.open(str(pdf_path))
    out_pages: list[dict] = []
    cached_doc_rot: int | None = None
    is_printed_rec = isinstance(cell_recognizer, PrintedScanCellRecognizer)
    eff_dpi = dpi if is_printed_rec else min(dpi, 150)

    try:
        total = len(doc) if max_pages is None else min(len(doc), max_pages)
        for pi in range(total):
            pno = pi + 1
            prev = existing_by_p.get(pno)
            if prev and prev.get("tables"):
                out_pages.append(prev)
                continue

            page = doc[pi]
            txt = page.get_text("text") or ""
            # 1) Try native coordinate-stream virtual grid first (zero OCR noise!)
            coord_tables = extract_coordinate_stream_tables(pdf_path, pi) if len(txt.strip()) >= 40 else []
            if coord_tables:
                out_pages.append(
                    {
                        "page": pno,
                        "text": txt,
                        "tables": coord_tables,
                        "extraction_notes": [{"check": "recovered_via_coordinate_stream_virtual_grid", "page": pno}],
                    }
                )
                continue

            # 2) Printed scan -> 4-way orientation probe + RapidOCR PP-OCRv5 + blank guard
            if is_printed_rec:
                pix = page.get_pixmap(dpi=eff_dpi, colorspace=pymupdf.csGRAY)
                img_gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                grid: dict | None = None
                rows_mat: list[list[str | None]] = []
                blank_mask: list[list[bool]] = []
                mean_conf = 0.0

                if cached_doc_rot is not None:
                    g_try = extract_visual_grid_and_cells(img_gray, rotation_deg=cached_doc_rot)
                    if g_try is not None:
                        rm, bm, mc, pi_cnt = cell_recognizer.recognize_grid(g_try, retry_low_conf=True)
                        if mc >= 0.78 and pi_cnt >= 10:
                            grid, rows_mat, blank_mask, mean_conf = g_try, rm, bm, mc

                if grid is None:
                    best_tuple: tuple[float, dict, int] | None = None
                    for deg in (0, 90, 270, 180):
                        g_cand = extract_visual_grid_and_cells(img_gray, rotation_deg=deg)
                        if g_cand is None:
                            continue
                        p_rm, _, p_mc, p_ints = cell_recognizer.recognize_grid(g_cand, max_rows=8, retry_low_conf=False)
                        sc = _probe_score(p_rm, p_mc, p_ints)
                        if best_tuple is None or sc > best_tuple[0]:
                            best_tuple = (sc, g_cand, deg)
                        if deg == 0 and p_mc >= 0.90 and p_ints >= 24 and sc >= 3.2:
                            break
                    if best_tuple is not None:
                        _, grid, win_deg = best_tuple
                        cached_doc_rot = win_deg
                        rows_mat, blank_mask, mean_conf, _ = cell_recognizer.recognize_grid(grid, retry_low_conf=True)

                if grid is not None:
                    n_r, n_c = grid["n_rows"], grid["n_cols"]
                    ys, xs = grid["ys"], grid["xs"]
                    row_bboxes = [[float(xs[0]), float(ys[r]), float(xs[-1]), float(ys[r + 1])] for r in range(n_r)]
                    out_pages.append(
                        {
                            "page": pno,
                            "text": txt,
                            "tables": [
                                {
                                    "rows": rows_mat,
                                    "row_bboxes": row_bboxes,
                                    "visual_blank_mask": blank_mask,
                                    "extraction_method": "form20former_printed_4way_grid_v2",
                                }
                            ],
                            "extraction_notes": [
                                {
                                    "check": "recovered_via_form20former_printed_4way_grid",
                                    "page": pno,
                                    "rotation_degrees": grid["rotation_degrees"],
                                    "deskew_degrees": grid["deskew_degrees"],
                                    "mean_ocr_conf": round(mean_conf, 4),
                                    "n_rows": n_r,
                                    "n_cols": n_c,
                                }
                            ],
                        }
                    )
                    continue

            # 3) Fallback: Form20VisualCellNetV2 neural cell reader
            elif cell_recognizer is not None:
                pix = page.get_pixmap(dpi=eff_dpi, colorspace=pymupdf.csGRAY)
                img_gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                grid = extract_visual_grid_and_cells(img_gray)
                if grid is not None:
                    def _recognize_grid(g_obj: dict) -> tuple[list[list[str | None]], list[list[bool]], list[int]]:
                        nr, nc = g_obj["n_rows"], g_obj["n_cols"]
                        rmat: list[list[str | None]] = [[None] * nc for _ in range(nr)]
                        bmask: list[list[bool]] = [[True] * nc for _ in range(nr)]
                        items = []
                        for cell in g_obj["cells"]:
                            r, c = cell["row"], cell["col"]
                            bmask[r][c] = bool(cell["visual_blank"])
                            if not cell["visual_blank"] and cell["crop"] is not None:
                                crop = cell["crop"]
                                if r < 3 and crop.shape[0] > crop.shape[1] * 1.6:
                                    crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                                items.append((r, c, crop))
                        orients: list[int] = []
                        if items:
                            preds = cell_recognizer.recognize_batch([x[2] for x in items])
                            for (r, c, _), pred in zip(items, preds):
                                if pred.get("is_blank"):
                                    rmat[r][c] = None
                                    bmask[r][c] = True
                                else:
                                    val = (pred.get("text") or "").strip()
                                    rmat[r][c] = val if val else None
                                    ori_v = pred.get("orient_deg")
                                    if r >= 2 and isinstance(ori_v, int):
                                        orients.append(int(ori_v))
                        return rmat, bmask, orients

                    rows_mat, blank_mask, body_orients = _recognize_grid(grid)
                    if len(body_orients) >= 15:
                        from collections import Counter

                        dom_ori, dom_cnt = Counter(body_orients).most_common(1)[0]
                        if dom_ori in (90, 180, 270) and dom_cnt / len(body_orients) >= 0.55:
                            undo_code = {
                                90: cv2.ROTATE_90_COUNTERCLOCKWISE,
                                180: cv2.ROTATE_180,
                                270: cv2.ROTATE_90_CLOCKWISE,
                            }[dom_ori]
                            rot_bgr = cv2.rotate(grid["image_bgr"], undo_code)
                            grid2 = extract_visual_grid_and_cells(rot_bgr, force_zero_deg=True)
                            if grid2 is not None:
                                grid2["rotation_degrees"] = (grid["rotation_degrees"] + (360 - dom_ori)) % 360
                                grid = grid2
                                rows_mat, blank_mask, _ = _recognize_grid(grid)
                    n_r, n_c = grid["n_rows"], grid["n_cols"]
                    ys = grid["ys"]
                    xs = grid["xs"]
                    row_bboxes = [[float(xs[0]), float(ys[r]), float(xs[-1]), float(ys[r + 1])] for r in range(n_r)]
                    out_pages.append(
                        {
                            "page": pno,
                            "text": txt,
                            "tables": [
                                {
                                    "rows": rows_mat,
                                    "row_bboxes": row_bboxes,
                                    "visual_blank_mask": blank_mask,
                                    "extraction_method": "form20former_visual_grid_v2",
                                }
                            ],
                            "extraction_notes": [
                                {
                                    "check": "recovered_via_form20former_visual_grid",
                                    "page": pno,
                                    "rotation_degrees": grid["rotation_degrees"],
                                    "deskew_degrees": grid["deskew_degrees"],
                                    "n_rows": n_r,
                                    "n_cols": n_c,
                                }
                            ],
                        }
                    )
                    continue

            out_pages.append(prev or {"page": pno, "text": txt, "tables": [], "extraction_notes": []})
    finally:
        doc.close()
    return out_pages
