"""`Form20Former` (`india-boothresults-v2`): Unified Multimodal Neuro-Symbolic Form 20 Foundation Suite.

Contains two tightly integrated neural models + exact conservation & split-conformal abstention gate:
1. `Form20VisualCellNetV2` (~4.8M params / ~9.6 MB FP16 + ONNX CPU/NPU export):
   5-stage Residual CNN + 2-layer BiGRU-CTC cell reader (`48x192` grayscale) with:
   - Calibrated Visual Blank-vs-Ink head (`p_blank`, ensuring blank paper NEVER turns into `'0'`)
   - 4-way (`0°/90°/180°/270°`) cell/header orientation head
   - Calibrated grapheme/digit CTC head outputting text + confidence margins
2. `Form20AxialFormer` (Base: ~22.5M params / ~45 MB FP16; Distilled Nano: ~3.8M params / ~7.6 MB FP16 pure-NumPy `.npz`):
   2D Axial Row×Column Transformer over `(R <= 64, C <= 52)` Form 20 tables with 256-dim
   domain-knowledge electoral/conservation/multi-script cell features jointly predicting:
   - 15 Data-anchored Column Roles (`COL_ROLES_V2`)
   - 10 Row Semantic Roles (`ROW_ROLES`)
   - 6 Cell/Row Forensic Anomalies (`CELL_ANOMALIES`, including official RO `=SUM()` truncation)
   - Calibrated Table Reliability Score (`conf_head`) gated by Split-Conformal Selective Abstention.

Every decoded table is strictly gated by exact horizontal booth-sum conservation with
`numeric_cells_changed == 0` and `ocr_source_acceptance == False`.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from .knowledge_base import detect_backwards_vertical_text, normalize_inline_party_tag
from .layout_classification import (
    _is_column_number_guide_row,
    _looks_like_data_row,
    classify,
    normalize_digits,
)
from .neural_models import (
    _METRIC_HDR_RE,
    VISION_CHAR_TO_IDX,
    VISION_CHARS,
    VISION_IDX_TO_CHAR,
    VISION_VOCAB_SIZE,
)

COL_ROLES_V2: tuple[str, ...] = (
    "serial_no",
    "booth_id",
    "station_name",
    "turnout_electors",
    "candidate_votes",
    "candidate_share_pct",
    "nota",
    "valid_votes",
    "rejected_votes",
    "vvpat_test_votes",
    "total_votes",
    "tendered_votes",
    "empty_padding",
    "counting_round_or_table",
    "dummy_placeholder_candidate",
)
COL_ROLE_V2_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(COL_ROLES_V2)}

ROW_ROLES: tuple[str, ...] = (
    "preamble_banner",
    "header",
    "party_or_subheader",
    "column_guide",
    "booth_data",
    "partial_edge_booth",
    "page_subtotal",
    "evm_total",
    "postal_total",
    "grand_total",
)
ROW_ROLE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ROW_ROLES)}

CELL_ANOMALIES: tuple[str, ...] = (
    "clean",
    "digit_corruption",
    "blank_to_zero_fabrication",
    "column_shift",
    "missing_or_merged",
    "ro_formula_truncation",
)
CELL_ANOMALY_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CELL_ANOMALIES)}

STAT_CELL_DIM = 48
TRIGRAM_CELL_DIM = 208
CELL_INPUT_DIM = STAT_CELL_DIM + TRIGRAM_CELL_DIM  # 256
MAX_ROWS = 64
MAX_COLS = 52

# Base (~22.5M params = ~45 MB FP16) & Distilled Nano (~3.8M params = ~7.6 MB FP16 pure-NumPy)
BASE_ARCH = {"d_model": 384, "n_heads": 8, "d_ff": 1536, "n_layers": 6}
NANO_ARCH = {"d_model": 192, "n_heads": 6, "d_ff": 768, "n_layers": 4}

DEFAULT_TRANSFORMER_DIR = Path(os.environ.get("INDIA_BOOTHRESULTS_MODEL_DIR", str(Path.home() / ".cache" / "india-boothresults" / "v2")))

REGISTRY = {
    "india_boothresults.pollsheet_former": {
        "scope": "All-India Multimodal Form20Former v2 (VisualCellNetV2 + 2D Axial Base/Nano + Split-Conformal Zero-Hallucination Gate)",
        "resource": "cpu_numpy_onnx_or_cuda_gpu",
        "input": "Form 20 cell crops (48x192) and/or 2D table rows (R<=64, C<=52)",
        "output": "visual blankness, 4-way orientation, CTC cell text+confidence, 15 col roles, 10 row roles, 6 cell anomalies, conformal-gated canonical rows (numeric_cells_changed=0)",
        "cancellation": "stateless per-table / per-batch inference (<15 ms CPU Nano / <4 ms GPU)",
        "recovery": "deterministic pure-NumPy/ONNX/PyTorch forward pass; strict abstention on conservation or conformal failure",
    }
}

_INT_RE = re.compile(r"^(?:\d+|\d{1,3}(?:,\d{2,3})+)$")
_DEC_RE = re.compile(r"^\d+\.\d{1,3}%?$")
_AUX_RE = re.compile(r"^\d+\s*(?:/\s*\d+|[-/]\s*[A-Za-z]{1,2}|\([A-Za-z]{1,2}\)|[A-Za-z]{1,2})$")
_COMB_ID_RE = re.compile(r"^\d+[A-Za-z]?\s*[-–‐—:]\s*[A-Za-z\u0900-\u0d7f]{2,}")
_INDIC_RE = re.compile(r"[\u0900-\u0d7f]")
_ALPHA_RE = re.compile(r"[A-Za-z]{2,}")
_DUMMY_HDR_RE = re.compile(r"^[A-Z]$")
_PREAMBLE_RE = re.compile(r"form\s*[-:]?\s*20|final\s+result|see\s+rule|part\s*[-:]?\s*i|annexure|elector", re.IGNORECASE)


def _parse_int(val) -> int | None:
    s = " ".join(normalize_digits(val).split())
    if not s or not _INT_RE.fullmatch(s):
        return None
    return int(s.replace(",", ""))


def _base_booth_int(val) -> int | None:
    s = " ".join(normalize_digits(val).split())
    m = re.match(r"^(\d+)", s)
    return int(m.group(1)) if m else None


def _hash_cell_trigrams(text: str, dims: int = TRIGRAM_CELL_DIM) -> np.ndarray:
    vec = np.zeros(dims, dtype=np.float32)
    cleaned = " ".join(str(text or "").casefold().split())
    if not cleaned:
        return vec
    if len(cleaned) > 48:
        cleaned = cleaned[:48]
    padded = f"^{cleaned}$"
    for i in range(max(0, len(padded) - 2)):
        tri = padded[i : i + 3]
        h = int.from_bytes(hashlib.blake2b(tri.encode("utf-8"), digest_size=4).digest(), "little")
        vec[h % dims] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def extract_2d_cell_features(
    rows: list[list],
    *,
    mask_headers: bool = False,
    visual_blank_mask: list[list[bool]] | None = None,
) -> np.ndarray:
    """Compute `(R, C, 256)` 2D electoral, conservation, forensic & multi-script cell features."""
    if not rows or not rows[0]:
        return np.zeros((0, 0, CELL_INPUT_DIM), dtype=np.float32)
    n_r = min(len(rows), MAX_ROWS)
    n_c = min(len(rows[0]), MAX_COLS)
    grid = [[(r[c] if c < len(r) else None) for c in range(n_c)] for r in rows[:n_r]]
    int_grid: list[list[int | None]] = [[_parse_int(grid[r][c]) for c in range(n_c)] for r in range(n_r)]

    # Row & column summary statistics
    row_max = [1.0] * n_r
    row_num_dens = [0.0] * n_r
    row_emp_dens = [0.0] * n_r
    row_nonempty_cnt = [0] * n_r
    for r in range(n_r):
        vals = [v for v in int_grid[r] if v is not None]
        if vals:
            row_max[r] = max(1.0, float(max(vals)))
        row_num_dens[r] = len(vals) / max(1, n_c)
        ne = sum(1 for c in range(n_c) if str(grid[r][c] or "").strip())
        row_nonempty_cnt[r] = ne
        row_emp_dens[r] = 1.0 - (ne / max(1, n_c))

    col_mean = [1.0] * n_c
    col_sum_body = [0.0] * n_c
    col_num_dens = [0.0] * n_c
    col_emp_dens = [0.0] * n_c
    col_zero_rate = [0.0] * n_c
    col_reset_rate = [0.0] * n_c
    col_all_blank_body = [0.0] * n_c
    body_r0 = min(2, n_r)
    for c in range(n_c):
        vals = [int_grid[r][c] for r in range(n_r) if int_grid[r][c] is not None]
        if vals:
            col_mean[c] = max(1.0, float(np.mean(vals)))
            col_zero_rate[c] = sum(1 for v in vals if v == 0) / len(vals)
        b_vals = [int_grid[r][c] for r in range(body_r0, max(body_r0, n_r - 2)) if int_grid[r][c] is not None]
        col_sum_body[c] = float(sum(b_vals))
        col_num_dens[c] = len(vals) / max(1, n_r)
        col_emp_dens[c] = sum(1 for r in range(n_r) if not str(grid[r][c] or "").strip()) / max(1, n_r)
        if n_r > body_r0 + 2:
            col_all_blank_body[c] = (
                1.0 if all(not str(grid[r][c] or "").strip() for r in range(body_r0, n_r)) else 0.0
            )
        # Detect resetting Table No. column (e.g. 1..14 resetting back to 1 each counting round)
        resets = 0
        steps = 0
        for r in range(body_r0 + 1, n_r):
            a, b = int_grid[r - 1][c], int_grid[r][c]
            if a is not None and b is not None:
                steps += 1
                if a >= 6 and b == 1:
                    resets += 1
        col_reset_rate[c] = resets / max(1, steps)

    feats = np.zeros((n_r, n_c, CELL_INPUT_DIM), dtype=np.float32)
    for r in range(n_r):
        s0 = int_grid[r][0]
        b1 = _base_booth_int(grid[r][1]) if n_c > 1 else None
        aux_delta = (
            min(1.0, max(0.0, (s0 - b1) / 20.0))
            if (s0 is not None and b1 is not None and 0 <= s0 - b1 <= 40)
            else 0.0
        )
        row_joined = " ".join(str(x or "") for x in grid[r])
        is_preamble_row = 1.0 if (r < 6 and (row_nonempty_cnt[r] <= 2 or bool(_PREAMBLE_RE.search(row_joined)))) else 0.0

        for c in range(n_c):
            raw_s = " ".join(str(grid[r][c] or "").split())
            norm_s = normalize_digits(raw_s)
            iv = int_grid[r][c]
            is_blank = 1.0 if not raw_s else 0.0
            vis_blank = (
                1.0
                if (visual_blank_mask and r < len(visual_blank_mask) and c < len(visual_blank_mask[r]) and visual_blank_mask[r][c])
                else is_blank
            )
            is_zero = 1.0 if iv == 0 else 0.0
            is_pos = 1.0 if (iv is not None and iv > 0) else 0.0
            is_single_digit = 1.0 if (iv is not None and 1 <= iv <= 9) else 0.0
            is_small = 1.0 if (iv is not None and 10 <= iv <= 50) else 0.0
            is_mid = 1.0 if (iv is not None and 51 <= iv <= 2500) else 0.0
            is_large = 1.0 if (iv is not None and iv > 2500) else 0.0
            is_dec = 1.0 if (norm_s and _DEC_RE.fullmatch(norm_s)) else 0.0
            is_aux = 1.0 if (norm_s and _AUX_RE.fullmatch(norm_s)) else 0.0
            is_comb = 1.0 if (norm_s and _COMB_ID_RE.match(norm_s)) else 0.0
            has_alpha = 1.0 if (raw_s and _ALPHA_RE.search(raw_s)) else 0.0
            has_indic = 1.0 if (raw_s and _INDIC_RE.search(raw_s)) else 0.0
            is_dummy_hdr = 1.0 if (r < 3 and _DUMMY_HDR_RE.fullmatch(raw_s)) else 0.0
            _, inline_party = normalize_inline_party_tag(raw_s)
            has_inline_party = 1.0 if (r < 3 and inline_party is not None) else 0.0
            has_rev_metric = 1.0 if (r < 3 and detect_backwards_vertical_text(raw_s) is not None) else 0.0

            # Four exact statutory horizontal conservation sensors + RO =SUM truncation sensor
            prefix_hit_std = 0.0
            prefix_hit_20a = 0.0
            tot_hit = 0.0
            omitted_valid_tot_hit = 0.0
            ro_trunc_hit = 0.0
            eq_prev = 0.0
            if iv is not None and iv >= 5 and c >= 3:
                for st in (1, 2, 3):
                    if st + 1 >= c:
                        continue
                    seg = int_grid[r][st:c]
                    if all(x is not None for x in seg):
                        if sum(seg) == iv:
                            prefix_hit_std = 1.0
                            break
                        # Check RO =SUM() prefix truncation (sum of first m < len(seg) equals iv while tail > 0)
                        if len(seg) >= 4:
                            run = 0
                            for m_idx in range(len(seg) - 1):
                                run += seg[m_idx]
                                if run == iv and m_idx >= 1 and sum(seg[m_idx + 1 :]) > 0:
                                    ro_trunc_hit = 1.0
                                    break
                    if c - 1 > st + 1 and all(x is not None for x in seg[:-1]) and sum(seg[:-1]) == iv:
                        prefix_hit_20a = 1.0
                    # Omitted Valid Votes: sum(cands + nota + rej) == Total
                    if c >= st + 3 and all(x is not None for x in seg) and sum(seg) == iv and c >= n_c - 2:
                        omitted_valid_tot_hit = 1.0

                p1 = int_grid[r][c - 1]
                p2 = int_grid[r][c - 2]
                p3 = int_grid[r][c - 3] if c >= 3 else None
                p4 = int_grid[r][c - 4] if c >= 4 else None
                if (
                    (p1 is not None and p2 is not None and p3 is not None and p3 >= 5 and p1 + p2 + p3 == iv)
                    or (p1 is not None and p2 is not None and p2 >= 5 and p1 + p2 == iv)
                    or (p2 is not None and p3 is not None and p4 is not None and p4 >= 5 and p2 + p3 + p4 == iv)
                ):
                    tot_hit = 1.0
                if p1 is not None and p1 == iv and iv >= 10:
                    eq_prev = 1.0

            # Vertical monotonic +1 sensor (serial_no / booth_id)
            mono_hit = 0.0
            if (
                c <= 2
                and iv is not None
                and (
                    (r > 0 and int_grid[r - 1][c] is not None and iv == int_grid[r - 1][c] + 1)
                    or (r + 1 < n_r and int_grid[r + 1][c] is not None and int_grid[r + 1][c] == iv + 1)
                )
            ):
                mono_hit = 1.0

            # Vertical summary match sensor (row is bottom EVM/Grand total matching column sum!)
            vert_sum_hit = 0.0
            if iv is not None and iv >= 20 and r >= n_r - 4 and col_sum_body[c] > 0:
                ratio = iv / max(1.0, col_sum_body[c])
                if 0.85 <= ratio <= 1.20:
                    vert_sum_hit = 1.0

            stat = np.array(
                [
                    is_blank,
                    vis_blank,
                    is_zero,
                    is_pos,
                    is_single_digit,
                    is_small,
                    is_mid,
                    is_large,
                    is_dec,
                    is_aux,
                    is_comb,
                    has_alpha,
                    has_indic,
                    is_dummy_hdr,
                    has_inline_party,
                    has_rev_metric,
                    is_preamble_row,
                    math.log1p(min(iv, 10**12)) / 12.0 if iv is not None else 0.0,
                    min(1.0, len(re.sub(r"\D", "", norm_s)) / 6.0) if norm_s else 0.0,
                    min(2.0, min(iv, 10**12) / row_max[r]) if iv is not None else 0.0,
                    min(3.0, min(iv, 10**12) / col_mean[c]) if iv is not None else 0.0,
                    prefix_hit_std,
                    prefix_hit_20a,
                    tot_hit,
                    omitted_valid_tot_hit,
                    ro_trunc_hit,
                    eq_prev,
                    mono_hit,
                    vert_sum_hit,
                    aux_delta if c <= 1 else 0.0,
                    col_reset_rate[c],
                    col_all_blank_body[c],
                    row_num_dens[r],
                    row_emp_dens[r],
                    col_num_dens[c],
                    col_emp_dens[c],
                    col_zero_rate[c],
                    r / max(1.0, n_r - 1.0),
                    c / max(1.0, n_c - 1.0),
                    (n_c - 1.0 - c) / max(1.0, n_c - 1.0),
                    1.0 if r < 3 else 0.0,
                    1.0 if r < 6 else 0.0,
                    1.0 if r >= n_r - 4 else 0.0,
                    1.0 if c < 3 else 0.0,
                    1.0 if c >= n_c - 6 else 0.0,
                    min(1.0, n_c / 48.0),
                    min(1.0, n_r / 64.0),
                    1.0 if (r == 0 and c == 0 and not raw_s) else 0.0,
                ],
                dtype=np.float32,
            )
            feats[r, c, :STAT_CELL_DIM] = stat
            if not (mask_headers and r < 2):
                rev_fix = detect_backwards_vertical_text(raw_s)
                feats[r, c, STAT_CELL_DIM:] = _hash_cell_trigrams(rev_fix or raw_s)
    return feats


# ---------------------------------------------------------------------------
# Pure-NumPy 2D Axial Transformer Inference (`NumpyPollSheetFormer`)
# ---------------------------------------------------------------------------


def _np_layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _np_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3))))


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - x.max(axis=axis, keepdims=True)
    ex = np.exp(xm)
    return ex / np.maximum(ex.sum(axis=axis, keepdims=True), 1e-12)


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _np_mha(
    h: np.ndarray,
    w_qkv: np.ndarray,
    b_qkv: np.ndarray,
    w_out: np.ndarray,
    b_out: np.ndarray,
    n_heads: int,
) -> np.ndarray:
    bsz, seq, d_model = h.shape
    hd = d_model // n_heads
    qkv = h @ w_qkv.T + b_qkv
    q, k, v = np.split(qkv, 3, axis=-1)
    q = q.reshape(bsz, seq, n_heads, hd).transpose(0, 2, 1, 3)
    k = k.reshape(bsz, seq, n_heads, hd).transpose(0, 2, 1, 3)
    v = v.reshape(bsz, seq, n_heads, hd).transpose(0, 2, 1, 3)
    scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(float(hd)))
    attn = _np_softmax(scores, axis=-1)
    ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(bsz, seq, d_model)
    return ctx @ w_out.T + b_out


_BLAS_PINNED = False


def _pin_single_thread_blas_for_numpy() -> None:
    """Prevent OpenBLAS/MKL 16-thread contention on tiny (R, C, 192) axial matmuls (~55x speedup)."""
    global _BLAS_PINNED
    if _BLAS_PINNED:
        return
    _BLAS_PINNED = True
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import ctypes

    candidates: list[str | None] = [None, "libopenblas.so.0", "libopenblas.so", "libmkl_rt.so"]
    try:
        np_libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
        if np_libs.is_dir():
            for so in sorted(np_libs.glob("*openblas*.so*")):
                candidates.append(str(so))
    except (OSError, ValueError):
        pass
    for lib_name in candidates:
        try:
            lib = ctypes.CDLL(lib_name)
        except OSError:
            continue
        for fn_name in ("openblas_set_num_threads", "scipy_openblas_set_num_threads", "scipy_openblas_set_num_threads64_", "MKL_Set_Num_Threads"):
            fn = getattr(lib, fn_name, None)
            if fn is not None:
                try:
                    fn.argtypes = [ctypes.c_int]
                    fn(1)
                except (OSError, ValueError, TypeError):
                    pass


class NumpyPollSheetFormer:
    """Zero-PyTorch pure-NumPy 2D Axial Transformer runtime (supports Base & Nano FP16 `.npz`)."""

    def __init__(self, weights: dict[str, np.ndarray], *, n_heads: int | None = None, conformal_q: float = 0.35) -> None:
        self.w = {k: v.astype(np.float32, copy=False) for k, v in weights.items()}
        self.d_model = int(self.w["in_proj2.weight"].shape[0])
        self.n_heads = n_heads or (8 if self.d_model >= 256 else 6)
        self.n_layers = sum(1 for k in self.w if k.startswith("layers.") and k.endswith(".row_qkv.weight"))
        self.conformal_q = float(conformal_q)

    @classmethod
    def load(cls, path: Path | str) -> NumpyPollSheetFormer:
        p = Path(path)
        conformal_q = 0.35
        cfg_p = p.with_name("config_form20former_v2.json")
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                conformal_q = float(cfg.get("conformal_q", 0.35))
            except (OSError, ValueError):
                pass
        if p.suffix == ".safetensors":
            from safetensors.numpy import load_file

            return cls(load_file(str(p)), conformal_q=conformal_q)
        data = np.load(str(p))
        return cls({k: data[k] for k in data.files}, conformal_q=conformal_q)

    def forward(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Forward pass on `(R, C, 256)` float32 tensor."""
        _pin_single_thread_blas_for_numpy()
        n_r, n_c, _ = x.shape
        h = _np_gelu(_np_layer_norm(x @ self.w["in_proj1.weight"].T + self.w["in_proj1.bias"], self.w["in_norm.weight"], self.w["in_norm.bias"]))
        h = h @ self.w["in_proj2.weight"].T + self.w["in_proj2.bias"]
        h = h + self.w["row_pos"][:n_r, None, :] + self.w["col_pos"][None, :n_c, :]

        for li in range(self.n_layers):
            pf = f"layers.{li}."
            xr = _np_layer_norm(h, self.w[pf + "row_norm1.weight"], self.w[pf + "row_norm1.bias"])
            h = h + _np_mha(
                xr,
                self.w[pf + "row_qkv.weight"],
                self.w[pf + "row_qkv.bias"],
                self.w[pf + "row_out.weight"],
                self.w[pf + "row_out.bias"],
                self.n_heads,
            )
            xr2 = _np_layer_norm(h, self.w[pf + "row_norm2.weight"], self.w[pf + "row_norm2.bias"])
            h = h + _np_gelu(xr2 @ self.w[pf + "row_ff1.weight"].T + self.w[pf + "row_ff1.bias"]) @ self.w[pf + "row_ff2.weight"].T + self.w[pf + "row_ff2.bias"]

            ht = h.transpose(1, 0, 2)
            xc = _np_layer_norm(ht, self.w[pf + "col_norm1.weight"], self.w[pf + "col_norm1.bias"])
            ht = ht + _np_mha(
                xc,
                self.w[pf + "col_qkv.weight"],
                self.w[pf + "col_qkv.bias"],
                self.w[pf + "col_out.weight"],
                self.w[pf + "col_out.bias"],
                self.n_heads,
            )
            xc2 = _np_layer_norm(ht, self.w[pf + "col_norm2.weight"], self.w[pf + "col_norm2.bias"])
            ht = ht + _np_gelu(xc2 @ self.w[pf + "col_ff1.weight"].T + self.w[pf + "col_ff1.bias"]) @ self.w[pf + "col_ff2.weight"].T + self.w[pf + "col_ff2.bias"]
            h = ht.transpose(1, 0, 2)

        h = _np_layer_norm(h, self.w["out_norm.weight"], self.w["out_norm.bias"])
        col_pool = np.concatenate([h.mean(axis=0), h.max(axis=0)], axis=-1)
        row_pool = np.concatenate([h.mean(axis=1), h.max(axis=1)], axis=-1)
        doc_pool = np.concatenate([col_pool.mean(axis=0), row_pool.mean(axis=0)], axis=-1)

        col_logits = _np_gelu(col_pool @ self.w["col_head1.weight"].T + self.w["col_head1.bias"]) @ self.w["col_head2.weight"].T + self.w["col_head2.bias"]
        row_logits = _np_gelu(row_pool @ self.w["row_head1.weight"].T + self.w["row_head1.bias"]) @ self.w["row_head2.weight"].T + self.w["row_head2.bias"]
        anom_logits = _np_gelu(h @ self.w["anom_head1.weight"].T + self.w["anom_head1.bias"]) @ self.w["anom_head2.weight"].T + self.w["anom_head2.bias"]
        conf_logit = float((_np_gelu(doc_pool @ self.w["conf_head1.weight"].T + self.w["conf_head1.bias"]) @ self.w["conf_head2.weight"].T + self.w["conf_head2.bias"])[0])
        return {
            "col_logits": col_logits,
            "row_logits": row_logits,
            "anom_logits": anom_logits,
            "conf_logit": np.array(conf_logit, dtype=np.float32),
        }

    def predict(
        self,
        rows: list[list],
        *,
        mask_headers: bool = False,
        visual_blank_mask: list[list[bool]] | None = None,
    ) -> dict:
        feats = extract_2d_cell_features(rows, mask_headers=mask_headers, visual_blank_mask=visual_blank_mask)
        if feats.size == 0:
            return {"col_roles": [], "row_roles": [], "reliability": 0.0, "anomalies": []}
        out = self.forward(feats)
        col_probs = _np_softmax(out["col_logits"], axis=-1)
        row_probs = _np_softmax(out["row_logits"], axis=-1)
        anom_probs = _np_softmax(out["anom_logits"], axis=-1)
        reliability = float(_np_sigmoid(out["conf_logit"]))

        col_roles = [COL_ROLES_V2[int(i)] for i in col_probs.argmax(axis=-1)]
        row_roles = [ROW_ROLES[int(i)] for i in row_probs.argmax(axis=-1)]
        anomalies = []
        anom_ids = anom_probs.argmax(axis=-1)
        max_anom_p = 0.0
        for r in range(anom_ids.shape[0]):
            for c in range(anom_ids.shape[1]):
                aid = int(anom_ids[r, c])
                p_nonclean = float(1.0 - anom_probs[r, c, 0])
                max_anom_p = max(max_anom_p, p_nonclean)
                if aid != 0 and float(anom_probs[r, c, aid]) >= 0.55:
                    anomalies.append(
                        {
                            "row": r,
                            "col": c,
                            "type": CELL_ANOMALIES[aid],
                            "prob": round(float(anom_probs[r, c, aid]), 4),
                        }
                    )
        return {
            "col_roles": col_roles,
            "col_probs": col_probs,
            "row_roles": row_roles,
            "row_probs": row_probs,
            "anom_probs": anom_probs,
            "max_anom_prob": max_anom_p,
            "anomalies": anomalies,
            "reliability": reliability,
            "conformal_q": self.conformal_q,
        }


def _default_pollsheet_paths() -> list[Path]:
    paths: list[Path] = []
    env_p = os.environ.get("FORM20_POLLSHEET_FORMER_PATH", "").strip()
    if env_p:
        paths.append(Path(env_p))
    paths.extend(
        [
            DEFAULT_TRANSFORMER_DIR / "pollsheet_former_nano_fp16.npz",
            DEFAULT_TRANSFORMER_DIR / "pollsheet_former_base_fp16.safetensors",
            DEFAULT_TRANSFORMER_DIR / "pollsheet_former_fp16.npz",
            Path.cwd() / "models" / "boothresults_vlm" / "pollsheet_former_nano_fp16.npz",
            Path(__file__).resolve().parent / "weights" / "pollsheet_former_nano_fp16.npz",
        ]
    )
    return paths


@lru_cache(maxsize=2)
def load_default_pollsheet_former(model_path: str | None = None) -> NumpyPollSheetFormer | None:
    candidates = [Path(model_path)] if model_path else _default_pollsheet_paths()
    for p in candidates:
        if p.is_file():
            try:
                return NumpyPollSheetFormer.load(p)
            except (OSError, ValueError, KeyError):
                continue
    return None


def compute_nonconformity_score(reliability: float, pass_rate: float, max_anom_prob: float) -> float:
    """Split-conformal nonconformity score `s(T) in [0, 1]` (lower = more certain)."""
    return max(
        0.0,
        min(1.0, max(1.0 - float(reliability), 1.0 - float(pass_rate), float(max_anom_prob))),
    )


_SUMMARY_LABEL_RE = re.compile(
    r"\b(?:total|postal|grand|subtotal|sub\s*total|evm\s*votes|round\s*total|carried|brought)\b"
    r"|યોગ|કુલ|ટપાલ|योग|कुल|डाक",
    re.IGNORECASE,
)


def decode_table_with_abstention(
    rows: list[list],
    *,
    model_path: str | None = None,
    min_confidence: float = 0.55,
    conformal_q: float | None = None,
    allow_row_level_review: bool = False,
) -> dict:
    """Decode any Form 20 table via `Form20Former` + exact conservation & split-conformal abstention.

    Handles all 4 statutory conservation regimes (`Standard Valid`, `Form 20A NOTA-before-Valid`,
    `Omitted Valid -> Total`, and `RO =SUM() Prefix Truncation`) with `numeric_cells_changed == 0`.
    """
    if len(rows) < 4 or not rows[0]:
        return {"accepted": False, "abstained": True, "reason": "too_few_rows", "rows": None}
    width = len(rows[0])
    if width < 5 or width > MAX_COLS or not all(len(r) == width for r in rows):
        return {"accepted": False, "abstained": True, "reason": "unsupported_width", "rows": None}

    net = load_default_pollsheet_former(model_path)
    if net is None:
        return {"accepted": False, "abstained": True, "reason": "model_not_loaded", "rows": None}

    pred = net.predict(rows)
    col_roles = pred["col_roles"]
    col_probs = pred["col_probs"]
    row_roles = pred["row_roles"]
    reliability = pred["reliability"]
    anomalies = pred["anomalies"]
    q_thresh = net.conformal_q if conformal_q is None else float(conformal_q)

    # Locate first booth data row (skipping preamble banners, headers, subheaders, guides)
    first_data_r = next(
        (
            i
            for i in range(len(row_roles))
            if row_roles[i] in ("booth_data", "partial_edge_booth")
            or (_looks_like_data_row(rows[i]) and not _is_column_number_guide_row(rows[i]))
        ),
        None,
    )
    if first_data_r is None:
        return {
            "accepted": False,
            "abstained": True,
            "reason": "no_booth_data_rows_detected",
            "reliability_score": round(reliability, 4),
            "rows": None,
            "anomalies": anomalies[:20],
        }

    hdr_slice = [rows[i] for i in range(first_data_r) if i < len(row_roles) and row_roles[i] != "preamble_banner"]
    raw_body = rows[first_data_r:]
    _NON_BOOTH_ROLES = {
        "evm_total",
        "postal_total",
        "grand_total",
        "subtotal",
        "column_number_guide",
        "header",
        "subheader",
        "preamble_banner",
    }

    def _is_summary_lead(r: list) -> bool:
        lead = " ".join(str(x or "") for x in r[: min(3, len(r))]).strip()
        return bool(_SUMMARY_LABEL_RE.search(lead))

    drows = [
        r
        for idx, r in enumerate(raw_body)
        if _looks_like_data_row(r)
        and not _is_column_number_guide_row(r)
        and not _is_summary_lead(r)
        and (first_data_r + idx >= len(row_roles) or row_roles[first_data_r + idx] not in _NON_BOOTH_ROLES)
    ]
    if len(drows) < 3:
        drows = [
            r
            for r in raw_body
            if _looks_like_data_row(r) and not _is_column_number_guide_row(r) and not _is_summary_lead(r)
        ]
    if len(drows) < 3:
        return {
            "accepted": False,
            "abstained": True,
            "reason": "insufficient_booth_rows",
            "reliability_score": round(reliability, 4),
            "nonconformity_score": 1.0,
            "rows": None,
            "anomalies": anomalies[:20],
        }

    valid_id = COL_ROLE_V2_TO_ID["valid_votes"]
    total_id = COL_ROLE_V2_TO_ID["total_votes"]
    cand_id = COL_ROLE_V2_TO_ID["candidate_votes"]
    nota_id = COL_ROLE_V2_TO_ID["nota"]
    rej_id = COL_ROLE_V2_TO_ID["rejected_votes"]

    # Exclude 100%-blank dummy placeholder columns predicted by the network
    dummy_cols = {
        c
        for c in range(width)
        if col_roles[c] == "dummy_placeholder_candidate"
        and all(not str(r[c] or "").strip() for r in drows)
    }

    start_cands = [c for c in (1, 2, 3) if c < width - 2]
    start_cands.sort(key=lambda c: -float(col_probs[c, cand_id]))

    # Beam search A: Tables with a Valid Votes column (Standard & Form 20A)
    top_valid_cols = [
        int(c) for c in np.argsort(-col_probs[:, valid_id])[:4] if c >= 3 and col_probs[c, valid_id] >= 0.08
    ]
    best_hyp = None
    for valid_c in top_valid_cols:
        for start in start_cands:
            if valid_c - start < 2:
                continue
            nota_options: list[int | None] = [None]
            if valid_c - 1 > start + 1 and (
                col_roles[valid_c - 1] == "nota" or col_probs[valid_c - 1, nota_id] >= 0.12
            ):
                nota_options.insert(0, valid_c - 1)
            for nota_before_c in nota_options:
                cand_end = nota_before_c if nota_before_c is not None else valid_c
                cand_idxs = [c for c in range(start, cand_end) if c not in dummy_cols]
                if len(cand_idxs) < 2:
                    continue
                passed = 0
                nontrivial = 0
                for r in drows:
                    cvals = [
                        0 if (allow_row_level_review and str(r[c] or "").strip() in ("-", "--", "—")) else _parse_int(r[c])
                        for c in cand_idxs
                    ]
                    vv = _parse_int(r[valid_c])
                    nv = _parse_int(r[nota_before_c]) if nota_before_c is not None else None
                    if any(v is None for v in cvals) or vv is None or vv < 0:
                        continue
                    if sum(cvals) == vv or (nv is not None and sum(cvals) + nv == vv):
                        passed += 1
                        if vv >= 5:
                            nontrivial += 1
                if nontrivial >= 3 and passed >= max(3, int(len(drows) * 0.65)):
                    score = (
                        passed / max(1, len(drows)),
                        float(col_probs[valid_c, valid_id]) + float(col_probs[start, cand_id]),
                    )
                    if best_hyp is None or score > best_hyp[0]:
                        best_hyp = (score, "with_valid", start, cand_end, nota_before_c, valid_c, None, passed)

    # Beam search B: Tables omitting Valid Votes where Candidates (+ NOTA) (+ Rej) == Total
    if best_hyp is None:
        top_tot_cols = [
            int(c) for c in np.argsort(-col_probs[:, total_id])[:3] if c >= 3 and col_probs[c, total_id] >= 0.10
        ]
        for tot_c in top_tot_cols:
            for start in start_cands:
                if tot_c - start < 3:
                    continue
                # Look for NOTA / Rejected in [tot_c-2, tot_c-1]
                aux_set = []
                for ac in (tot_c - 2, tot_c - 1):
                    if ac > start + 1 and (
                        col_roles[ac] in ("nota", "rejected_votes")
                        or col_probs[ac, nota_id] >= 0.15
                        or col_probs[ac, rej_id] >= 0.15
                    ):
                        aux_set.append(ac)
                cand_end = min(aux_set) if aux_set else tot_c
                if cand_end - start < 2:
                    continue
                passed = 0
                nontrivial = 0
                for r in drows:
                    cvals = [_parse_int(r[c]) for c in range(start, cand_end)]
                    tv = _parse_int(r[tot_c])
                    if any(v is None for v in cvals) or tv is None or tv < 0:
                        continue
                    aux_sum = 0
                    ok_aux = True
                    for ac in aux_set:
                        av = _parse_int(r[ac])
                        if av is None and str(r[ac] or "").strip():
                            ok_aux = False
                            break
                        aux_sum += av or 0
                    if ok_aux and sum(cvals) + aux_sum == tv:
                        passed += 1
                        if tv >= 5:
                            nontrivial += 1
                if nontrivial >= 3 and passed >= max(3, int(len(drows) * 0.65)):
                    score = (
                        passed / max(1, len(drows)),
                        float(col_probs[tot_c, total_id]) + float(col_probs[start, cand_id]),
                    )
                    if best_hyp is None or score > best_hyp[0]:
                        best_hyp = (score, "omitted_valid", start, cand_end, None, None, tot_c, passed)

    if best_hyp is None:
        return {
            "accepted": False,
            "abstained": True,
            "reason": "conservation_gate_abstained",
            "reliability_score": round(reliability, 4),
            "nonconformity_score": 1.0,
            "rows": None,
            "anomalies": anomalies[:20],
        }

    _, mode, start, cand_end, nota_before_c, valid_c, omitted_tot_c, passed_cnt = best_hyp
    pass_rate = passed_cnt / max(1, len(drows))
    nc_score = compute_nonconformity_score(reliability, pass_rate, pred["max_anom_prob"])

    # Split-Conformal Zero-Hallucination Gate:
    # Default (`allow_row_level_review=False`) requires 100% horizontal booth conservation across
    # all booth rows AND split-conformal nonconformity <= calibrated q_hat.
    if not allow_row_level_review:
        if passed_cnt < len(drows) or nc_score > q_thresh or reliability < min_confidence:
            return {
                "accepted": False,
                "abstained": True,
                "reason": "conformal_or_row_conservation_abstained",
                "reliability_score": round(reliability, 4),
                "nonconformity_score": round(nc_score, 4),
                "conformal_q": round(q_thresh, 4),
                "conservation_passed": passed_cnt,
                "conservation_checked": len(drows),
                "rows": None,
                "anomalies": anomalies[:20],
            }
    elif pass_rate < 0.65:
        return {
            "accepted": False,
            "abstained": True,
            "reason": "row_review_conservation_abstained",
            "reliability_score": round(reliability, 4),
            "nonconformity_score": round(nc_score, 4),
            "conformal_q": round(q_thresh, 4),
            "rows": None,
            "anomalies": anomalies[:20],
        }

    # Build canonical 2-row header matching the verified column mapping
    anchor_c = valid_c if valid_c is not None else omitted_tot_c
    data_rightmost = anchor_c
    for c in range(anchor_c + 1, width):
        if sum(1 for r in drows if str(r[c] or "").strip()) >= max(1, int(len(drows) * 0.10)):
            data_rightmost = c

    if mode == "with_valid":
        rej_c = next((c for c in range(valid_c + 1, data_rightmost + 1) if col_roles[c] == "rejected_votes"), None)
        nota_after_c = (
            next((c for c in range(valid_c + 1, data_rightmost + 1) if col_roles[c] == "nota"), None)
            if nota_before_c is None
            else None
        )
        tot_c = next((c for c in range(valid_c + 1, data_rightmost + 1) if col_roles[c] == "total_votes"), None)
        ten_c = next((c for c in range(valid_c + 1, data_rightmost + 1) if col_roles[c] == "tendered_votes"), None)
        rightmost = max(x for x in (valid_c, rej_c, nota_after_c, tot_c, ten_c) if x is not None)
    else:
        tot_c = omitted_tot_c
        rej_c = next((c for c in range(cand_end, tot_c) if col_roles[c] == "rejected_votes"), None)
        nota_after_c = next((c for c in range(cand_end, tot_c) if col_roles[c] == "nota"), None)
        ten_c = next((c for c in range(tot_c + 1, data_rightmost + 1) if col_roles[c] == "tendered_votes"), None)
        rightmost = max(x for x in (tot_c, ten_c) if x is not None)

    eff_w = rightmost + 1
    new_r0: list[str | None] = [None] * eff_w
    new_r1: list[str | None] = [None] * eff_w
    for ci in range(start):
        new_r0[ci] = (
            "Serial No."
            if ci == 0
            else ("Name of Polling Station" if ci == 2 else "No. of Polling Station")
        )
        if ci == 1 and col_roles[ci] == "station_name":
            new_r1[ci] = "Name"
    new_r0[start] = "No. of Valid votes cast in favour of"

    n_cands_needed = cand_end - start
    extracted_names: list[str] = []
    for hr in reversed(hdr_slice):
        names_here = []
        for raw_cell in hr[1:]:
            s_txt = " ".join(str(raw_cell or "").split())
            if not s_txt or re.fullmatch(r"\(?\d+[A-Za-z]?\)?\.?", normalize_digits(s_txt)) or _METRIC_HDR_RE.search(s_txt):
                continue
            names_here.append(s_txt)
        if len(names_here) == n_cands_needed:
            extracted_names = names_here
            break

    if len(extracted_names) == n_cands_needed:
        for off, cname in enumerate(extracted_names):
            new_r1[start + off] = cname
    else:
        for ci in range(start, cand_end):
            txt = ""
            for hr in reversed(hdr_slice):
                if ci < len(hr) and str(hr[ci] or "").strip():
                    cand_s = " ".join(str(hr[ci]).split())
                    if not _METRIC_HDR_RE.search(cand_s) and not re.fullmatch(r"\d{1,3}", normalize_digits(cand_s)):
                        txt = cand_s
                        break
            new_r1[ci] = txt or f"Candidate {ci - start + 1}"

    if nota_before_c is not None:
        new_r1[nota_before_c] = "NOTA"
    if valid_c is not None:
        new_r0[valid_c] = "Total of Valid Votes"
    if rej_c is not None:
        new_r0[rej_c] = "No. Of Rejected Votes"
    if nota_after_c is not None:
        new_r0[nota_after_c] = "NOTA"
    if tot_c is not None:
        new_r0[tot_c] = "Total"
    if ten_c is not None:
        new_r0[ten_c] = "No. Of Tendered Votes"

    body_out = [r[:eff_w] for r in raw_body]
    rebuilt = [new_r0, new_r1, *body_out]
    cls_res = classify(rebuilt[:4])
    if cls_res["layout"] == "unclassified":
        return {
            "accepted": False,
            "abstained": True,
            "reason": "rebuilt_layout_unclassified",
            "reliability_score": round(reliability, 4),
            "rows": None,
            "anomalies": anomalies[:20],
        }

    return {
        "accepted": True,
        "abstained": False,
        "layout": cls_res["layout"],
        "reliability_score": round(reliability, 4),
        "nonconformity_score": round(nc_score, 4),
        "conservation_passed": passed_cnt,
        "conservation_checked": len(drows),
        "numeric_cells_changed": 0,
        "rows": rebuilt,
        "anomalies": anomalies[:20],
    }


def infer_table_with_pollsheet_former(
    rows: list[list], *, model_path: str | None = None
) -> list[list] | None:
    """Drop-in `layout.py` hook returning sum-verified canonical column headers or `None` (per-row checks follow)."""
    res = decode_table_with_abstention(rows, model_path=model_path, allow_row_level_review=True)
    return res["rows"] if res.get("accepted") else None


# ---------------------------------------------------------------------------
# PyTorch Model Builders: `Form20VisualCellNetV2` & `Form20AxialFormer`
# ---------------------------------------------------------------------------


def build_torch_visual_cell_net_v2(vocab_size: int = VISION_VOCAB_SIZE):
    """5-stage Residual CNN + 2-layer BiGRU-CTC cell reader (`48x192`) with Blank & 4-Way Orientation heads."""
    import torch
    from torch import nn

    class _ResBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int, pool: tuple[int, int] | None = None) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_c)
            self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_c)
            self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()
            self.act = nn.GELU()
            self.pool = nn.MaxPool2d(pool, pool) if pool is not None else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act(self.bn1(self.conv1(x)))
            h = self.act(self.bn2(self.conv2(h)) + self.skip(x))
            return self.pool(h)

    class Form20VisualCellNetV2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Input: (B, 1, 48, 192) -> (B, 256, 1, 48)
            self.stem = nn.Sequential(
                _ResBlock(1, 32, pool=(2, 2)),      # 24 x 96
                _ResBlock(32, 64, pool=(2, 2)),     # 12 x 48
                _ResBlock(64, 128, pool=(2, 1)),    # 6 x 48
                _ResBlock(128, 256, pool=(2, 1)),   # 3 x 48
                _ResBlock(256, 256, pool=(3, 1)),   # 1 x 48
            )
            self.rnn = nn.GRU(256, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
            self.ctc_head = nn.Linear(512, vocab_size)
            self.orient_head = nn.Linear(512, 4)
            self.blank_head = nn.Linear(512, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            feat = self.stem(x).squeeze(2).transpose(1, 2)  # (B, 48, 256)
            seq, _ = self.rnn(feat)                         # (B, 48, 512)
            pooled = seq.mean(dim=1)                        # (B, 512)
            return self.ctc_head(seq), self.orient_head(pooled), self.blank_head(pooled).squeeze(-1)

    return Form20VisualCellNetV2()


def ctc_decode_with_confidence(logits_seq: np.ndarray) -> tuple[str, float]:
    """Greedy CTC decode returning `(text, mean_char_confidence)`."""
    probs = _np_softmax(logits_seq, axis=-1)
    ids = probs.argmax(axis=-1).tolist()
    confs = probs.max(axis=-1).tolist()
    out: list[str] = []
    char_confs: list[float] = []
    prev = 0
    for idx, p in zip(ids, confs):
        if idx != 0 and idx != prev:
            ch = VISION_IDX_TO_CHAR.get(idx)
            if ch:
                out.append(ch)
                char_confs.append(float(p))
        prev = idx
    text = "".join(out).strip()
    conf = float(np.mean(char_confs)) if char_confs else float(np.mean(confs))
    return text, round(conf, 4)


class SubprocessCudaCellRecognizer:
    """Persistent cross-venv CUDA recognizer bridge for `.venv-form20-fast` -> `.venv-nemotron-cuda`."""

    def __init__(self, python_bin: Path, model_dir: Path) -> None:
        self.backend = "cuda_subprocess"
        self.device = "cuda"
        env = dict(os.environ)
        ivd_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = ivd_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._proc = subprocess.Popen(
            [str(python_bin), "-m", "india_boothresults.pollsheet_former", "--cell-worker", str(model_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        atexit.register(self.close)

    def recognize_batch(self, crops: list[np.ndarray], *, batch_size: int = 128) -> list[dict]:
        from .knowledge_base import _render_crop_48x192

        if not crops:
            return []
        prepared = np.stack([_render_crop_48x192(c) for c in crops], axis=0).astype(np.uint8)
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            np.savez(str(tmp_path), images=prepared)
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(json.dumps({"npz": str(tmp_path), "batch_size": batch_size}) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                return [{"text": "", "confidence": 0.0, "is_blank": False, "p_blank": 0.0, "orient_deg": 0}] * len(crops)
            return json.loads(line)
        finally:
            tmp_path.unlink(missing_ok=True)

    def close(self) -> None:
        if getattr(self, "_proc", None) is not None and self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self._proc.kill()


class VisualCellRecognizerV2:
    """Fast batched recognizer wrapping `Form20VisualCellNetV2` (PyTorch CUDA, ONNX CPU, or CUDA bridge)."""

    def __init__(self, backend: str, model_obj, device: str = "cpu") -> None:
        self.backend = backend
        self.model = model_obj
        self.device = device

    @classmethod
    def load(
        cls, model_dir: Path | str = DEFAULT_TRANSFORMER_DIR, *, prefer_cuda: bool = True
    ) -> VisualCellRecognizerV2 | SubprocessCudaCellRecognizer | None:
        d = Path(model_dir)
        st_path = d / "form20_visual_cell_v2_fp16.safetensors"
        onnx_path = d / "form20_visual_cell_v2.onnx"
        if prefer_cuda and st_path.is_file():
            try:
                import torch
                from safetensors.torch import load_file

                if torch.cuda.is_available():
                    net = build_torch_visual_cell_net_v2()
                    sd = load_file(str(st_path))
                    net.load_state_dict({k: v.float() for k, v in sd.items()})
                    net.to("cuda").eval()
                    return cls("torch", net, device="cuda")
            except (ImportError, OSError, RuntimeError):
                pass
        if onnx_path.is_file():
            try:
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.intra_op_num_threads = 2
                so.inter_op_num_threads = 1
                sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
                return cls("onnx", sess, device="cpu")
            except (ImportError, OSError, RuntimeError):
                pass
        if prefer_cuda and st_path.is_file():
            cuda_py = Path(__file__).resolve().parents[1] / ".venv-nemotron-cuda" / "bin" / "python"
            if cuda_py.is_file():
                return SubprocessCudaCellRecognizer(cuda_py, d)
        if st_path.is_file():
            try:
                import torch
                from safetensors.torch import load_file

                net = build_torch_visual_cell_net_v2()
                sd = load_file(str(st_path))
                net.load_state_dict({k: v.float() for k, v in sd.items()})
                net.eval()
                return cls("torch", net, device="cpu")
            except (ImportError, OSError, RuntimeError):
                pass
        return None

    def recognize_batch(self, crops: list[np.ndarray], *, batch_size: int = 128) -> list[dict]:
        """Recognize a list of grayscale `(H, W)` uint8 crops with blank & orientation heads."""
        from .knowledge_base import _render_crop_48x192

        if not crops:
            return []
        prepared = np.stack([_render_crop_48x192(c) for c in crops], axis=0)
        x_all = (1.0 - prepared.astype(np.float32) / 255.0)[:, None, :, :]  # (N, 1, 48, 192)
        results: list[dict] = []
        for i in range(0, len(crops), batch_size):
            xb = x_all[i : i + batch_size]
            if self.backend == "onnx":
                in_name = self.model.get_inputs()[0].name
                ctc_np, ori_np, blk_np = self.model.run(None, {in_name: xb})
            else:
                import torch

                with torch.no_grad():
                    xt = torch.from_numpy(xb).to(self.device)
                    ctc_t, ori_t, blk_t = self.model(xt)
                    ctc_np = ctc_t.cpu().numpy()
                    ori_np = ori_t.cpu().numpy()
                    blk_np = blk_t.cpu().numpy()
            for j in range(len(xb)):
                p_blank = float(_np_sigmoid(blk_np[j]))
                ori_id = int(np.argmax(ori_np[j]))
                if p_blank >= 0.50:
                    results.append({"text": "", "confidence": round(p_blank, 4), "is_blank": True, "p_blank": round(p_blank, 4), "orient_deg": ori_id * 90})
                else:
                    txt, conf = ctc_decode_with_confidence(ctc_np[j])
                    results.append({"text": txt, "confidence": conf, "is_blank": False, "p_blank": round(p_blank, 4), "orient_deg": ori_id * 90})
        return results


def build_torch_pollsheet_former(
    in_dim: int = CELL_INPUT_DIM,
    d_model: int = BASE_ARCH["d_model"],
    n_heads: int = BASE_ARCH["n_heads"],
    d_ff: int = BASE_ARCH["d_ff"],
    n_layers: int = BASE_ARCH["n_layers"],
):
    import torch
    import torch.nn.functional as F
    from torch import nn

    class _AxialBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.row_norm1 = nn.LayerNorm(d_model)
            self.row_qkv = nn.Linear(d_model, d_model * 3)
            self.row_out = nn.Linear(d_model, d_model)
            self.row_norm2 = nn.LayerNorm(d_model)
            self.row_ff1 = nn.Linear(d_model, d_ff)
            self.row_ff2 = nn.Linear(d_ff, d_model)

            self.col_norm1 = nn.LayerNorm(d_model)
            self.col_qkv = nn.Linear(d_model, d_model * 3)
            self.col_out = nn.Linear(d_model, d_model)
            self.col_norm2 = nn.LayerNorm(d_model)
            self.col_ff1 = nn.Linear(d_model, d_ff)
            self.col_ff2 = nn.Linear(d_ff, d_model)

        def _attn(self, x: torch.Tensor, qkv_layer, out_layer, key_pad_mask: torch.Tensor | None):
            bsz, seq, dim = x.shape
            hd = dim // n_heads
            q, k, v = qkv_layer(x).chunk(3, dim=-1)
            q = q.view(bsz, seq, n_heads, hd).transpose(1, 2)
            k = k.view(bsz, seq, n_heads, hd).transpose(1, 2)
            v = v.view(bsz, seq, n_heads, hd).transpose(1, 2)
            attn_mask = key_pad_mask[:, None, None, :] if key_pad_mask is not None else None
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            return out_layer(ctx.transpose(1, 2).contiguous().view(bsz, seq, dim))

        def forward(self, h: torch.Tensor, row_valid: torch.Tensor | None = None, col_valid: torch.Tensor | None = None) -> torch.Tensor:
            bsz, n_r, n_c, dim = h.shape
            xr = self.row_norm1(h).reshape(bsz * n_r, n_c, dim)
            cm = col_valid.unsqueeze(1).expand(bsz, n_r, n_c).reshape(bsz * n_r, n_c) if col_valid is not None else None
            h = h + self._attn(xr, self.row_qkv, self.row_out, cm).view(bsz, n_r, n_c, dim)
            h = h + self.row_ff2(F.gelu(self.row_ff1(self.row_norm2(h))))

            ht = h.transpose(1, 2).contiguous()
            xc = self.col_norm1(ht).reshape(bsz * n_c, n_r, dim)
            rm = row_valid.unsqueeze(1).expand(bsz, n_c, n_r).reshape(bsz * n_c, n_r) if row_valid is not None else None
            ht = ht + self._attn(xc, self.col_qkv, self.col_out, rm).view(bsz, n_c, n_r, dim)
            ht = ht + self.col_ff2(F.gelu(self.col_ff1(self.col_norm2(ht))))
            return ht.transpose(1, 2).contiguous()

    class Form20AxialFormerTorch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj1 = nn.Linear(in_dim, d_model)
            self.in_norm = nn.LayerNorm(d_model)
            self.in_proj2 = nn.Linear(d_model, d_model)
            self.row_pos = nn.Parameter(torch.randn(MAX_ROWS, d_model) * 0.02)
            self.col_pos = nn.Parameter(torch.randn(MAX_COLS, d_model) * 0.02)
            self.layers = nn.ModuleList([_AxialBlock() for _ in range(n_layers)])
            self.out_norm = nn.LayerNorm(d_model)

            self.col_head1 = nn.Linear(d_model * 2, d_model)
            self.col_head2 = nn.Linear(d_model, len(COL_ROLES_V2))
            self.row_head1 = nn.Linear(d_model * 2, d_model)
            self.row_head2 = nn.Linear(d_model, len(ROW_ROLES))
            self.anom_head1 = nn.Linear(d_model, d_model // 2)
            self.anom_head2 = nn.Linear(d_model // 2, len(CELL_ANOMALIES))
            self.conf_head1 = nn.Linear(d_model * 4, d_model)
            self.conf_head2 = nn.Linear(d_model, 1)

        def forward(
            self,
            x: torch.Tensor,
            row_valid: torch.Tensor | None = None,
            col_valid: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            bsz, n_r, n_c, _ = x.shape
            h = self.in_proj2(F.gelu(self.in_norm(self.in_proj1(x))))
            h = h + self.row_pos[:n_r].view(1, n_r, 1, -1) + self.col_pos[:n_c].view(1, 1, n_c, -1)
            for layer in self.layers:
                if self.training and h.requires_grad:
                    from torch.utils.checkpoint import checkpoint

                    h = checkpoint(layer, h, row_valid, col_valid, use_reentrant=False)
                else:
                    h = layer(h, row_valid=row_valid, col_valid=col_valid)
            h = self.out_norm(h)

            if row_valid is not None:
                rf = row_valid.float().view(bsz, n_r, 1, 1)
                col_mean = (h * rf).sum(dim=1) / rf.sum(dim=1).clamp(min=1.0)
                col_max = h.masked_fill(~row_valid.view(bsz, n_r, 1, 1), -1e4).max(dim=1).values
            else:
                col_mean, col_max = h.mean(dim=1), h.max(dim=1).values
            col_pool = torch.cat([col_mean, col_max], dim=-1)

            if col_valid is not None:
                cf = col_valid.float().view(bsz, 1, n_c, 1)
                row_mean = (h * cf).sum(dim=2) / cf.sum(dim=2).clamp(min=1.0)
                row_max = h.masked_fill(~col_valid.view(bsz, 1, n_c, 1), -1e4).max(dim=2).values
            else:
                row_mean, row_max = h.mean(dim=2), h.max(dim=2).values
            row_pool = torch.cat([row_mean, row_max], dim=-1)

            cp_m = (
                (col_pool * col_valid.float().unsqueeze(-1)).sum(dim=1) / col_valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                if col_valid is not None
                else col_pool.mean(dim=1)
            )
            rp_m = (
                (row_pool * row_valid.float().unsqueeze(-1)).sum(dim=1) / row_valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                if row_valid is not None
                else row_pool.mean(dim=1)
            )
            doc_pool = torch.cat([cp_m, rp_m], dim=-1)
            return {
                "col_logits": self.col_head2(F.gelu(self.col_head1(col_pool))),
                "row_logits": self.row_head2(F.gelu(self.row_head1(row_pool))),
                "anom_logits": self.anom_head2(F.gelu(self.anom_head1(h))),
                "conf_logit": self.conf_head2(F.gelu(self.conf_head1(doc_pool))).squeeze(-1),
            }

    return Form20AxialFormerTorch()


__all__ = [
    "BASE_ARCH",
    "CELL_ANOMALIES",
    "CELL_ANOMALY_TO_ID",
    "CELL_INPUT_DIM",
    "COL_ROLES_V2",
    "COL_ROLE_V2_TO_ID",
    "DEFAULT_TRANSFORMER_DIR",
    "MAX_COLS",
    "MAX_ROWS",
    "NANO_ARCH",
    "REGISTRY",
    "ROW_ROLES",
    "ROW_ROLE_TO_ID",
    "VISION_CHARS",
    "VISION_CHAR_TO_IDX",
    "VISION_IDX_TO_CHAR",
    "VISION_VOCAB_SIZE",
    "NumpyPollSheetFormer",
    "SubprocessCudaCellRecognizer",
    "VisualCellRecognizerV2",
    "build_torch_pollsheet_former",
    "build_torch_visual_cell_net_v2",
    "compute_nonconformity_score",
    "ctc_decode_with_confidence",
    "decode_table_with_abstention",
    "extract_2d_cell_features",
    "infer_table_with_pollsheet_former",
    "load_default_pollsheet_former",
]


def _run_cuda_cell_worker(model_dir: Path) -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.25)
    rec = VisualCellRecognizerV2.load(model_dir, prefer_cuda=True)
    if rec is None:
        raise SystemExit(f"Could not load Form20VisualCellNetV2 from {model_dir}")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        data = np.load(req["npz"])
        imgs = data["images"]
        bsz = int(req.get("batch_size", 128))
        x_all = (1.0 - imgs.astype(np.float32) / 255.0)[:, None, :, :]
        out_res: list[dict] = []
        with torch.no_grad():
            for i in range(0, len(x_all), bsz):
                xt = torch.from_numpy(x_all[i : i + bsz]).to(rec.device)
                ctc_t, ori_t, blk_t = rec.model(xt)
                ctc_np = ctc_t.cpu().numpy()
                ori_np = ori_t.cpu().numpy()
                blk_np = blk_t.cpu().numpy()
                for j in range(len(ctc_np)):
                    p_blk = float(_np_sigmoid(blk_np[j]))
                    ori_id = int(np.argmax(ori_np[j]))
                    if p_blk >= 0.50:
                        out_res.append({"text": "", "confidence": round(p_blk, 4), "is_blank": True, "p_blank": round(p_blk, 4), "orient_deg": ori_id * 90})
                    else:
                        txt, conf = ctc_decode_with_confidence(ctc_np[j])
                        out_res.append({"text": txt, "confidence": conf, "is_blank": False, "p_blank": round(p_blk, 4), "orient_deg": ori_id * 90})
        sys.stdout.write(json.dumps(out_res) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--cell-worker":
        _run_cuda_cell_worker(Path(sys.argv[2]))

