"""Domain-specialized neural models for All-India Form 20 extraction (`india-boothresults-nano-v1`).

Contains two lightweight specialist architectures:
1. `Form20StructNet` (+ pure-NumPy `NumpyStructNet`): Language-agnostic tabular column-role
   Transformer combining 24 distributional/arithmetic column features with 256-dim hashed
   header character trigrams (trained with 50% header dropout so it generalizes to rotated,
   unreadable, or any Indian-script headers in <2ms/table). Every layout prediction is
   strictly gated by deterministic horizontal booth sums (`numeric_cells_changed=0`).
2. `Form20VisionCellNet`: Lightweight CNN+BiGRU-CTC cell reader + 4-way header orientation
   classifier (`0°/90°/180°/270°`) trained on real rendered Form 20 PDF cell & header crops.
"""

from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .layout_classification import (
    _is_column_number_guide_row,
    _looks_like_data_row,
    normalize_digits,
)

COL_ROLES: tuple[str, ...] = (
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
)
COL_ROLE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(COL_ROLES)}

NUM_STAT_FEATS = 24
HASH_TRIGRAM_DIMS = 256
COL_INPUT_DIM = NUM_STAT_FEATS + HASH_TRIGRAM_DIMS

# Vision CRNN vocabulary (index 0 = CTC blank)
VISION_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/-()., "
VISION_CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(VISION_CHARS)}
VISION_IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(VISION_CHARS)}
VISION_VOCAB_SIZE = len(VISION_CHARS) + 1
ORIENT_ANGLES = (0, 90, 180, 270)

DEFAULT_MODEL_DIR = Path.home() / ".cache" / "india-boothresults"


def _parse_int(val) -> int | None:
    s = " ".join(normalize_digits(val).split())
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{2,3})+)", s):
        return None
    return int(s.replace(",", ""))


def _hash_trigrams(text: str, dims: int = HASH_TRIGRAM_DIMS) -> np.ndarray:
    vec = np.zeros(dims, dtype=np.float32)
    cleaned = " ".join(str(text or "").casefold().split())
    if not cleaned:
        return vec
    padded = f"^{cleaned}$"
    for i in range(max(0, len(padded) - 2)):
        tri = padded[i : i + 3]
        h = int.from_bytes(hashlib.blake2b(tri.encode("utf-8"), digest_size=4).digest(), "little")
        vec[h % dims] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def extract_column_features(
    rows: list[list], *, mask_headers: bool = False
) -> np.ndarray:
    """Compute `(W, 280)` language-agnostic + header-trigram feature matrix for a Form 20 table."""
    if not rows or not rows[0]:
        return np.zeros((0, COL_INPUT_DIM), dtype=np.float32)
    width = len(rows[0])
    one_row_hdr = len(rows) >= 2 and _looks_like_data_row(rows[1]) and not _is_column_number_guide_row(rows[1])
    hdr_rows = rows[:1] if one_row_hdr else rows[:2]
    body_all = [r for r in (rows[1:] if one_row_hdr else rows[2:]) if len(r) == width]
    drows = [r for r in body_all if not _is_column_number_guide_row(r)][:30]
    if not drows:
        drows = body_all[:30]
    n_rows = max(1, len(drows))

    # Pre-parse integer grid for fast relational & arithmetic checks
    int_grid: list[list[int | None]] = [[_parse_int(r[c]) for c in range(width)] for r in drows]
    col_means = []
    for c in range(width):
        vals = [int_grid[ri][c] for ri in range(len(drows)) if int_grid[ri][c] is not None]
        col_means.append(float(np.mean(vals)) if vals else 0.0)
    max_col_mean = max(1.0, max(col_means) if col_means else 1.0)

    feats = np.zeros((width, COL_INPUT_DIM), dtype=np.float32)
    for c in range(width):
        raw_col = [" ".join(str(r[c] or "").split()) for r in drows]
        norm_col = [normalize_digits(s) for s in raw_col]
        ints = [int_grid[ri][c] for ri in range(len(drows))]
        valid_ints = [v for v in ints if v is not None]

        empty_cnt = sum(1 for s in raw_col if not s)
        int_cnt = len(valid_ints)
        dec_cnt = sum(1 for s in norm_col if re.fullmatch(r"\d+\.\d{1,3}%?", s))
        alpha_cnt = sum(1 for s in raw_col if re.search(r"[A-Za-z\u0900-\u0d7f]{2,}", s))
        slash_aux_cnt = sum(
            1
            for s in norm_col
            if re.fullmatch(r"\d+\s*(?:/\s*\d+|[-/]\s*[A-Za-z]{1,2}|\([A-Za-z]{1,2}\)|[A-Za-z]{1,2})", s)
        )
        zero_cnt = sum(1 for v in valid_ints if v == 0)
        small_nz_cnt = sum(1 for v in valid_ints if 1 <= v <= 50)
        gt50_cnt = sum(1 for v in valid_ints if v > 50)

        # Monotonic +1 serial score
        mono_hits = 0
        mono_pairs = 0
        for ri in range(len(ints) - 1):
            a, b = ints[ri], ints[ri + 1]
            if a is not None and b is not None:
                mono_pairs += 1
                if b == a + 1:
                    mono_hits += 1

        # Exact prefix-sum check (Valid Votes fingerprint!)
        eq_prefix_hits = 0
        eq_prefix_den = 0
        if c >= 3:
            for ri in range(len(drows)):
                vv = ints[ri]
                if vv is None or vv < 5:
                    continue
                eq_prefix_den += 1
                matched = False
                for st in (1, 2, 3):
                    if st + 1 >= c:
                        continue
                    seg = [int_grid[ri][k] for k in range(st, c)]
                    if all(x is not None for x in seg) and sum(seg) == vv:
                        matched = True
                        break
                    # Also handle Form 20A where c-1 is NOTA and sum(st..c-2) == vv
                    if c - 1 > st + 1 and all(x is not None for x in seg[:-1]) and sum(seg[:-1]) == vv:
                        matched = True
                        break
                if matched:
                    eq_prefix_hits += 1

        # Total Votes fingerprint: col[c] == col[c-1] + col[c-2] (+ col[c-3])
        eq_tot_hits = 0
        eq_prev_hits = 0
        eq_tot_den = 0
        if c >= 3:
            for ri in range(len(drows)):
                tv = ints[ri]
                if tv is None or tv < 10:
                    continue
                eq_tot_den += 1
                p1 = int_grid[ri][c - 1]
                p2 = int_grid[ri][c - 2]
                p3 = int_grid[ri][c - 3] if c >= 3 else None
                if (
                    (p1 is not None and p2 is not None and p3 is not None and p1 + p2 + p3 == tv and p3 >= 10)
                    or (p1 is not None and p2 is not None and p1 + p2 == tv and p2 >= 10)
                ):
                    eq_tot_hits += 1
                if p1 is not None and p1 == tv and tv >= 20:
                    eq_prev_hits += 1

        mean_v = float(np.mean(valid_ints)) if valid_ints else 0.0
        p50_v = float(np.percentile(valid_ints, 50)) if valid_ints else 0.0
        p95_v = float(np.percentile(valid_ints, 95)) if valid_ints else 0.0
        max_v = float(max(valid_ints)) if valid_ints else 0.0

        s_vec = np.array(
            [
                c / max(1.0, width - 1.0),
                (width - 1.0 - c) / max(1.0, width - 1.0),
                1.0 if c == 0 else 0.0,
                1.0 if c == 1 else 0.0,
                1.0 if c == 2 else 0.0,
                1.0 if c == width - 1 else 0.0,
                1.0 if c == width - 2 else 0.0,
                empty_cnt / n_rows,
                int_cnt / n_rows,
                dec_cnt / n_rows,
                alpha_cnt / n_rows,
                slash_aux_cnt / n_rows,
                zero_cnt / max(1, int_cnt),
                mono_hits / max(1, mono_pairs),
                float(np.log1p(mean_v)) / 8.0,
                float(np.log1p(p50_v)) / 8.0,
                float(np.log1p(p95_v)) / 8.0,
                float(np.log1p(max_v)) / 8.0,
                min(2.0, mean_v / max_col_mean),
                eq_prefix_hits / max(1, eq_prefix_den),
                eq_tot_hits / max(1, eq_tot_den),
                eq_prev_hits / max(1, eq_tot_den),
                small_nz_cnt / max(1, int_cnt),
                gt50_cnt / max(1, int_cnt),
            ],
            dtype=np.float32,
        )
        feats[c, :NUM_STAT_FEATS] = s_vec
        if not mask_headers:
            hdr_txt = " ".join(str(hr[c] or "") for hr in hdr_rows if c < len(hr))
            feats[c, NUM_STAT_FEATS:] = _hash_trigrams(hdr_txt)
    return feats


# ---------------------------------------------------------------------------
# Pure-NumPy Fast Inference Runtime for Form20StructNet (Zero PyTorch needed)
# ---------------------------------------------------------------------------


def _np_layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _np_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x**3))))


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


class NumpyStructNet:
    """Portable pure-NumPy inference runtime for trained `Form20StructNet` weights."""

    def __init__(self, weights: dict[str, np.ndarray], n_heads: int = 4) -> None:
        self.w = weights
        self.n_heads = n_heads
        self.n_layers = sum(1 for k in weights if k.startswith("blocks.") and k.endswith(".qkv.weight"))

    @classmethod
    def load(cls, path: Path | str) -> NumpyStructNet:
        p = Path(path)
        if p.suffix == ".safetensors":
            from safetensors.numpy import load_file

            return cls(load_file(str(p)))
        data = np.load(str(p))
        return cls({k: data[k] for k in data.files})

    def forward_logits(self, x: np.ndarray) -> np.ndarray:
        """x: (W, 280) float32 -> logits: (W, 13) float32."""
        h = x @ self.w["in_proj.weight"].T + self.w["in_proj.bias"]
        h = _np_layer_norm(h, self.w["in_norm.weight"], self.w["in_norm.bias"])
        h = _np_gelu(h)
        seq_len, d = h.shape
        head_dim = d // self.n_heads
        scale = 1.0 / np.sqrt(float(head_dim))

        for i in range(self.n_layers):
            prefix = f"blocks.{i}."
            h_norm = _np_layer_norm(h, self.w[prefix + "norm1.weight"], self.w[prefix + "norm1.bias"])
            qkv = h_norm @ self.w[prefix + "qkv.weight"].T + self.w[prefix + "qkv.bias"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(seq_len, self.n_heads, head_dim).transpose(1, 0, 2)
            k = k.reshape(seq_len, self.n_heads, head_dim).transpose(1, 0, 2)
            v = v.reshape(seq_len, self.n_heads, head_dim).transpose(1, 0, 2)
            attn = _np_softmax((q @ k.transpose(0, 2, 1)) * scale, axis=-1)
            ctx = (attn @ v).transpose(1, 0, 2).reshape(seq_len, d)
            h = h + (ctx @ self.w[prefix + "out_proj.weight"].T + self.w[prefix + "out_proj.bias"])

            h_norm2 = _np_layer_norm(h, self.w[prefix + "norm2.weight"], self.w[prefix + "norm2.bias"])
            ff = _np_gelu(h_norm2 @ self.w[prefix + "ff1.weight"].T + self.w[prefix + "ff1.bias"])
            h = h + (ff @ self.w[prefix + "ff2.weight"].T + self.w[prefix + "ff2.bias"])

        h = _np_layer_norm(h, self.w["out_norm.weight"], self.w["out_norm.bias"])
        return h @ self.w["col_head.weight"].T + self.w["col_head.bias"]

    def predict(self, rows: list[list], *, mask_headers: bool = False) -> tuple[list[str], np.ndarray]:
        feats = extract_column_features(rows, mask_headers=mask_headers)
        if feats.shape[0] == 0:
            return [], np.zeros((0, len(COL_ROLES)), dtype=np.float32)
        logits = self.forward_logits(feats)
        probs = _np_softmax(logits, axis=-1)
        roles = [COL_ROLES[int(idx)] for idx in probs.argmax(axis=-1)]
        return roles, probs


_METRIC_HDR_RE = re.compile(
    r"(?:^|\b)(?:sr\.?\s*no\.?|serial|polling|station|valid|rejected|total|tendered|"
    r"nota|none\s+of\s+the\s+above|favou?r|votes?\s+cast|round\s*no|table\s*no|elector|vvpat)(?:\b|$)",
    re.IGNORECASE,
)


def _default_struct_net_paths() -> list[Path]:
    paths: list[Path] = []
    env_p = os.environ.get("FORM20_STRUCT_NET_PATH", "").strip()
    if env_p:
        paths.append(Path(env_p))
    paths.extend(
        [
            DEFAULT_MODEL_DIR / "form20_struct_net_fp32.npz",
            DEFAULT_MODEL_DIR / "form20_struct_net.safetensors",
            Path.cwd() / "form20-workspace" / "models" / "boothresults_vlm" / "form20_struct_net_fp32.npz",
            Path.cwd() / "models" / "boothresults_vlm" / "form20_struct_net_fp32.npz",
            Path(__file__).resolve().parent / "weights" / "form20_struct_net_fp32.npz",
        ]
    )
    return paths


@lru_cache(maxsize=2)
def load_default_struct_net(model_path: str | None = None) -> NumpyStructNet | None:
    candidates = [Path(model_path)] if model_path else _default_struct_net_paths()
    for p in candidates:
        if p.is_file():
            try:
                return NumpyStructNet.load(p)
            except (OSError, ValueError, KeyError):
                continue
    return None


def infer_header_with_struct_net(rows: list[list], *, model_path: str | None = None) -> list[list] | None:
    """Use `Form20StructNet` to synthesize a canonical header when rules fail; strictly sum-gated."""
    if len(rows) < 4 or not rows[0]:
        return None
    width = len(rows[0])
    if width < 6 or not all(len(r) == width for r in rows):
        return None
    net = load_default_struct_net(model_path)
    if net is None:
        return None

    from .layout_classification import classify

    roles, probs = net.predict(rows)
    if not roles:
        return None

    # Locate candidate span and Valid Votes column from neural probabilities
    valid_scores = probs[:, COL_ROLE_TO_ID["valid_votes"]]
    valid_c = int(np.argmax(valid_scores))
    if valid_scores[valid_c] < 0.35 or valid_c < 3:
        return None

    # Candidate start is the first column in {1,2,3} predicted as candidate_votes
    cand_id = COL_ROLE_TO_ID["candidate_votes"]
    start = next((c for c in range(1, min(4, valid_c)) if roles[c] == "candidate_votes"), None)
    if start is None:
        start = next((c for c in range(1, min(4, valid_c)) if probs[c, cand_id] >= 0.3), None)
    if start is None or valid_c - start < 2:
        return None

    one_row_hdr = _looks_like_data_row(rows[1]) and not _is_column_number_guide_row(rows[1])
    hdr_slice = rows[:1] if one_row_hdr else rows[:2]
    raw_body = rows[1:] if one_row_hdr else rows[2:]
    drows = [r for r in raw_body if _looks_like_data_row(r) and not _is_column_number_guide_row(r)][:25]
    if len(drows) < 3:
        return None

    # Check if column valid_c - 1 is NOTA (Form 20A) or if NOTA appears after valid_c
    nota_before_c = (valid_c - 1) if (valid_c - 1 > start + 1 and roles[valid_c - 1] == "nota") else None
    cand_end = nota_before_c if nota_before_c is not None else valid_c

    # Strict deterministic horizontal sum verification gate (numeric_cells_changed=0!)
    passed = 0
    for r in drows:
        cvals = [_parse_int(r[c]) for c in range(start, cand_end)]
        vv = _parse_int(r[valid_c])
        nv = _parse_int(r[nota_before_c]) if nota_before_c is not None else None
        if any(v is None for v in cvals) or vv is None or vv < 5:
            continue
        if sum(cvals) == vv or (nv is not None and sum(cvals) + nv == vv):
            passed += 1
    if passed < max(3, int(len(drows) * 0.60)):
        return None

    # Identify tail columns right of valid_c
    rej_c = next((c for c in range(valid_c + 1, width) if roles[c] == "rejected_votes"), None)
    nota_after_c = (
        next((c for c in range(valid_c + 1, width) if roles[c] == "nota"), None)
        if nota_before_c is None
        else None
    )
    tot_c = next((c for c in range(valid_c + 1, width) if roles[c] == "total_votes"), None)
    ten_c = next((c for c in range(valid_c + 1, width) if roles[c] == "tendered_votes"), None)

    # Trim trailing empty_padding columns beyond the rightmost semantic metric column
    rightmost = max(x for x in (valid_c, rej_c, nota_after_c, tot_c, ten_c) if x is not None)
    eff_w = rightmost + 1

    new_r0: list[str | None] = [None] * eff_w
    new_r1: list[str | None] = [None] * eff_w
    for ci in range(start):
        new_r0[ci] = "Serial No." if ci == 0 else ("Name of Polling Station" if ci == 2 else "No. of Polling Station")
        if ci == 1 and roles[ci] == "station_name":
            new_r1[ci] = "Name"
    new_r0[start] = "No. of Valid votes cast in favour of"
    n_cands_needed = cand_end - start
    # Extract non-metric candidate strings left-to-right across the last header row
    # so shifted candidate headers (e.g. shifted right past cand_end by merged Nones) are recovered.
    shifted_names: list[str] = []
    scan_row = hdr_slice[-1] if hdr_slice else []
    for raw_cell in scan_row[1:]:
        s_txt = " ".join(str(raw_cell or "").split())
        if not s_txt:
            continue
        if re.fullmatch(r"\(?\d+[A-Za-z]?\)?\.?", normalize_digits(s_txt)):
            continue
        if _METRIC_HDR_RE.search(s_txt):
            continue
        shifted_names.append(s_txt)

    if len(shifted_names) == n_cands_needed:
        for offset, cname in enumerate(shifted_names):
            new_r1[start + offset] = cname
    else:
        for ci in range(start, cand_end):
            txt = ""
            if len(hdr_slice) > 1 and ci < len(hdr_slice[1]) and str(hdr_slice[1][ci] or "").strip():
                txt = " ".join(str(hdr_slice[1][ci]).split())
            elif ci < len(hdr_slice[0]) and str(hdr_slice[0][ci] or "").strip():
                txt = " ".join(str(hdr_slice[0][ci]).split())
            new_r1[ci] = txt or f"Candidate {ci - start + 1}"
    if nota_before_c is not None:
        new_r1[nota_before_c] = "NOTA"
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
    candidate_rows = [new_r0, new_r1, *body_out]
    if classify(candidate_rows[:4])["layout"] == "unclassified":
        return None
    return candidate_rows


# ---------------------------------------------------------------------------
# PyTorch Module Definitions (loaded only when PyTorch is available for GPU training/inference)
# ---------------------------------------------------------------------------


def build_torch_struct_net(
    in_dim: int = COL_INPUT_DIM,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
    n_classes: int = len(COL_ROLES),
):
    import torch
    import torch.nn.functional as F
    from torch import nn

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, d_model * 3)
            self.out_proj = nn.Linear(d_model, d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.ff1 = nn.Linear(d_model, d_model * 2)
            self.ff2 = nn.Linear(d_model * 2, d_model)

        def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            b, s, d = x.shape
            h = self.norm1(x)
            qkv = self.qkv(h)
            q, k, v = qkv.chunk(3, dim=-1)
            hd = d // n_heads
            q = q.view(b, s, n_heads, hd).transpose(1, 2)
            k = k.view(b, s, n_heads, hd).transpose(1, 2)
            v = v.view(b, s, n_heads, hd).transpose(1, 2)
            scores = (q @ k.transpose(-2, -1)) * (hd**-0.5)
            if mask is not None:
                scores = scores.masked_fill(~mask[:, None, None, :], -1e9)
            attn = torch.softmax(scores, dim=-1)
            ctx = (attn @ v).transpose(1, 2).contiguous().view(b, s, d)
            x = x + self.out_proj(ctx)
            h2 = self.norm2(x)
            x = x + self.ff2(F.gelu(self.ff1(h2), approximate="tanh"))
            return x

    class Form20StructNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(in_dim, d_model)
            self.in_norm = nn.LayerNorm(d_model)
            self.blocks = nn.ModuleList([_Block() for _ in range(n_layers)])
            self.out_norm = nn.LayerNorm(d_model)
            self.col_head = nn.Linear(d_model, n_classes)

        def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            h = F.gelu(self.in_norm(self.in_proj(x)), approximate="tanh")
            for blk in self.blocks:
                h = blk(h, mask=mask)
            return self.col_head(self.out_norm(h))

    return Form20StructNet()


def build_torch_vision_cell_net(vocab_size: int = VISION_VOCAB_SIZE):
    import torch
    from torch import nn

    class Form20VisionCellNet(nn.Module):
        """Lightweight CNN + BiGRU-CTC cell recognizer + 4-way orientation head (`32x128` input)."""

        def __init__(self) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),  # 16 x 64
                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),  # 8 x 32
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d((2, 1), (2, 1)),  # 4 x 32
                nn.Conv2d(128, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d((4, 1), (4, 1)),  # 1 x 32
            )
            self.rnn = nn.GRU(128, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
            self.ctc_head = nn.Linear(256, vocab_size)
            self.orient_head = nn.Linear(256, 4)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            feat = self.cnn(x).squeeze(2).transpose(1, 2)  # (B, 32, 128)
            seq, _ = self.rnn(feat)  # (B, 32, 256)
            ctc_logits = self.ctc_head(seq)  # (B, 32, V)
            orient_logits = self.orient_head(seq.mean(dim=1))  # (B, 4)
            return ctc_logits, orient_logits

    return Form20VisionCellNet()


def ctc_greedy_decode(logits_seq: np.ndarray) -> str:
    """Decode `(T, V)` logits into clean string via greedy CTC collapse."""
    ids = logits_seq.argmax(axis=-1).tolist()
    out = []
    prev = 0
    for idx in ids:
        if idx != 0 and idx != prev:
            ch = VISION_IDX_TO_CHAR.get(idx)
            if ch:
                out.append(ch)
        prev = idx
    return "".join(out).strip()
