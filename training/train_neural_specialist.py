"""Train & evaluate `india-boothresults-nano-v1` (`Form20StructNet` + `Form20VisionCellNet`) on GPU.

Strictly leak-free constituency-grouped splits (`(election_id, ac_no)` -> train/val/test).
Saves trained `.safetensors`, pure-NumPy `.npz`, and `eval_report.json` under
`./models/india-boothresults-nano-v1/` (or `--out`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from india_boothresults.layout_classification import classify, normalize_digits
from india_boothresults.neural_models import (
    COL_INPUT_DIM,
    COL_ROLE_TO_ID,
    COL_ROLES,
    ORIENT_ANGLES,
    VISION_CHAR_TO_IDX,
    build_torch_struct_net,
    build_torch_vision_cell_net,
    ctc_greedy_decode,
    extract_column_features,
)


def _split_for_ac(election_id: str, ac_no) -> str:
    h = int(hashlib.sha256(f"{election_id}:{ac_no}".encode()).hexdigest()[:8], 16) % 100
    if h < 82:
        return "train"
    if h < 91:
        return "val"
    return "test"


def _label_columns_from_layout(rows: list[list], cls: dict) -> list[int] | None:
    if cls.get("layout") == "unclassified" or not rows or not rows[0]:
        return None
    w = len(rows[0])
    cm = cls["column_map"]
    labels = [COL_ROLE_TO_ID["empty_padding"]] * w
    st = cm["candidate_start"]
    end = cm["candidate_end_exclusive"]
    if st == 1:
        labels[0] = COL_ROLE_TO_ID["booth_id"]
    elif st == 2:
        labels[0] = COL_ROLE_TO_ID["serial_no"]
        # Heuristic: alphabetic column 1 -> station_name, else booth_id
        sample_c1 = [str(r[1] or "") for r in rows[2:12] if len(r) > 1]
        if sum(1 for s in sample_c1 if any(ch.isalpha() for ch in s)) > len(sample_c1) * 0.5:
            labels[1] = COL_ROLE_TO_ID["station_name"]
        else:
            labels[1] = COL_ROLE_TO_ID["booth_id"]
    elif st == 3:
        labels[0] = COL_ROLE_TO_ID["serial_no"]
        labels[1] = COL_ROLE_TO_ID["booth_id"]
        labels[2] = COL_ROLE_TO_ID["station_name"]
    for c in range(st, end):
        labels[c] = COL_ROLE_TO_ID["candidate_votes"]
    for role_key, col_key in (
        ("nota", "nota"),
        ("valid_votes", "valid_votes"),
        ("rejected_votes", "rejected_votes"),
        ("total_votes", "total_votes"),
        ("tendered_votes", "tendered_votes"),
    ):
        idx = cm.get(col_key)
        if isinstance(idx, int) and 0 <= idx < w:
            labels[idx] = COL_ROLE_TO_ID[role_key]
    return labels


def _augment_table(rows: list[list], labels: list[int], rng: random.Random) -> tuple[list[list], list[int]]:
    """Generate realistic All-India column permutations (omitted cols, swapped NOTA/Rej, empty padding)."""
    w = len(labels)
    order = list(range(w))
    r_val = rng.random()
    # 1. Drop Tendered / Total / Rejected randomly (simulating Part-I / legacy forms)
    if r_val < 0.25:
        drop_roles = {COL_ROLE_TO_ID["tendered_votes"]}
        if rng.random() < 0.5:
            drop_roles.add(COL_ROLE_TO_ID["total_votes"])
        order = [c for c in order if labels[c] not in drop_roles]
    # 2. Swap NOTA and Rejected when both present
    elif r_val < 0.45:
        n_id, r_id = COL_ROLE_TO_ID["nota"], COL_ROLE_TO_ID["rejected_votes"]
        if n_id in labels and r_id in labels:
            ni, ri = labels.index(n_id), labels.index(r_id)
            order[ni], order[ri] = order[ri], order[ni]
    # 3. Append 1-2 empty_padding columns (simulating OCR trailing phantom cols)
    new_rows = [[row[c] for c in order] for row in rows]
    new_labels = [labels[c] for c in order]
    if rng.random() < 0.25:
        pad = rng.randint(1, 2)
        new_rows = [row + [""] * pad for row in new_rows]
        new_labels = new_labels + [COL_ROLE_TO_ID["empty_padding"]] * pad
    return new_rows, new_labels


def build_struct_dataset(root: Path, max_tables_per_doc: int = 8) -> dict[str, list[tuple[np.ndarray, np.ndarray, list[list]]]]:
    """Build leak-free `(election_id, ac_no)`-partitioned tables from Tier 1 & Tier 2 documents."""
    db_path = root / "pipeline.sqlite"
    splits: dict[str, list[tuple[np.ndarray, np.ndarray, list[list]]]] = {"train": [], "val": [], "test": []}
    rng = random.Random(42)

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT c.document_id, c.election_id, c.result_path, d.receipt_json "
            "FROM cascade_documents c JOIN documents d USING(document_id, source_sha256) "
            "WHERE c.state IN ('native_finalised', 'internally_checked') "
            "AND c.generation=(SELECT max(x.generation) FROM cascade_documents x "
            "WHERE x.document_id=c.document_id AND x.source_sha256=c.source_sha256)"
        ).fetchall()

    for r in rows:
        rec = json.loads(r["receipt_json"])
        if (rec.get("year") or 0) < 2009:
            continue
        rp = Path(r["result_path"]) if r["result_path"] else None
        pp = rp.with_name("pages.json") if rp else None
        if not pp or not pp.is_file():
            continue
        sp = _split_for_ac(r["election_id"], rec.get("ac_no"))
        try:
            pages = json.loads(pp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        added = 0
        for p in pages:
            for tbl in p.get("tables") or []:
                t_rows = tbl.get("rows") or []
                if len(t_rows) < 5 or not t_rows[0]:
                    continue
                cls = classify(t_rows[:4])
                labels = _label_columns_from_layout(t_rows, cls)
                if not labels:
                    continue
                x = extract_column_features(t_rows, mask_headers=False)
                y = np.array(labels, dtype=np.int64)
                splits[sp].append((x, y, t_rows))
                # Add header-blind + column-permuted augmentations strictly to TRAIN split
                if sp == "train":
                    x_blind = extract_column_features(t_rows, mask_headers=True)
                    splits["train"].append((x_blind, y, t_rows))
                    aug_r, aug_l = _augment_table(t_rows, labels, rng)
                    splits["train"].append(
                        (
                            extract_column_features(aug_r, mask_headers=(rng.random() < 0.5)),
                            np.array(aug_l, dtype=np.int64),
                            aug_r,
                        )
                    )
                added += 1
                if added >= max_tables_per_doc:
                    break
            if added >= max_tables_per_doc:
                break
    return splits


def train_struct_net(root: Path, out_dir: Path, epochs: int = 25, device_str: str = "cuda") -> dict:
    import torch
    from safetensors.torch import save_file
    from torch import nn

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"[Form20StructNet] Building leak-free constituency-split dataset on {device}...")
    t0 = time.time()
    splits = build_struct_dataset(root)
    print(
        f"[Form20StructNet] Dataset ready in {time.time() - t0:.1f}s: "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )

    model = build_torch_struct_net().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def _make_batches(items, batch_size: int = 64, shuffle: bool = False):
        idx_list = list(range(len(items)))
        if shuffle:
            random.shuffle(idx_list)
        for i in range(0, len(idx_list), batch_size):
            chunk = [items[j] for j in idx_list[i : i + batch_size]]
            max_w = max(x.shape[0] for x, _, _ in chunk)
            bx = np.zeros((len(chunk), max_w, COL_INPUT_DIM), dtype=np.float32)
            by = np.full((len(chunk), max_w), -100, dtype=np.int64)
            bm = np.zeros((len(chunk), max_w), dtype=bool)
            for bi, (x, y, _) in enumerate(chunk):
                w = x.shape[0]
                bx[bi, :w] = x
                by[bi, :w] = y
                bm[bi, :w] = True
            yield (
                torch.from_numpy(bx).to(device),
                torch.from_numpy(by).to(device),
                torch.from_numpy(bm).to(device),
            )

    def _eval_split(items, mask_headers: bool = False) -> dict:
        model.eval()
        eval_items = (
            [(extract_column_features(r, mask_headers=True), y, r) for _, y, r in items]
            if mask_headers
            else items
        )
        correct = 0
        total = 0
        exact_tables = 0
        per_class_ok: Counter[str] = Counter()
        per_class_tot: Counter[str] = Counter()
        with torch.no_grad():
            for bx, by, bm in _make_batches(eval_items, batch_size=64):
                logits = model(bx, mask=bm)
                preds = logits.argmax(dim=-1)
                for bi in range(bx.size(0)):
                    valid = bm[bi]
                    p_i = preds[bi][valid].cpu().tolist()
                    y_i = by[bi][valid].cpu().tolist()
                    if p_i == y_i:
                        exact_tables += 1
                    for pv, yv in zip(p_i, y_i):
                        role = COL_ROLES[yv]
                        per_class_tot[role] += 1
                        total += 1
                        if pv == yv:
                            per_class_ok[role] += 1
                            correct += 1
        return {
            "column_accuracy_pct": round(100.0 * correct / max(1, total), 2),
            "exact_table_accuracy_pct": round(100.0 * exact_tables / max(1, len(eval_items)), 2),
            "total_columns": total,
            "total_tables": len(eval_items),
            "per_class_accuracy_pct": {
                k: round(100.0 * per_class_ok[k] / v, 2)
                for k, v in sorted(per_class_tot.items())
            },
        }

    best_val = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for bx, by, bm in _make_batches(splits["train"], batch_size=64, shuffle=True):
            opt.zero_grad()
            logits = model(bx, mask=bm)
            loss = loss_fn(logits.reshape(-1, len(COL_ROLES)), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1
        sched.step()
        if ep in (1, 5, 10, 15, 20, epochs):
            val_m = _eval_split(splits["val"], mask_headers=False)
            val_blind = _eval_split(splits["val"], mask_headers=True)
            score = 0.5 * val_m["column_accuracy_pct"] + 0.5 * val_blind["column_accuracy_pct"]
            print(
                f"  Epoch {ep:02d}/{epochs} | loss={total_loss / max(1, steps):.4f} "
                f"| val_acc={val_m['column_accuracy_pct']}% (table={val_m['exact_table_accuracy_pct']}%) "
                f"| blind_val_acc={val_blind['column_accuracy_pct']}% (table={val_blind['exact_table_accuracy_pct']}%)"
            )
            if score > best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    test_hdr = _eval_split(splits["test"], mask_headers=False)
    test_blind = _eval_split(splits["test"], mask_headers=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    st_path = out_dir / "form20_struct_net.safetensors"
    npz_path = out_dir / "form20_struct_net_fp32.npz"
    save_file(cpu_state, str(st_path))
    np.savez(str(npz_path), **{k: v.numpy() for k, v in cpu_state.items()})

    # Benchmark pure-NumPy inference speed on CPU
    from india_boothresults.neural_models import NumpyStructNet

    np_net = NumpyStructNet.load(npz_path)
    sample_tables = [r for _, _, r in splits["test"][:100]]
    tb0 = time.perf_counter()
    for tbl in sample_tables:
        np_net.predict(tbl)
    ms_per_table = round((time.perf_counter() - tb0) * 1000.0 / max(1, len(sample_tables)), 3)

    return {
        "model": "Form20StructNet",
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights_safetensors": str(st_path),
        "weights_npz": str(npz_path),
        "weights_size_kb": round(st_path.stat().st_size / 1024.0, 1),
        "train_tables": len(splits["train"]),
        "val_tables": len(splits["val"]),
        "test_tables": len(splits["test"]),
        "test_with_headers": test_hdr,
        "test_blind_zero_headers": test_blind,
        "cpu_numpy_ms_per_table": ms_per_table,
    }


# ---------------------------------------------------------------------------
# Model B: Form20VisionCellNet (Real PDF Crop Rendering + Scan Augmentation)
# ---------------------------------------------------------------------------


def _prep_crop_tensor(img: Image.Image) -> np.ndarray:
    """Resize/pad grayscale crop to `(32, 128)` float32 in `[0, 1]`."""
    g = img.convert("L")
    w, h = g.size
    if w <= 1 or h <= 1:
        return np.ones((32, 128), dtype=np.float32)
    scale = min(128.0 / w, 32.0 / h)
    nw = max(1, min(128, round(w * scale)))
    nh = max(1, min(32, round(h * scale)))
    resized = g.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (128, 32), 255)
    canvas.paste(resized, (0, (32 - nh) // 2))
    return (np.asarray(canvas, dtype=np.float32) / 255.0)


def _augment_scan_crop(img: Image.Image, rng: random.Random) -> Image.Image:
    out = img.convert("L")
    if rng.random() < 0.45:
        out = out.rotate(rng.uniform(-4.5, 4.5), resample=Image.Resampling.BILINEAR, fillcolor=255)
    if rng.random() < 0.35:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))
    if rng.random() < 0.40:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.65, 1.45))
    return out


def _clean_vision_label(text: str) -> str | None:
    s = " ".join(normalize_digits(text).upper().split())
    if not s:
        return ""
    if len(s) > 14:
        return None
    if not all(ch in VISION_CHAR_TO_IDX for ch in s):
        return None
    return s


def build_vision_dataset(root: Path, max_total_crops: int = 32000) -> dict[str, list[tuple[np.ndarray, str, int]]]:
    """Render real cropped Form 20 PDF cells & rotated headers from `native_finalised` PDFs."""
    import pymupdf

    db_path = root / "pipeline.sqlite"
    splits: dict[str, list[tuple[np.ndarray, str, int]]] = {"train": [], "val": [], "test": []}
    rng = random.Random(123)

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        docs = db.execute(
            "SELECT c.document_id, c.election_id, c.result_path, d.receipt_json "
            "FROM cascade_documents c JOIN documents d USING(document_id, source_sha256) "
            "WHERE c.state='native_finalised' "
            "AND c.generation=(SELECT max(x.generation) FROM cascade_documents x "
            "WHERE x.document_id=c.document_id AND x.source_sha256=c.source_sha256) "
            "ORDER BY c.order_no"
        ).fetchall()

    # Sample up to 90 diverse native_finalised PDFs across elections for fast rendering (~60-90s)
    docs_list = list(docs)
    rng.shuffle(docs_list)
    total_crops = 0

    for doc in docs_list[:95]:
        if total_crops >= max_total_crops:
            break
        rec = json.loads(doc["receipt_json"])
        if (rec.get("year") or 0) < 2009:
            continue
        rel_pdf = rec.get("path")
        pdf_path = root / rel_pdf if rel_pdf else None
        rp = Path(doc["result_path"]) if doc["result_path"] else None
        pp = rp.with_name("pages.json") if rp else None
        if not pdf_path or not pdf_path.is_file() or not pp or not pp.is_file():
            continue
        sp = _split_for_ac(doc["election_id"], rec.get("ac_no"))
        try:
            pages = json.loads(pp.read_text(encoding="utf-8"))
            pdf = pymupdf.open(pdf_path)
        except (OSError, ValueError, RuntimeError):
            continue

        try:
            for p in pages[:4]:
                pno = p.get("page", 1)
                if pno < 1 or pno > len(pdf):
                    continue
                tables = p.get("tables") or []
                if not tables:
                    continue
                t0 = tables[0]
                t_rows = t0.get("rows") or []
                row_bboxes = t0.get("row_bboxes") or []
                bbox = t0.get("bbox")
                if not bbox or len(t_rows) < 5 or len(row_bboxes) != len(t_rows):
                    continue
                pw = float(p.get("width") or pdf[pno - 1].rect.width)
                ph = float(p.get("height") or pdf[pno - 1].rect.height)
                dpi = 144
                pix = pdf[pno - 1].get_pixmap(dpi=dpi, alpha=False)
                page_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                sx = pix.width / max(1.0, pw)
                sy = pix.height / max(1.0, ph)

                # Estimate uniform column x-boundaries from table bbox (exact enough for ruled Encore/Form20 grids)
                # Better: extract exact text spans via pymupdf words inside each row bbox!
                words = pdf[pno - 1].get_text("words")
                for ri in range(min(len(t_rows), 22)):
                    rb = row_bboxes[ri]
                    if not rb or len(rb) != 4:
                        continue
                    ry0, ry1 = float(rb[1]), float(rb[3])
                    row_words = [
                        w for w in words if w[1] >= ry0 - 1.5 and w[3] <= ry1 + 1.5
                    ]
                    if not row_words:
                        continue
                    # Pick up to 12 real cell word crops + 1 blank crop per row
                    rng.shuffle(row_words)
                    for w_item in row_words[:10]:
                        lbl = _clean_vision_label(w_item[4])
                        if lbl is None:
                            continue
                        x0 = max(0, int((w_item[0] - 2.0) * sx))
                        y0 = max(0, int((w_item[1] - 1.5) * sy))
                        x1 = min(pix.width, int((w_item[2] + 2.0) * sx))
                        y1 = min(pix.height, int((w_item[3] + 1.5) * sy))
                        if x1 - x0 < 6 or y1 - y0 < 6:
                            continue
                        crop = page_img.crop((x0, y0, x1, y1))
                        # 85% upright cells (orient=0), 15% rotated 90/180/270 for orientation head!
                        orient_idx = 0
                        if rng.random() < 0.15:
                            orient_idx = rng.choice([1, 2, 3])
                            crop = crop.rotate(ORIENT_ANGLES[orient_idx], expand=True, fillcolor="white")
                        if sp == "train":
                            crop = _augment_scan_crop(crop, rng)
                        arr = _prep_crop_tensor(crop)
                        splits[sp].append((arr, lbl if orient_idx == 0 else "", orient_idx))
                        total_crops += 1
                    # Also include clean blank white/bordered cells (label="") so model learns blank vs 0!
                    if rng.random() < 0.35:
                        blank_img = Image.new("L", (rng.randint(24, 64), rng.randint(14, 24)), rng.randint(235, 255))
                        splits[sp].append((_prep_crop_tensor(blank_img), "", 0))
                        total_crops += 1
                if total_crops >= max_total_crops:
                    break
        finally:
            pdf.close()
    return splits


def train_vision_cell_net(root: Path, out_dir: Path, epochs: int = 14, device_str: str = "cuda") -> dict:
    import torch
    from safetensors.torch import save_file
    from torch import nn

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"[Form20VisionCellNet] Rendering real Form 20 PDF cell crops on {device}...")
    t0 = time.time()
    splits = build_vision_dataset(root, max_total_crops=30000)
    print(
        f"[Form20VisionCellNet] Rendered in {time.time() - t0:.1f}s: "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )

    model = build_torch_vision_cell_net().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    ce_loss_fn = nn.CrossEntropyLoss()

    def _encode_targets(labels: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        flat = []
        lens = []
        for s in labels:
            ids = [VISION_CHAR_TO_IDX[c] for c in s if c in VISION_CHAR_TO_IDX]
            flat.extend(ids)
            lens.append(len(ids))
        return torch.tensor(flat, dtype=torch.long), torch.tensor(lens, dtype=torch.long)

    def _eval_split(items) -> dict:
        model.eval()
        upright_ok = 0
        upright_tot = 0
        blank_tp = 0
        blank_fp = 0
        blank_fn = 0
        orient_ok = 0
        orient_tot = 0
        with torch.no_grad():
            for i in range(0, len(items), 128):
                chunk = items[i : i + 128]
                bx = torch.from_numpy(np.stack([c[0] for c in chunk])[:, None, :, :]).to(device)
                ctc_logits, orient_logits = model(bx)
                ctc_np = ctc_logits.cpu().numpy()
                o_preds = orient_logits.argmax(dim=-1).cpu().tolist()
                for bi, (_, lbl, o_true) in enumerate(chunk):
                    orient_tot += 1
                    if o_preds[bi] == o_true:
                        orient_ok += 1
                    if o_true == 0:
                        pred_s = ctc_greedy_decode(ctc_np[bi])
                        upright_tot += 1
                        if pred_s == lbl:
                            upright_ok += 1
                        if lbl == "" and pred_s == "":
                            blank_tp += 1
                        elif lbl != "" and pred_s == "":
                            blank_fp += 1
                        elif lbl == "" and pred_s != "":
                            blank_fn += 1
        b_prec = round(100.0 * blank_tp / max(1, blank_tp + blank_fp), 2)
        b_rec = round(100.0 * blank_tp / max(1, blank_tp + blank_fn), 2)
        return {
            "exact_cell_accuracy_pct": round(100.0 * upright_ok / max(1, upright_tot), 2),
            "orientation_4way_accuracy_pct": round(100.0 * orient_ok / max(1, orient_tot), 2),
            "blank_precision_pct": b_prec,
            "blank_recall_pct": b_rec,
            "evaluated_cells": upright_tot,
        }

    best_val = -1.0
    best_state = None
    train_items = splits["train"]
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(train_items)
        ep_loss = 0.0
        steps = 0
        for i in range(0, len(train_items), 128):
            chunk = train_items[i : i + 128]
            bx = torch.from_numpy(np.stack([c[0] for c in chunk])[:, None, :, :]).to(device)
            bo = torch.tensor([c[2] for c in chunk], dtype=torch.long, device=device)
            opt.zero_grad()
            ctc_logits, orient_logits = model(bx)
            o_loss = ce_loss_fn(orient_logits, bo)

            # Compute CTC loss on upright samples (orient == 0)
            up_idx = [bi for bi, c in enumerate(chunk) if c[2] == 0]
            if up_idx:
                up_logits = ctc_logits[up_idx].log_softmax(dim=-1).transpose(0, 1)  # (T, N, V)
                up_lbls = [chunk[bi][1] for bi in up_idx]
                targets, t_lens = _encode_targets(up_lbls)
                in_lens = torch.full((len(up_idx),), up_logits.size(0), dtype=torch.long)
                c_loss = ctc_loss_fn(up_logits, targets.to(device), in_lens.to(device), t_lens.to(device))
            else:
                c_loss = torch.tensor(0.0, device=device)
            loss = c_loss + 0.35 * o_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        if ep in (1, 4, 8, 11, epochs):
            vm = _eval_split(splits["val"])
            print(
                f"  Epoch {ep:02d}/{epochs} | loss={ep_loss / max(1, steps):.4f} "
                f"| val_exact={vm['exact_cell_accuracy_pct']}% | val_orient={vm['orientation_4way_accuracy_pct']}% "
                f"| blank_P/R={vm['blank_precision_pct']}%/{vm['blank_recall_pct']}%"
            )
            if vm["exact_cell_accuracy_pct"] > best_val:
                best_val = vm["exact_cell_accuracy_pct"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    test_m = _eval_split(splits["test"])

    # Benchmark GPU throughput (cells/sec)
    sample_x = torch.from_numpy(
        np.stack([c[0] for c in splits["test"][:512]])[:, None, :, :]
    ).to(device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    tb0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(4):
            model(sample_x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    cells_per_sec = round((4 * sample_x.size(0)) / max(1e-6, time.perf_counter() - tb0), 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "form20_vision_nano.safetensors"
    cpu_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(cpu_state, str(st_path))

    return {
        "model": "Form20VisionCellNet",
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights_safetensors": str(st_path),
        "weights_size_mb": round(st_path.stat().st_size / (1024.0 * 1024.0), 2),
        "train_crops": len(splits["train"]),
        "val_crops": len(splits["val"]),
        "test_crops": len(splits["test"]),
        "test_metrics": test_m,
        "gpu_cells_per_second": cells_per_sec,
        "device": str(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("./form20-workspace/output"),
    )
    parser.add_argument("--out", type=Path, default=Path("./models/india-boothresults-nano-v1"))
    parser.add_argument("--struct-epochs", type=int, default=25)
    parser.add_argument("--vision-epochs", type=int, default=14)
    parser.add_argument("--skip-vision", action="store_true")
    parser.add_argument("--skip-struct", action="store_true")
    args = parser.parse_args()

    report = {
        "suite": "india-boothresults-nano-v1",
        "split_policy": "leak_free_constituency_grouped_(election_id,ac_no)_82_9_9",
    }
    if not args.skip_struct:
        report["struct_net"] = train_struct_net(args.root, args.out, epochs=args.struct_epochs)
    if not args.skip_vision:
        report["vision_cell_net"] = train_vision_cell_net(args.root, args.out, epochs=args.vision_epochs)

    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
