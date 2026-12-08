# India Booth Results (`india-boothresults`)

Open-source, plug-and-play extraction, deterministic mathematical verification, **`Form20Former-v2`** conservation-constrained multimodal neural suite, 4-way printed-table extractor, algorithmic 2D triangulation, VLM training kit, and visual `/admin` inspector for **Indian Election Commission Form 20 (Final Result Sheet — Polling Station Wise Votes)** PDFs.

- **Research Paper (`v0.4.0`, Full 10-Page Technical Paper)**: [`paper/form20former_paper.pdf`](paper/form20former_paper.pdf) · [`paper/form20former_paper.docx`](paper/form20former_paper.docx) · [`paper/form20former_paper.md`](paper/form20former_paper.md) · [`paper/form20former_paper.tex`](paper/form20former_paper.tex)
- **HuggingFace Model & Weights (`Form20Former-v2` + `Nano-v1`)**: [`amitportal/india-boothresults`](https://huggingface.co/amitportal/india-boothresults)
- **HuggingFace Dataset (24-Year Gujarat 2002–2026 Native + Era-Isolated 4-Tier Releases)**: [`datasets/amitportal/india-boothresults`](https://huggingface.co/datasets/amitportal/india-boothresults)
- **Harvard Dataverse Permanent Archive (30 Clean Per-Election CSVs + All 1,868 Standardized Official PDFs)**: [`doi.org/10.7910/DVN/FBG1EJ`](https://doi.org/10.7910/DVN/FBG1EJ) · Collection: [`dataverse.harvard.edu/dataverse/india_boothresults`](https://dataverse.harvard.edu/dataverse/india_boothresults)
- **License**: [`GNU Affero General Public License v3.0 (AGPL-3.0)`](LICENSE)

---

## Why This Exists

Official Form 20 PDFs published by State Chief Electoral Officers across India span 24 years of digital spreadsheets, borderless text dumps, sideways/upside-down printed scans, rotated vertical candidate headers, auxiliary booths (`56-A`, `90(A)`, `348/A`), blank unfunctional booths, merged cells, single-digit OCR confusions, and occasional Returning Officer (RO) Excel bugs.

`india-boothresults` runs **100% offline by default (zero API keys required)** and outputs clean, source-hashed SQLite + CSVs with explicit verification tiers, zero silent hallucinations, and full audit traces for every triangulated cell:

```
Form 20 PDFs (All-India English + 10 Indic Scripts & Multilingual Headers)
  ├── 1. Native PDF Table Extraction + 13 Statutory Domain Laws (numeric_cells_changed=0)
  ├── 2. Rotated Coordinate-Stream Virtual Grid (borderless digital PDFs, 0°/90°/180°/270°)
  ├── 3. 4-Way Printed-Scan Grid Extractor (0°/90°/270°/180° probe + RapidOCR + Blank Guard)
  ├── 4. Form20Former-v2 Suite (Form20AxialFormer Base/Nano pure-NumPy 60ms CPU + Form20VisualCellNetV2)
  ├── 5. Split-Conformal All-Row Conservation Gate (0.00% silent false accepts, 0 blank-to-zero)
  ├── 6. Optional Local VLM L1 (localhost llama-server / PaddleOCR-VL-1.8) & Generic Vision L2 (--max-l2-requests 100)
  ├── 7. Deterministic Form 20 Parser (v0.8.1) + Layout Classifier (v1.9.1) + 2D Triangulation
  └── 8. Clean Outputs: Era-Isolated SQLite + CSVs + Visual /admin Inspector
```

---

## Benchmarks (`v0.4.0` — `Form20Former-v2`)

### 1. Trained Multimodal Neural Suite (`india-boothresults-v2`, Leak-Free Constituency Split)

Trained on strictly leak-free `(state, election_id, ac_no)` 82/9/9 constituency-grouped splits across 30 Gujarat elections (`2002–2026`, `489` PDFs / `45,000` rotation-aligned real PDF visual crops) and `11` Indian states (`1,173,436` real polling booths). Download directly via `india-boothresults download-models`:

| Model | Artifact(s) | Params / FP16 Size | Held-Out Test Performance | Zero-Hallucination & Latency |
|---|---|---:|---|---|
| **`Form20AxialFormer-Base`** | `pollsheet_former_base_fp16.safetensors` | `22.85M` (`43.60 MB`) | **`99.89%`** col acc (**`99.77%`** blind zero-header, `99.92%` Gujarat, `99.87%` 11-state); **`99.90%`** row acc; `0.9747` anomaly F1 | Full 15-col / 10-row / 6-anomaly 2D Axial Transformer |
| **`Form20AxialFormer-Nano`** | `pollsheet_former_nano_fp16.npz` | `3.99M` (`7.03 MB` `.npz`) | **`99.87%`** col acc (**`99.77%`** blind zero-header, **`99.96%`** Gujarat, `99.82%` 11-state); **`99.93%`** row acc; `0.9707` anomaly F1 | **`0 / 97 (0.00%)`** silent false accepts (`q_hat=0.35`, `94.72%` clean coverage), **`~60 ms/table`** pure-NumPy CPU (`0` PyTorch) |
| **`Form20VisualCellNetV2`** | `form20_visual_cell_v2_fp16.safetensors` | `4.39M` (`8.39 MB`) | **`100.0% / 100.0%`** blank-vs-printed P/R; **`98.45%`** 4-way orientation acc; **`95.53%`** exact cell seq acc (`4,050` real PDF crops) | **`0`** blank-to-zero fabrications; combined footprint **`51.99 MB`** (Base) / **`15.42 MB`** (Nano) |

### 2. Real-World 24-Year Archive Benchmark (`2002–2026` Gujarat, `1,868` Downloaded Constituencies)

| Pipeline Version / Scope | Usable Constituencies | Tier 1–3 Fully Verified | Exported Booths | Exact Row-Sum Verified | Booth-Candidate Votes | Tier 0 Remaining |
|---|---:|---:|---:|---:|---:|---:|
| `v0.3.0` (`Nano-v1`, Post-2008) | `1,248 / 1,330` (`93.83%`) | `999` (`75.11%`) | `313,675` | `285,595` | `3,388,326` | `82` |
| Pre-Reboot Cascade L1/L2 (Post-2008) | `1,263 / 1,330` (`94.96%`) | `1,006` (`75.64%`) | `316,177` | `288,164` | `3,418,562` | `67` |
| **`v0.4.0` `Form20Former-v2` (Post-2008)** | **`1,319 / 1,330` (`99.17%` / `99.32%` valid)** | **`1,066` (`80.15%`)** | **`336,814`** | **`305,240`** | **`3,625,379`** | **`11`** (`2` wrong-AC quarantined) |
| **`v0.4.0` Era-Isolated Pre-2008 (`2002–2007`)** | **`439 / 538` (`81.60%`)** | **`324` (`60.22%`)** | **`76,481`** | **`74,359` (`97.2%`)** | **`486,194`** | `107` |

- **Post-2008 Election Coverage (`boundary_vintage='post_2008'`)**: `100.0%` on `2022 Assembly` (`182/182`), `2012 Assembly` (`182/182`), and all `20` bye-elections (`2009–2026`); `99.5%` on `2017 Assembly` (`181/182`); `99.4%` on `2024 Lok Sabha` (`174/175`); `98.9%` on `2019 Lok Sabha` (`180/182`); `98.4%` on `2014 Lok Sabha` (`179/182`); `97.8%` on `2009 Lok Sabha` (`178/182`).
- **Pre-2008 Election Coverage (`boundary_vintage='pre_2008'`, strictly isolated)**: `2007 Assembly` `150/182` (`82.4%`), `2002 Assembly` `149/182` (`81.9%`), `2004 Lok Sabha` `140/174` (`80.5%`), plus explicit provenance flagging of official RO Excel `=SUM()` truncation bugs (`2007 1-Abdasa`: `ro_excel_truncated_valid_sum_first_3_of_6`).
- **Head-to-Head Gain vs Raw Cascade**: Strictly better on **`346`** post-2008 constituencies (`41` unlocked from `0` booths) with **`+24,993`** net additional exact row-sum-verified booths (`0` regressions under Pareto selection).

### 3. Real-PDF Messy Scan & Crop Pathology Evidence

![Full-Page Messy PDF Showcase: 2019 Lok Sabha AC 20 Kheralu](paper/figures/fig_messy_fullpage_showcase.png)

![Six Real Form 20 Crop Pathologies](paper/figures/fig_crop_pathology_gallery.png)

---

## Quickstart (3 Commands, Zero API Keys)

```bash
# Install from source (Python 3.11+)
pip install -e ".[ocr]"

# 1. Initialize a clean workspace
india-boothresults init ./my-state-form20

# 2. Drop Form 20 PDFs into ./my-state-form20/pdfs/ and run offline extraction + triangulation
india-boothresults run \
  --pdf-dir ./my-state-form20/pdfs \
  --out ./my-state-form20/output \
  --election-id gujarat-2022-assembly-general \
  --year 2022 \
  --house assembly

# 3. Launch the visual /admin PDF & triangulation inspector
india-boothresults admin --workspace ./my-state-form20/output --port 8810
```

Open **`http://127.0.0.1:8810/admin`** in your browser to inspect rendered PDF pages side-by-side with extracted booth votes, triangulation trace cards, and operator review hints.

### Optional: Download Open-Weights Models (`Form20Former-v2` + Paper)

```bash
india-boothresults download-models --out ./my-state-form20/models
```

### Optional: Plug In Any OpenAI-Compatible Vision L2 Endpoint (Zero-Waste Cap)

```bash
export FORM20_L2_BASE_URL="https://api.openai.com/v1"
export FORM20_L2_API_KEY="your-key"
export FORM20_L2_MODEL="gpt-4o-mini"

india-boothresults run --pdf-dir ./pdfs --out ./output --enable-l2 --max-l2-requests 100
```

Every L2 proposal is verified deterministically against row sums and column totals; expected votes are never sent to the model, and `ocr_source_acceptance` remains `false`.

---

## Algorithmic Triangulation & Integrity Guarantees

Every repair records an explicit audit entry in `resolution_traces` and `booths.probable_cause` while preserving raw source values (`raw_booth_id`, `pages.json`, `source_sha256`):

1. **Null Preservation**: Blank cells remain `NULL`/empty (never fabricated `0`). Printed `'-'`/`'--'`/`'NIL'` zero-vote dashes are parsed as `0` only under `legacy_review` when proving exact `sum(candidates) == valid_votes`.
2. **Non-Mutating Domain Laws (`numeric_cells_changed = 0`)**: Strips boxed preambles, duplicate consecutive `'Total','Total'` subtotals, leading `'Table No.'`/`'Round No.'`/`'Total Voters'`/`'Vote Cast'` columns, trailing `'MAX-1'`/`'MAX-2'` derived columns, and unifies OCR-jittered candidate headers across same-`column_map` pages.
3. **Zero-Turnout / Unfunctional Booths & Canonical IDs**: Normalizes `56-A`, `56(A)`, `56/A`, `1/326` → `56A`, `1` and sorts canonically (`1, 2, ..., 89, 90, 90A, 90B, 91`).
4. **2D Algorithmic Repairs**: All-zero duplicate cleanup, subset-blank zero fill, single-blank row+col triangulation, merged-cell splitting, and single-digit OCR confusion repairs confirmed by both horizontal and vertical sums.
5. **Delimitation Era Isolation**: Pre-2008 (`boundary_vintage='pre_2008'`) and post-2008 (`boundary_vintage='post_2008'`) releases are strictly separated so AC numbers are never silently joined across the 2008 Delimitation boundary.
6. **Official RO Source-Defect Forensics**: Flags upstream government spreadsheet defects (e.g., `ro_excel_truncated_valid_sum_first_3_of_6`) without altering source numbers.

---

## Output Database Schema (`boothresults_usable.sqlite`)

| Table | Purpose |
|---|---|
| `documents` | Per-PDF metadata, 4-tier verification label, `boundary_vintage`, `source_defect_flags`, `source_sha256`, coverage & diagnostics |
| `candidates` | Constituency candidates with summed booth votes vs printed EVM total |
| `booths` | Canonically sorted polling stations (`56A`), raw IDs, metrics, `row_sum_verified`, `probable_cause` |
| `candidate_booth_votes` | Long-format `(document_id, booth_id, candidate_number, candidate, votes)` |
| `missing_or_imputed_booths` | Serial gaps classified as unfunctional/merged booths or missing-page ranges |
| `resolution_traces` | Complete JSON audit log of every algorithmic repair applied |

---

## Retraining & Contributing

- See [`training/DATASET_SCHEMA.md`](training/DATASET_SCHEMA.md) for the leak-free constituency-split JSONL format.
- Train specialist models with [`training/train_neural_specialist.py`](training/train_neural_specialist.py) or fine-tune `PaddlePaddle/PaddleOCR-VL-1.8` via [`training/train_lora.py`](training/train_lora.py).
- Issues and Pull Requests are warmly welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md).
