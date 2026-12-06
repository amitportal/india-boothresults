# India Booth Results (`india-boothresults`)

Open-source, plug-and-play extraction, deterministic mathematical verification, algorithmic triangulation, VLM training kit, and visual `/admin` inspector for **Indian Election Commission Form 20 (Final Result Sheet — Polling Station Wise Votes)** PDFs.

- **HuggingFace Model & Weights**: [`amitportal/india-boothresults`](https://huggingface.co/amitportal/india-boothresults)
- **HuggingFace Dataset (Gujarat Post-2008 Verified & 4-Tier Release)**: [`datasets/amitportal/india-boothresults`](https://huggingface.co/datasets/amitportal/india-boothresults)
- **License**: `CC-BY-SA-4.0`

---

## Why This Exists

Official Form 20 PDFs published by State Chief Electoral Officers across India mix native digital tables with low-DPI scanned images, rotated vertical candidate headers, auxiliary booths (`56-A`, `90(A)`, `348/A`), blank unfunctional booths, merged cells, and single-digit OCR confusions.

`india-boothresults` runs **100% offline by default (zero API keys required)** and outputs clean, source-hashed SQLite + CSVs with explicit quality tiers and audit traces for every triangulated cell:

```
Form 20 PDFs (All-India English + Indic Digits & Multilingual Headers)
  ├── 1. Native PDF Table Extraction (pdfplumber + geometry recovery + double-struck dedup)
  ├── 2. Table Deskewing + Local Fast OCR Fallback (optional RapidOCR)
  ├── 3. Local Specialist Models (india-boothresults-nano-v1: Form20StructNet 10.5ms CPU + Form20VisionCellNet)
  ├── 4. Optional Local VLM L1 (localhost llama-server / PaddleOCR-VL-1.8)
  ├── 5. Optional Generic OpenAI-Compatible Vision L2 (Zero-Waste L2 cap: --max-l2-requests 100)
  ├── 6. Deterministic Form 20 Parser (v0.7.0) + Layout Classifier (v1.7.0)
  ├── 7. 2D Algorithmic Triangulation & Canonical Standardisation (56A IDs, row+col verified repairs)
  └── 8. Clean Outputs: boothresults_usable.sqlite + CSVs + Visual /admin Inspector
```

---

## Benchmarks (`v0.3.0`)

### 1. Trained Specialist Models (`india-boothresults-nano-v1`, Leak-Free Constituency Split)

Downloadable directly via `india-boothresults download-models` from [`huggingface.co/amitportal/india-boothresults`](https://huggingface.co/amitportal/india-boothresults):

| Model | Artifact(s) | Params / Size | Held-Out Test Performance (`(election_id, ac_no)` 82/9/9 split) | Throughput |
|---|---|---:|---|---|
| **`Form20StructNet`** | `form20_struct_net.safetensors`, `form20_struct_net_fp32.npz` | `303,117` (`1.18 MB`) | **`99.62%`** column accuracy w/ headers (`100.0%` on `candidate_votes` & `valid_votes`); **`99.19%`** blind zero-header column accuracy across `319` held-out tables (`5,461` cols) | `10.5 ms/table` pure-NumPy CPU (zero PyTorch needed) |
| **`Form20VisionCellNet`** | `form20_vision_nano.safetensors` | `747,888` (`2.86 MB`) | **`96.73%`** exact cell sequence accuracy; **`99.07%`** 4-way (`0°/90°/180°/270°`) orientation accuracy; **`100.0% / 100.0%`** blank-vs-printed P/R across `1,823` real PDF crops | `8,726 cells/sec` GPU |

### 2. Real-World Archive Benchmark (Post-2008 Gujarat, `2009–2026`, `1,330` Downloaded Constituencies)

- **Usable Coverage**: **`1,248 / 1,330` (`93.83%`)** constituencies (**`313,675`** polling stations, **`285,595`** exact horizontal row-sum verified, **`3,388,326`** booth-by-candidate vote rows).
- **Tier 1–3 Fully Verified**: **`999 / 1,330` (`75.11%`)** (`346` Tier 1 Native Reconciled + `203` Tier 2 OCR Fully Reconciled + `450` Tier 3 EVM Booths Verified; plus `249` Tier 4 Partial Sanity-Checked).
- **Key Election Coverage**: `100.0%` on 2022 Assembly (`182/182`) and all 20 post-2008 Bye-Elections, `98.9%` on 2024 Lok Sabha (`173/175`), `95.6%` on 2019 Lok Sabha (`174/182`), `95.1%` on 2017 Assembly (`173/182`), `93.4%` on 2012 Assembly (`170/182`).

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

Open **`http://127.0.0.1:8810/admin`** in your browser to inspect rendered PDF pages side-by-side with extracted booth votes, green triangulation trace cards, and the operator hint form.

### Optional: Download Open-Weights Models for Local VLM L1

```bash
india-boothresults download-models --out ./my-state-form20/models
```

### Optional: Plug In Any OpenAI-Compatible Vision L2 Endpoint (Zero-Waste Cap)

If you want to send unresolved scanned pages to your own vision model (local Ollama/vLLM or any cloud OpenAI-compatible API), set standard environment variables and pass `--enable-l2` (bounded by `--max-l2-requests 100` by default so L2 is reserved strictly for genuinely unreadable scanned pages, never wasted on locally verified sheets):

```bash
export FORM20_L2_BASE_URL="https://api.openai.com/v1"
export FORM20_L2_API_KEY="your-key"
export FORM20_L2_MODEL="gpt-4o-mini"

india-boothresults run --pdf-dir ./pdfs --out ./output --enable-l2 --max-l2-requests 100
```

Every L2 proposal is still verified deterministically against row sums and column totals; expected votes are never sent to the model.

---

## Algorithmic Triangulation & Standardisation Guarantees

Every repair records an explicit audit entry in `resolution_traces` and `booths.probable_cause` while preserving raw source values (`raw_booth_id`, `pages.json`, `source_sha256`):

1. **Zero-Turnout / Unfunctional Booths**: Rows with `valid_votes == 0` and `total_votes == 0` whose candidate cells are blank are serialized cleanly as `0` with `probable_cause="unfunctional_or_zero_turnout_booth"`.
2. **Canonical Auxiliary Booth IDs & Sorting**: Normalizes `56-A`, `56(A)`, `56/A`, `1/326` → `56A`, `1` (retaining `raw_booth_id`) and sorts canonically (`1, 2, ..., 89, 90, 90A, 90B, 91`).
3. **All-Zero Duplicate Cleanup**: Drops redundant all-zero duplicate rows when a counted duplicate exists for the same booth.
4. **Subset-Blank Zero Fill & Single-Blank Triangulation**: Fills blank cells as `0` when printed peer cells already equal `valid_votes`, or imputes a single missing cell only when horizontal `valid_votes` and vertical column sums agree.
5. **Merged-Cell Splitting**: Splits merged adjacent integer tokens (e.g. `"13 9"` or `"48"` → `4, 8`) only when a unique split satisfies both `valid_votes` and `total_votes`.
6. **Single-Digit OCR Confusion Repair**: Corrects classic 1-digit OCR confusions (`3↔8`, `1↔7`, `5↔6`, `0↔8`, `0↔6`, `2↔7`, `1↔4`, `0↔9`) **only when confirmed by both horizontal row sum and vertical column/total sum**.
7. **Non-Blocking House Stationery Checks & Cross-AC Verification**: Treats Assembly stationery headers on Parliamentary segments as non-blocking; verifies AC identity via ECI vote-vector cosine similarity and quarantines genuine wrong-AC PDFs safely without losing parsed pages.
8. **Missing Booth Serial & Missing-Page Gap Analysis**: Distinguishes probable unfunctional/merged single booths from multi-booth unparsed page gaps using interior `avg_booths_per_page`.
9. **All-India Indic Digits, Shadow-Bold Dedup & 2D Residual Repairs (`v0.7.0`)**: Normalizes Devanagari, Gujarati, Bengali, Gurmukhi, Odia, Tamil, Telugu, Kannada & Malayalam numerals to ASCII `0–9`, deduplicates shadow-bold double-struck PDF glyphs (`2255--TTAARRAABBHH--33` → `25-TARABH-3`), strips interleaved `%` share / `Total Voting` / `Round No.` / `Table No.` columns, restores omitted zero-vote candidate columns via ECI vote vectors, and repairs exact 2D row×column vertical residual anomalies (`numeric_cells_changed` audited in `resolution_traces`).

---

## Output Database Schema (`boothresults_usable.sqlite`)

| Table | Purpose |
|---|---|
| `documents` | Per-PDF metadata, 4-tier verification label, `source_sha256`, coverage & diagnostics |
| `candidates` | Constituency candidates with summed booth votes vs printed EVM total |
| `booths` | Canonically sorted polling stations (`56A`), raw IDs, metrics, `row_sum_verified`, `probable_cause` |
| `candidate_booth_votes` | Long-format `(document_id, booth_id, candidate_number, candidate, votes)` |
| `missing_or_imputed_booths` | Serial gaps classified as unfunctional/merged booths or missing-page ranges |
| `resolution_traces` | Complete JSON audit log of every algorithmic repair applied |

---

## Retraining for Other Indian States & Languages

- See [`training/DATASET_SCHEMA.md`](training/DATASET_SCHEMA.md) for the leak-free constituency-split JSONL format.
- Train lightweight specialist models (`Form20StructNet` + `Form20VisionCellNet`) in ~5 minutes on a laptop GPU with [`training/train_neural_specialist.py`](training/train_neural_specialist.py).
- Fine-tune a full-page VLM (`PaddlePaddle/PaddleOCR-VL-1.8`) with QLoRA via [`training/train_lora.py`](training/train_lora.py).

## Contributing & AI Coding Agents

Issues and Pull Requests are warmly welcome — especially for new state layouts, regional scripts, and benchmark fixtures! See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md).
