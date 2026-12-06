# Training Dataset Schema (`india-boothresults`)

This document defines the exact **leak-free Vision-Language table-recognition dataset schema** used to fine-tune [`amitportal/india-boothresults`](https://huggingface.co/amitportal/india-boothresults) (based on `PaddlePaddle/PaddleOCR-VL-1.8`) for Indian Election Commission **Form 20 (Final Result Sheet)** documents across all Indian states and languages (English, Gujarati, Hindi, Marathi, Tamil, Telugu, Bengali, Kannada, Malayalam, Punjabi, Odia, etc.).

## 1. JSONL Record Schema (`train.jsonl`, `val.jsonl`, `test.jsonl`)

Each line in `train.jsonl`, `val.jsonl`, and `test.jsonl` is a UTF-8 JSON object:

```json
{
  "document_id": "a1b2c3d4e5f60718293a",
  "state_code": "S06",
  "election_id": "gujarat-2022-assembly-general",
  "year": 2022,
  "house": "assembly",
  "ac_no": 115,
  "page": 2,
  "table_index": 0,
  "language": "en",
  "layout_class": "english_encore_with_nota",
  "image": "images/a1b2c3d4e5f60718293a_p2_t0.png",
  "prompt": "Table Recognition:",
  "target_html": "<table><tr><td>Sr.No.</td><td>Polling Station</td>...</tr>...</table>"
}
```

### Required Fields

| Field | Type | Description |
|---|---|---|
| `document_id` | `string` | Deterministic hash of the source Form 20 PDF receipt |
| `election_id` | `string` | Election slug (`<state>-<year>-<house>-<kind>`) |
| `ac_no` | `int` | Assembly Constituency number (1-based) |
| `page` | `int` | 1-based PDF page number |
| `table_index` | `int` | 0-based table index on that page |
| `image` | `string` | Path to cropped/full-page PNG (`150-200 DPI`, RGB, no synthetic distortion) |
| `prompt` | `string` | Standard VLM task prompt (`"Table Recognition:"`) |
| `target_html` | `string` | Clean rectangular `<table><tr><td>...</td></tr></table>` ground truth |

## 2. Zero-Leakage Splitting Contract

Never split pages randomly across `train`, `val`, and `test`.
**Partition strictly by `(state_code, election_id, ac_no)`** so every page of a constituency lands in exactly one split (recommended ratio: `85% train / 7.5% val / 7.5% test`).

## 3. Ground-Truth Quality Rules (Zero Fabrication)

Only include tables whose extracted votes pass **deterministic mathematical reconciliation**:
1. **Horizontal invariant**: $\sum \text{candidate votes} = \text{Total of Valid Votes}$, and $\text{Valid} + \text{Rejected} + \text{NOTA} = \text{Total}$.
2. **Vertical invariant**: Sum of booth votes equals the printed `Total EVM Votes` row (or matches ECI constituency totals within verified tolerance).
3. **Preserve source blanks**: Empty source cells MUST be emitted as `<td></td>` — never invent `0` where the source scan is blank.
4. **Preserve column order**: Keep exact left-to-right column order including rotated/multilingual candidate names and auxiliary booth suffixes (`56A`, `90B`).

## 4. Exporting Your Own State's Corpus & Fine-Tuning

```bash
# 1. Extract and verify your state's Form 20 PDFs
india-boothresults run --pdf-dir ./state_pdfs --out ./state_workspace --election-year 2024 --house assembly

# 2. Export verified Tier 1 & Tier 2 tables as JSONL
india-boothresults export-vlm-corpus --workspace ./state_workspace --out ./corpus

# 3. Fine-tune LoRA adapters on PaddleOCR-VL-1.8
python training/train_lora.py --corpus-dir ./corpus --output-dir ./lora-out --epochs 2
```

Contributions of new state layout adapters, multilingual header normalizers, and verified corpora are welcome via Pull Request!
