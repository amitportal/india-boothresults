# Form20Former: Zero-Hallucination Conservation-Constrained Multimodal Extraction Across 24 Years of Indian Booth-Level Election Returns

**Authors:** Amit Kumar & Contributors (`amitportal/india-boothresults`)  
**Date:** December 2026  
**Code, Weights & Open Dataset:** [`github.com/amitportal/india-boothresults`](https://github.com/amitportal/india-boothresults) · [`huggingface.co/amitportal/india-boothresults`](https://huggingface.co/amitportal/india-boothresults) · [`datasets/amitportal/india-boothresults`](https://huggingface.co/datasets/amitportal/india-boothresults)  
**License:** CC BY-SA 4.0

---

## Abstract

India's statutory Form 20 (*Final Result Sheet*, Rule 56C(2)(C) of the Conduct of Elections Rules, 1961) is the sole official polling-station-level vote ledger for the world's largest electorate, yet its public PDF releases span 24 years of heterogeneous digital spreadsheets, borderless text dumps, sideways/upside-down printed scans, multilingual Indic headers, and occasional Returning Officer (RO) spreadsheet bugs. General-purpose Vision-Language Models (VLMs) frequently hallucinate plausible-looking digits, silently fabricate `0` into blank cells, or misalign wide candidate columns across multi-page ballots.

We present **`Form20Former` (`india-boothresults-v2`)**, a compact (`51.99 MB` Base / `15.42 MB` distilled pure-NumPy Nano FP16) conservation-constrained multimodal architecture grounded in an empirical audit of **6,238 real Form 20 pages across 30 Gujarat elections (2002–2026)** and **1,173,436 polling stations across 11 Indian states**. `Form20Former` couples: (i) 13 codified statutory domain laws across 10 Indian scripts, (ii) a universal PDF-to-grid frontend combining rotated coordinate-stream virtual grids with a 4-way (`0°/90°/270°/180°`) orientation-probed printed-table recognizer and deterministic pixel-ink blankness masking, (iii) a 2D Row+Column Axial Transformer (`Form20AxialFormer`) trained jointly on column roles, row roles, 6 forensic cell anomalies, and table cleanliness, and (iv) a split-conformal abstention gate enforcing exact all-row vote conservation (`numeric_cells_changed = 0`, `ocr_source_acceptance = False`).

On strictly leak-free constituency-grouped held-out test splits, `Form20VisualCellNetV2` achieves **`100.0% / 100.0%`** blank-vs-printed precision/recall (**`0`** blank-to-zero fabrications), **`98.45%`** 4-way orientation accuracy, and **`95.53%`** exact cell sequence accuracy across `4,050` real PDF crops. `Form20AxialFormer-Base` (`22.85M` params) and distilled pure-NumPy `Form20AxialFormer-Nano` (`3.99M` params, `7.03 MB` `.npz`, zero PyTorch dependency) achieve **`99.89%`** / **`99.87%`** column accuracy (**`99.77%`** blind zero-header accuracy across Gujarat and 11 Indian states) and **`0 / 97` (`0.00%`) silent false accepts** on corrupted test tables at **`94.72%`** clean table coverage. Deployed end-to-end across **1,868 downloaded Gujarat Form 20 PDFs (2002–2026)**, our system achieves **`1319 / 1330` (`99.17%`, `99.32%` of valid same-AC PDFs)** post-2008 coverage (`1066 / 1330 = 80.15%` Tier 1–3 verified; `336,814` booths; `305,240` exact row-sum verified; `3,625,379` booth-candidate vote rows) and unlocks **`439 / 538` (`81.60%`)** era-isolated pre-2008 constituencies (`76,481` booths, `97.23%` row-sum verified, `486,194` vote rows) while automatically flagging official RO Excel `=SUM()` truncation defects (e.g., `2007 1-Abdasa`).

---

## 1. Introduction & Problem Formulation

Polling-station-level election returns are indispensable for electoral geography, turnout forensics, redistricting studies, and democratic accountability. In India, Chief Electoral Officer (CEO) portals publish these returns as constituency-level **Form 20** PDFs—often 10 to 40 landscape pages wide, with up to 50 contesting candidates per constituency. Crucially, practical multi-decade experience parsing Indian Form 20 archives reveals a decisive domain reality: **Form 20 vote tables are almost always machine-printed or digitally generated spreadsheets**; handwritten marks are typically confined to the Returning Officer's signature block or marginal stamps outside the tabular grid. When prior OCR or VLM pipelines fail on historical Form 20 PDFs, the root cause is rarely handwriting—it is **structural, geometric, and formatting pathology**:

1. **Rotated / sideways printed scans (`90°/270°/180°`)** and `%PDF-1.3` parser crashes (e.g., `2019 20-Kheralu`, `2002 169-ac`, `2007 156-ac`).
2. **Borderless / underscore-ruled digital PDFs** (`TEXT-NO-TABLE`, `35` pre-2008 PDFs) where `pdfplumber` finds zero drawn vector rectangles despite exact digital coordinates.
3. **Non-standard statutory column layouts**: duplicate consecutive `'Total', 'Total'` columns (`11` Surat/Bardoli 2014 ACs), left-side per-booth `'Total Voters'` and `'Vote Cast'` columns (`8` Porbandar/Fatepura 2009 ACs), `Tendered` placed before `Total`, omitted `Total of Valid Votes` where candidates + NOTA sum directly to `Total`, blank EVM auxiliary columns (`2002`), printed `'-'` zero-vote dashes (`2012` Amreli cluster), and trailing `'MAX-1'`/`'MAX-2'` derived columns (`2009 Choryasi`).
4. **Wide-ballot horizontal splits & cross-page width drift** (`±1/±2` trailing padding columns) and OCR-jittered candidate headers across pages.
5. **Official source defects**: Returning Officer Excel formula truncation (e.g., `2007 1-Abdasa`, where `=SUM()` summed only the first 3 of 6 candidates) and wrong-AC portal uploads (which must be quarantined, never forced).

Unlike unconstrained generative OCR, **election data demands zero silent hallucinations**: a system that silently invents a `0` in a blank cell or shifts a column by one position corrupts downstream political science permanently. Every component of `Form20Former` therefore obeys four hard invariants:
- **Invariant 1 (Null Preservation):** Visually or structurally blank cells remain `NULL`/`None`, never fabricated `0`.
- **Invariant 2 (Non-Mutating Structure Recovery):** Layout & neural structure layers set `numeric_cells_changed = 0`; any deterministic 2D triangulation repair emits an explicit `resolution_traces` audit receipt.
- **Invariant 3 (Explicit Verification Tiers & No Auto-Acceptance):** Only strictly reconciled native digital tables enter `tier_1_native_reconciled`; all OCR/neural outputs carry `ocr_source_acceptance = False`.
- **Invariant 4 (Strict Delimitation Era Isolation):** Pre-2008 (`boundary_vintage='pre_2008'`) and post-2008 (`boundary_vintage='post_2008'`) constituencies occupy separate SQLite databases and are never joined by AC number across the 2008 Delimitation Commission boundary.

---

## 2. Empirical Multi-Thousand-Page Corpus & Domain Knowledge Base

To avoid overfitting to narrow single-election heuristics, we audited **6,238 real Form 20 pages** (`4,251` stratified `pages.json` pages + `1,987` raw PDF pages directly via `PyMuPDF`) across all **30 Gujarat elections (2002–2026; 1,868 PDFs / 21,720 pages)** and integrated **1,173,436 clean polling booths across 11 Indian states** (`AP, BH, GJ, HP, JH, MP, PJ, RJ, UK, UP, WB` from `PS_data2009/2014/2019`).

All training and evaluation splits are partitioned deterministically via `SHA-256(state:election_id:ac_no) % 100` into **82% train / 9% validation / 9% test** so no pages from the same constituency ever leak across splits:
- **Visual Cell Corpus (`45,000` crops):** Sampled from `489` Gujarat PDFs (`1,126` pages across 21 elections, `2002–2026`) using `PyMuPDF` `page.rotation_matrix` (critical for `rot=90/180/270` PDFs, raising upright ink alignment from `~50%` to **`99.2%`**) plus genuine white interior blank patches (`36,900` train / `4,050` val / `4,050` test).
- **2D Tabular Structure & Anomaly Corpus (`13,163` tables):** `11,389` train / `895` val / `879` test combining real Gujarat tables (`2002–2026`) and `6,000` sampled 11-state real booth matrices rendered across 10 Indian script lexicons (English, Gujarati, Devanagari, Bengali, Gurmukhi, Odia, Tamil, Telugu, Kannada, Malayalam) with controlled forensic corruption injection (`digit_corruption`, `blank_to_zero`, `column_shift`, `ro_formula_truncation`).

---

## 3. Architecture: `Form20Former v2`

```mermaid
flowchart LR
    PDF["Raw Form 20 PDF (Digital / Borderless / Sideways Scan)"] --> ANative Table Layer?
    A -- "Yes" --> KB["13 Domain Laws & Preamble/Meta Stripper (numeric_cells_changed=0)"]
    A -- "Borderless Text" --> CS["Rotated Coordinate-Stream Virtual Grid (0/90/180/270)"]
    A -- "Printed Scan" --> PS["4-Way Orientation Probe + PrintedScanCellRecognizer (PP-OCRv5 + Blank Guard)"]
    CS --> KB
    PS --> KB
    KB --> L["Deterministic Layout Classifier v1.9.1 + Cross-Page Stitcher"]
    L -- "Unclassified or 0 Conservation Hits" --> AF["Form20AxialFormer-Nano (3.99M Pure-NumPy CPU, 60ms)"]
    AF --> CGSplit-Conformal & All-Row Conservation Gate
    CG -- "s(T) > q_hat or Row Violation" --> ABS["Abstain (Quarantine / Review L2)"]
    CG -- "Verified (0.00% Silent False Accept)" --> P["Parser v0.8.1 + 2D Triangulation + ECI Master"]
    L -- "Verified" --> P
    P --> DB["Era-Isolated 4-Tier SQLite (post_2008 / pre_2008, ocr_acc=False)"]
```

### 3.1 Multimodal PDF-to-Grid Frontend (`grid_extractor.py`)
1. **Coordinate-Stream Virtual Grid:** Maps `page.get_text("words")` through `page.rotation_matrix`, clusters vertical/horizontal alignments across `0°/90°/180°/270°`, and reconstructs exact digital grids (including `'-'` dash tokens) with zero OCR noise.
2. **4-Way Printed-Scan Grid Extractor (`PrintedScanCellRecognizer`):** Removes the naive `0°` early exit that trapped sideways scans. On page 1 (and any page whose confidence falls below `0.78`), probes `{0°, 90°, 270°, 180°}` on up to 8 rows using `RapidOCR (PP-OCRv5)` + deterministic pixel-ink blankness (`compute_cell_blankness`) and selects the rotation maximizing $\bar{c} \cdot \ln(1 + N_{\text{int}}) + \beta_{\text{guide/serial}}$, then caches that orientation across remaining pages. Doubtful numeric cells (`conf < 0.85`) undergo deterministic multi-threshold inset retries (`100/130/150`).

### 3.2 Specialist Neural Suite (`pollsheet_former.py`)
1. **`Form20VisualCellNetV2` (`4.39M` params, `8.39 MB` FP16):** 5-stage Residual CNN + 2-layer BiGRU trained jointly with CTC text loss, binary blankness loss (`1.5×` weight), and 4-way orientation cross-entropy on `48×192` crops.
2. **`Form20AxialFormer-Base` (`22.85M` params, `43.60 MB` FP16) & Distilled `Form20AxialFormer-Nano` (`3.99M` params, `7.03 MB` compressed `.npz`):** 2D Row-and-Column Axial Transformer consuming `256`-dim domain-engineered cell features (multi-script lexical anchors, normalized row/col magnitude ratios, exact horizontal residual cues, monotonic serial indicators, and blank masks). Predicts 15 column roles, 10 row roles, 6 per-cell forensic anomaly classes, and a document cleanliness logit. `Nano` is KL-distilled from `Base` and runs in zero-dependency pure NumPy with single-thread BLAS pinning (`~60 ms/table` on standard sheets, `118.8 ms` median across 40–60-row multi-state tables).

### 3.3 Split-Conformal Conservation Gate (Zero-Hallucination Proposition)
For any table $T$ with predicted cleanliness probability $\hat{r}(T)$, maximum cell anomaly probability $\hat{a}(T)$, and all-booth horizontal conservation rate $p(T) = \frac{1}{|B|} \sum_{b \in B} \mathbb{I}[\sum_k v_{b,k} = V_b]$, we define the nonconformity score:
$$s(T) = \max\bigl(1 - \hat{r}(T),\; 1 - p(T),\; \hat{a}(T)\bigr) \in [0, 1].$$
**Proposition 1 (Conservation-Gated Split-Conformal Abstention).** *Calibrating $\hat{q}$ on an exchangeable held-out validation split $\mathcal{D}_{\text{val}}$ and accepting $T$ under the strict contract iff $p(T) = 1.0 \;\land\; s(T) \le \hat{q} \;\land\; \hat{r}(T) \ge \tau$ guarantees that (a) every accepted table satisfies exact integer vote conservation across every polling station row with `numeric_cells_changed = 0`, and (b) any shift, blank-to-zero fabrication, digit corruption, or RO formula truncation that alters any cell without compensating corruption on the same row has $p(T) < 1$ and is rejected with probability 1, while compensating or structural corruptions are bounded at level $\alpha$ by split-conformal coverage.*

---

## 4. Experimental Results

### 4.1 Leak-Free Neural Benchmarks (`eval_report_v2.json`)

| Model | Params | FP16 Size | Test Col Acc | Blind Zero-Hdr Col Acc | Gujarat Col Acc | 11-State Col Acc | Row Acc | Anomaly F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Form20AxialFormer-Base`** | `22,852,064` | `43.60 MB` | **`99.89%`** | **`99.77%`** | `99.92%` | `99.87%` | `99.90%` | `0.9747` |
| **`Form20AxialFormer-Nano`** (pure NumPy) | `3,987,968` | `7.03 MB` | **`99.87%`** | **`99.77%`** | **`99.96%`** | `99.82%` | **`99.93%`** | `0.9707` |

- **`Form20VisualCellNetV2` (`4.39M` params, `8.39 MB` FP16, `4,050` held-out real PDF crops):** **`100.0%`** blank precision, **`100.0%`** blank recall (**`0`** blank-to-zero fabrications), **`98.45%`** 4-way orientation accuracy, **`95.53%`** exact cell sequence accuracy.
- **Combined Footprint:** **`51.99 MB`** (Base suite) / **`15.42 MB`** (pure-NumPy Nano suite).
- **Split-Conformal Zero-Hallucination Calibration:** `val_clean_median = 0.0399` vs `val_corrupt_min = 0.9953` (`q_hat = 0.35`), yielding **`0 / 97` (`0.00%`) silent false accepts** on corrupted test tables and **`287 / 303` (`94.72%`)** clean table acceptance coverage.

![Split-Conformal Abstention Separation](figures/fig3_conformal_abstention.svg)

### 4.2 Head-to-Head Comparison vs Previous Runs (Post-2008 Gujarat, 1,330 PDFs)

| System / Run | Usable Constituencies | Usable % (Valid Same-AC %) | Tier 1–3 Fully Verified | Exported Booths | Exact Row-Sum Verified | Booth-Candidate Votes | Tier 0 Remaining |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v0.3.0` (`Nano-v1`, Dec 6) | `1,248 / 1,330` | `93.83%` (`93.98%`) | `999` (`75.11%`) | `313,675` | `285,595` | `3,388,326` | `82` |
| Pre-Reboot Cascade L1/L2 (Dec 8 `02:05`) | `1,263 / 1,330` | `94.96%` (`95.11%`) | `1,006` (`75.64%`) | `316,177` | `288,164` | `3,418,562` | `67` |
| **`Form20Former v2` (`v0.4.0` Final)** | **`1,319 / 1,330`** | **`99.17%`** (**`99.32%`**) | **`1,066`** (**`80.15%`**) | **`336,814`** | **`305,240`** | **`3,625,379`** | **`11`** (`2` quarantined) |

In direct document-by-document comparison against raw cascade `result.json` across all `1,330` post-2008 PDFs, `Form20Former v2` is **strictly better on `346` constituencies** (`41` unlocked from `0` booths), ties on `909` (predominantly already-reconciled native and clean OCR docs), and yields **`+24,993` net additional exact row-sum-verified polling stations** (`+27,810` exported booths), while Pareto selection preserves prior results whenever a legacy run achieved higher verified coverage.

![Head-to-Head Progression](figures/fig2_head_to_head_progression.svg)

### 4.3 Full 24-Year Gujarat Archive Results (Post-2008 & Era-Isolated Pre-2008)

Across both strictly isolated delimitation eras (`2002–2026`, `1,868` downloaded PDFs), `Form20Former v2` exports **`1,758 / 1,868`** usable constituencies, **`413,295`** polling stations (**`379,599`** exact row-sum verified), and **`4,111,573`** booth-by-candidate vote rows—while keeping `booth-results.sqlite` (`971,937` accepted native rows) completely immutable:

- **Post-2008 (`boundary_vintage='post_2008'`):** `100.0%` on `2022 Assembly` (`182/182`), `2012 Assembly` (`182/182`), and all `20` bye-elections (`2009–2026`); `99.5%` on `2017 Assembly` (`181/182`, only missing 1 quarantined wrong-AC PDF); `99.4%` on `2024 Lok Sabha` (`174/175`); `98.9%` on `2019 Lok Sabha` (`180/182`); `98.4%` on `2014 Lok Sabha` (`179/182`); `97.8%` on `2009 Lok Sabha` (`178/182`).
- **Pre-2008 (`boundary_vintage='pre_2008'`):** Unlocked from **`0`** previously exported to **`439 / 538` (`81.60%`)** constituencies (`2002 Assembly`: `149/182 = 81.9%`; `2004 Lok Sabha`: `140/174 = 80.5%`; `2007 Assembly`: `150/182 = 82.4%`), exporting **`76,481`** booths (**`74,359` = `97.23%`** exact row-sum verified) and **`486,194`** vote rows.

![24-Year Coverage](figures/fig1_coverage_2002_2026.svg)

### 4.4 Tough-Page Verification & Official Source-Defect Forensics

| Election & Constituency | Source Failure Mode | Prev Run Verified Booths | Form20Former v2 Verified Booths | ECI Ratio / Provenance |
|---|---|---:|---:|---|
| 2019 20-Kheralu (`259797cd`) | Sideways pure scan (%PDF-1.3) + OCR header jitter | 0 | **256/256** | ECI=0.9516; T3 EVM-ver |
| 2019 155-Olpad (`8f544e3d`) | Extra leading meta cols + wide ballot | 0 | **424/424** | ECI=1.0000; T3 EVM-ver |
| 2014 169-Bardoli (`ce3b6baf`) | Duplicate consecutive 'Total','Total' subtotal col | 0 | **243/243** | ECI=1.0000; T3 EVM-ver |
| 2014 168-Choryasi (`5256e3d2`) | Leading 'Total Voters' + trailing 'MAX-1'/'MAX-2' | 0 | **353/354** | ECI=1.0001; T3 EVM-ver |
| 2017 128-Halol (`ee32c969`) | Leading extra meta col + 3-col tail | 0 | **321/322** | ECI=0.9936; T3 EVM-ver |
| 2009 173-Dangs (`d66e33e8`) | Non-standard 2009 LS layout + meta col | 0 | **316/316** | ECI=1.0000; T3 EVM-ver |
| 2009 73-Gondal (`3194f2af`) | Extra leading 'Vote Cast'/'Total Voters' cols | 0 | **123/198** | ECI=0.9964; T4 Partial |
| 2012 94-Dhari (`47735914`) | Printed '-' zero-vote dashes in candidate cells | 0 | **16/16** | ECI=0.0701; T4 Partial |
| 2002 169-Surat City (North) (`b8bfff39`) | Rotated sideways pure printed scan | 0 | **163/165** | ECI=0.7722; T4 Partial |
| 2002 176-Chikhli (`95709fb4`) | Printed scan + blank auxiliary EVM cols | 0 | **181/182** | ECI=0.9673; T3 EVM-ver |
| 2002 13-Morvi (`0ace7a3f`) | Borderless digital text / blank total cols | 0 | **34/140** | ECI=0.6822; T4 Partial |
| 2002 8-Wadhwan (`5b5516c7`) | Pre-2008 rotated / irregular digital grid | 0 | **203/203** | ECI=0.9996; T3 EVM-ver |
| 2007 156-Broach (`8e1803db`) | Sideways 2007 printed scan | 0 | **232/232** | ECI=0.9853; T3 EVM-ver |
| 2007 1-Abdasa (`9716699f`) | Official RO Excel =SUM() bug (first 3 of 6 cands) | 0 | **24/24** | ECI=0.1290; T4 Partial; defect=ro_excel_truncated_valid_sum_first_3_of_6 |

Crucially, mathematical conservation checks also surface **official archival bugs in the government source PDFs themselves**: on `2007 1-Abdasa` (`9716699f2a2df078c793`), the printed `Total of Valid Votes` column equals the exact prefix sum of only the first 3 of 6 contesting candidates (`ro_excel_truncated_valid_sum_first_3_of_6`), proving an upstream RO Excel `=SUM()` range bug rather than an extraction error. Recording such anomalies in `documents.source_defect_flags` prevents silent analytical bias without altering raw source evidence.

---

## 5. Limitations, Ethics & Reproducibility

1. **No Automatic OCR Acceptance:** Arithmetic agreement and conformal safety dramatically reduce silent errors, yet `ocr_source_acceptance = False` remains enforced on all non-native tiers; independent human source review is required before official legal or electoral certification.
2. **Residual Unrecovered PDFs:** Only `9` non-quarantined post-2008 PDFs (predominantly misaligned multi-width headers with partial L1 column drops) and the hardest degraded/Gujarati-script pre-2008 scans remain in `tier_0_unusable`, where full-page fine-tuned Vision-Language OCR (`PaddleOCR-VL-1.8` LoRA on our `23,346`-sample leak-free corpus) is the clean next step.
3. **Open Artifacts:** All code, pure-NumPy weights (`15.42 MB`), Base weights (`51.99 MB`), leak-free evaluation reports, and era-isolated datasets are released under **CC BY-SA 4.0** with zero private credentials or external API requirements.

---

## References

1. Election Commission of India (1961). *The Conduct of Elections Rules, 1961 (Statutory Rule 56C(2)(C): Form 20 Final Result Sheet)*.
2. Agarwal et al. (2020). *TCPD Indian Elections Data v2.0 (Lok Dhaba)*. Ashoka University.
3. Vovk, Gammerman, & Shafer (2005). *Algorithmic Learning in a Random World*. Springer.
4. Angelopoulos & Bates (2023). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. Foundations and Trends in Machine Learning.
5. Ho et al. (2019). *Axial Attention in Multidimensional Transformers*. arXiv:1912.12180.
6. Graves et al. (2006). *Connectionist Temporal Classification*. ICML.
7. Hinton, Vinyals, & Dean (2015). *Distilling the Knowledge in a Neural Network*. NeurIPS Workshop.
8. Huang et al. (2022). *LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking*. ACM MM.
9. Shi, Bai, & Yao (2017). *An End-to-End Trainable Neural Network for Image-Based Sequence Recognition (CRNN)*. IEEE TPAMI.
10. PaddlePaddle Authors (2025). *PP-OCRv5 and PaddleOCR-VL*.
11. Susewind (2014). *Spatial Segregation, Real Estate Markets and Electoral Politics in Urban India*.
12. Chauchard, Jensenius, Susewind et al. (2019). *Polling Station Level Electoral Returns Across 11 Indian States (2009–2019)*.
