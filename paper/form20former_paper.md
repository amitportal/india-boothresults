# Form20Former: Zero-Hallucination Conservation-Constrained Multimodal Extraction Across 24 Years of Indian Booth-Level Election Returns

**Authors:** Amit Kumar & Open-Source Contributors (`amitportal/india-boothresults`)  
**Date:** December 2026 · **Release:** `v0.4.0` · **License:** GNU Affero General Public License v3.0 (`AGPL-3.0`)  
**Open Code & CLI:** [github.com/amitportal/india-boothresults](https://github.com/amitportal/india-boothresults)  
**Trained Weights (`Form20Former-v2`) & Paper:** [huggingface.co/amitportal/india-boothresults](https://huggingface.co/amitportal/india-boothresults)  
**HuggingFace 4-Tier & VLM Dataset:** [huggingface.co/datasets/amitportal/india-boothresults](https://huggingface.co/datasets/amitportal/india-boothresults)  
**Harvard Dataverse Permanent Archive (30 Clean CSVs + 1,868 Official PDFs):** [doi.org/10.7910/DVN/FBG1EJ](https://doi.org/10.7910/DVN/FBG1EJ)

---

## Abstract

India's statutory **Form 20** (*Final Result Sheet*, Rule 56C(2)(C) of the Conduct of Elections Rules, 1961) is the sole official polling-station-level vote ledger for the world's largest democracy (~1.05 million polling stations nationwide). Yet official Chief Electoral Officer (CEO) releases span 24 years of heterogeneous digital spreadsheets, borderless rotated vector-text dumps, sideways pure-image scans, multilingual Indic headers, non-standard district templates, and occasional Returning Officer (RO) Excel bugs. Because manual digitization of Form 20 PDFs consumes the largest operational share of political war rooms, election consultancies, and electoral research labs, automating it reliably is a high-leverage public-good problem. However, general-purpose Vision-Language Models (VLMs) and unconstrained OCR pipelines are unsuitable for official election tallies: they silently hallucinate plausible digits, fabricate `0` into visually blank cells, or drift columns across 20–50 candidate ballots while incurring prohibitive API costs.

We present **`Form20Former v2` (`india-boothresults` v0.4.0)**, a compact (**51.99 MB** Base / **15.42 MB** pure-NumPy Nano FP16), 100% offline, conservation-constrained multimodal extraction framework grounded in an empirical audit of **6,238 real Form 20 pages across 30 Gujarat elections (2002–2026)** and **1,173,436 real polling stations across 11 Indian states**. `Form20Former` unifies four technical pillars: (1) **13 codified statutory domain laws** across **10 Indian scripts** operating strictly with `numeric_cells_changed = 0`; (2) a **universal PDF-to-grid frontend** combining rotated `page.rotation_matrix` coordinate-stream virtual grids (zero OCR error on borderless digital PDFs) with a **4-way (`0°/90°/270°/180°`) orientation-probed printed-scan extractor**, multi-threshold inset numeric retries, and deterministic pixel-ink blankness masking; (3) a **multimodal neural suite** pairing `Form20VisualCellNetV2` (`4.39M` params) with a 6-layer **2D Row+Column Axial Transformer** (`Form20AxialFormer-Base`, `22.85M` params) distilled via KL divergence into a zero-PyTorch pure-NumPy CPU model (`Form20AxialFormer-Nano`, `3.99M` params, `7.03 MB` `.npz`, **`~60.25 ms/table`** after eliminating 18-thread OpenBLAS lock contention); and (4) a **Conservation-Gated Split-Conformal Abstention Gate** paired with 2D horizontal×vertical algorithmic triangulation and Pareto multi-run selection.

On strictly leak-free constituency-grouped held-out test splits (`SHA-256(state:election:ac) % 100`, 82/9/9), `Form20VisualCellNetV2` achieves **`100.0% / 100.0%`** blank-vs-printed precision/recall (**`0`** blank-to-zero fabrications), **`98.45%`** 4-way orientation accuracy, and **`95.53%`** exact cell sequence accuracy across `4,050` real PDF crops. `Form20AxialFormer-Base` and distilled pure-NumPy `Nano` achieve **`99.89%`** / **`99.87%`** column accuracy (**`99.77%`** even when every header is blanked out across Gujarat and 11 Indian states), **`99.90%`** / **`99.93%`** row accuracy, and **`0 / 97` (`0.00%`) silent false accepts** on corrupted held-out test tables at **`94.72%`** clean table coverage (`conformal_q = 0.35`). Deployed end-to-end across all **1,868 downloaded Gujarat Form 20 PDFs (2002–2026)**, `Form20Former v2` reaches **`1,319 / 1,330` (`99.17%`, `99.32%` of valid same-AC PDFs)** post-2008 coverage (`1,066` Tier 1–3 fully verified; `336,814` booths; `305,240` exact row-sum verified; `3,625,379` vote rows; strictly improving **`346`** constituencies by **`+24,993`** verified booths over prior cascade runs) and unlocks **`439 / 538` (`81.60%`)** era-isolated pre-2008 constituencies (`76,481` booths, `97.23%` row-sum verified, `486,194` vote rows) while forensically exposing official RO Excel `=SUM()` truncation defects (e.g., `2007 1-Abdasa`). All code, weights, datasets, and 1,868 standardized official PDFs are released openly under **GNU Affero General Public License v3.0 (`AGPL-3.0`)**.

---

## 1. Introduction, Democratic Motivation & Formal Problem Formulation

### 1.1 Why Booth-Level Form 20 Is the Backbone of Indian Electoral Analysis

Constituency-level election aggregates—such as those curated in Lok Dhaba (Agarwal et al., 2020; Jensenius & Verniers, 2017)—tell us *who won* an Assembly or Parliamentary seat, but they conceal *where* and *among whom* electoral realignments occur. Under Rule 56C(2)(C) of India's Conduct of Elections Rules, 1961, the Returning Officer of every Assembly Constituency (AC) must publish **Form 20 (Final Result Sheet)**: a multi-page polling-station-wise vote matrix recording every contesting candidate's votes alongside `Total of Valid Votes`, `No. of Rejected Votes`, `NOTA` (since 2013/2014), `Total`, and `No. of Tendered Votes` for every single polling booth, followed by `Total Votes Polled at Polling Stations (EVM)`, `Total Votes Polled on Postal Ballot Papers`, and `Total Votes Polled (Grand Total)`.

With roughly 200 to 450 polling stations per constituency and over 1.05 million polling stations nationally, Form 20 is the sole primary ledger enabling booth-level turnout studies, spatial segregation mapping (Susewind, 2014), booth-to-census alignment, delimitation auditing, and local democratic accountability. Yet in practice, digitizing Form 20 PDFs has remained **the single largest operational expense and labor bottleneck in Indian election war rooms, political consultancies, and academic research teams**. Every election cycle, organizations pay large teams of manual data-entry operators for weeks to re-type millions of tabular cells from heterogeneous CEO PDFs—and then fund secondary audit teams to catch human transcription errors.

### 1.2 Why Unconstrained Generative VLMs Fail on Election Data

Modern frontier Vision-Language Models (VLMs) and generic document-OCR APIs appear tempting for automating Form 20 digitization, yet fail along three structural axes:

1. **Silent Hallucination Risk:** Generative decoders optimize token likelihood rather than integer conservation. When encountering faint ink, grey photocopy noise, or visually blank cells, VLMs routinely hallucinate plausible integers or silently write `0` into blank cells. In electoral data, a blank cell (`NULL`) is semantically distinct from `0` (it may indicate an unfunctional station, a repolled EVM, or an omitted legacy metric); silent blank-to-zero fabrication permanently biases turnout and vote-share statistics.
2. **Wide-Ballot Structural Drift:** Indian Form 20 tables frequently span 15 to 50 contesting candidates across landscape pages with narrow vertical headers and horizontal multi-page splits. Autoregressive HTML/Markdown table generators frequently drop or shift a single column mid-table, silently transferring votes from Candidate $k$ to Candidate $k+1$ across hundreds of polling booths.
3. **Prohibitive Cost & Opacity:** Sending tens of thousands of high-DPI pages across 28 states and 8 Union Territories to paid commercial Vision APIs locks public electoral data behind a recurring paywall and lacks deterministic provenance receipts.

### 1.3 Formal Problem Definition & Four Non-Negotiable Integrity Invariants

Let a Form 20 PDF document $D$ consist of $P$ pages published for state $S$, election $E$, and Assembly Constituency $a$. Each polling station row $b \in B(D)$ contains an optional station identifier, $K$ candidate vote cells $v_{b,1}, \dots, v_{b,K} \in \mathbb{Z}_{\ge 0} \cup \{\bot\}$ (where $\bot$ denotes a source blank/`NULL`), and booth-level summary metrics $(V_b, R_b, N_b, T_b, W_b) \in (\mathbb{Z}_{\ge 0} \cup \{\bot\})^5$ representing Valid, Rejected, NOTA, Total, and Tendered votes. Statutory vote conservation imposes two coupled exact integer constraints whenever the relevant cells are non-blank:

$$\text{(Horizontal Conservation)} \quad \sum_{k=1}^{K} v_{b,k} = V_b, \qquad V_b + R_b + N_b = T_b \quad \forall b \in B(D),$$

$$\text{(Vertical Conservation)} \quad \sum_{b \in B(D)} v_{b,k} = E_k^{\text{EVM}}, \qquad E_k^{\text{EVM}} + E_k^{\text{Postal}} = E_k^{\text{Grand}} \quad \forall k \in \{1,\dots,K\}.$$

Every algorithm, neural model, and export layer in `Form20Former v2` is engineered around **four hard data-integrity invariants**:

> **Invariant 1 (Null Preservation):** Visually or structurally blank source cells remain `NULL`/`None`, never fabricated `0`, unless exact horizontal conservation over printed peers deterministically proves an unfunctional or zero-vote cell with an explicit audit trace.  
> **Invariant 2 (Non-Mutating Structural Inference):** All layout cleanup, domain-law column stripping, coordinate-stream reconstruction, header unification, and neural table-structure inference layers strictly enforce `numeric_cells_changed = 0`. Any downstream deterministic 2D repair emits an explicit JSON receipt in `resolution_traces`.  
> **Invariant 3 (Explicit Verification Tiers & Zero Automatic OCR Acceptance):** Strictly reconciled native vector PDFs are isolated in `tier_1_native_reconciled` (`booth-results.sqlite`, immutable). Every OCR, coordinate-stream, or neural extraction carries `ocr_source_acceptance = False` and explicit tier provenance (`tier_2`–`tier_4` or `tier_0_unusable`). Arithmetic agreement never replaces independent human source certification.  
> **Invariant 4 (Strict Delimitation Era Isolation):** Because India's 2008 Delimitation Commission (Delimitation Commission of India, 2008) redrew and renumbered Assembly Constituencies, pre-2008 (`2002`, `2004`, `2007`; `boundary_vintage='pre_2008'`) and post-2008 (`2009–2026`; `boundary_vintage='post_2008'`) extractions reside in strictly separate SQLite databases and carry explicit `delimitation_era` tags in public CSVs so AC numbers are never silently joined across 2008.

---

## 2. Empirical Audit of 6,238 Historical Pages & Taxonomy of 13 Structural Pathologies

### 2.1 Multi-Thousand-Page Stratified Corpus Audit

Rather than designing brittle heuristics from a handful of recent PDFs, we conducted a stratified empirical audit of **6,238 real Form 20 pages** (`4,251` sampled `pages.json` pages plus `1,987` raw PDF pages inspected directly via `PyMuPDF`) covering **all 30 Gujarat elections from 2002 to 2026 (`1,868` downloaded PDFs, `21,720` total pages)**, augmented with **1,173,436 clean real polling stations across 11 Indian states** (`AP, BH, GJ, HP, JH, MP, PJ, RJ, UK, UP, WB` from `PS_data2009/2014/2019`; Chauchard et al., 2019) and real operator review notes collected in `.local/platform/operator-suggestions.jsonl`.

### 2.2 Core Empirical Discovery: Printed/Digitized Grids vs Marginal Handwriting

A pervasive misconception in Indian election digitization is that archival Form 20 PDFs fail automated extraction because they are handwritten. Our 6,238-page audit—confirming decades of practical field experience—establishes the opposite: **Form 20 vote tables are overwhelmingly machine-printed spreadsheets or digital exports, even in 2002, 2004, and 2007**. Handwritten ink is almost exclusively restricted to the Returning Officer's signature block, date, or official rubber stamps *outside* the tabular grid. When prior OCR engines and PDF parsers failed on historical Gujarat PDFs, the root causes fell into **13 recurring structural, geometric, and upstream-spreadsheet pathologies**, codified in `knowledge_base.py` (`FORM20_DOMAIN_LAWS`, Table 1).

#### Table 1: Complete Taxonomy of 13 Codified Form 20 Domain Laws & Failure Modes

| ID | Pathology / Statutory Law | Failure Mechanism | Observed Archive Clusters | Non-Mutating Remedy (`numeric_cells_changed=0`) |
|---|---|---|---|---|
| **L1** | **Boxed Preamble Banners** | Constituency title / elector banners merged into table rows 0..3 | 2002 1-Abdasa, 2004 LS | Header-signal gate strips non-table preambles (0 cell edits) |
| **L2** | **Uncontested Empty Placeholder Cols** | 100%-blank columns ('D'..'H') padding candidate span | 2002–2007 pre-2008 PDFs | All-blank body-column pruning before layout classification |
| **L3** | **Duplicate Consecutive 'Total' Cols** | Two identical subtotal columns printed back-to-back | 11 Surat/Bardoli 2014 ACs | Exact-equality adjacent duplicate column drop |
| **L4** | **Leading Extra Turnout/Round Meta** | Left-side 'Table No.', 'Round No.', 'Total Voters', 'Vote Cast' | 8 Porbandar/Fatepura 2009 ACs, Halol, Choryasi | Header-anchored metadata column stripping before cand_start |
| **L5** | **Trailing Derived Columns** | Right-edge 'MAX-1', 'MAX-2', '1-XAM', '% Vote Share' | 2009 Choryasi, multi-state | Suffix-pattern trailing derived column stripping |
| **L6** | **Non-Standard Statutory Tail Orders** | Tendered before Total; omitted Valid Votes (Cands+NOTA=Total) | 2014 AC 140, 2017 AC 170, 3-col tails | Layout classifier v1.9.1 explicit tail templates |
| **L7** | **Shadow-Bold Double-Struck Glyphs** | Offset duplicate text: '2255--TTAARRAABBHH--33', '110000' | Visnagar / Tarabh digital PDFs | Lossless paired-character deduplication verified by row sums |
| **L8** | **Backwards Vertical Header Text** | Rotated glyphs emitted in reverse ('latoT', ')ATON(', 'setoVdilaV') | 2007 AC 53 Kundla & vertical PDFs | Reversed-token lexicon detection & deterministic restoration |
| **L9** | **Borderless Digital Tables (rot=90)** | Crisp vector text with 0 drawn lines (TEXT-NO-TABLE) | 35 pre-2008 PDFs (Kalawad, Jodiya, Tankara) | page.rotation_matrix coordinate-stream virtual grid |
| **L10** | **Sideways Pure Scans & Header Jitter** | %PDF-1.3 portrait sideways scans; 2-char OCR header drift p2..N | 2019 Kheralu, 2007 Broach, 2002 Chikhli | 4-way probe + blank guard + same-column_map header unification |
| **L11** | **Printed '-' Dashes & Blank 2002 Aux** | '-'/'--'/'NIL' zero-vote cells; blank Rejected/Tendered/Total | 4 Amreli 2012 ACs; 2002 EVM sheets | Row-sum-gated dash->0 under legacy_review; blanks kept NULL |
| **L12** | **Wide-Ballot Horizontal Splits & Drift** | 20–50 candidates split across p1/p2; +/-1 trailing blank cols | 39 post-2008 multi-width Tier-0 PDFs | Pre-neural horizontal split stitcher + width harmonization |
| **L13** | **Official RO Excel =SUM() Truncation** | Government spreadsheet sums only first k of N candidates | 2007 1-Abdasa (3 of 6); 4 post-2008 docs | Prefix-sum forensic detector -> explicit source_defect_flags |

### 2.3 Authentic Full-Page Messy PDF Resolution Showcases

To demonstrate how these pathologies compound on real official documents—and how `Form20Former v2` resolves them end-to-end without paid APIs—Figures 1 and 2 show two actual CEO Gujarat PDFs that yielded **0 booths** under all prior parsers.

![Figure 1: Full-Page Messy PDF Resolution Showcase — 2019 Lok Sabha, AC 20 Kheralu (%PDF-1.3 sideways pure scan: 0 -> 256/256 verified booths)](figures/fig_messy_fullpage_showcase.png)

In **Figure 1 (`2019 Lok Sabha — AC 20 Kheralu`, `259797cdcbde27648b0a`)**, the official 21-page `%PDF-1.3` file contains **zero digital text characters** and **zero vector lines**, with the landscape 19-column vote matrix scanned sideways inside an A4 portrait frame. Standard `pdfplumber` crashes or returns empty pages; naive OCR without orientation probing reads garbage; naive OCR with upright rotation extracted only Page 1 (`13` booths) because 2-character OCR jitter across Pages 1–2 caused strict schema checks to reject Pages 2–21. Our 4-way orientation probe (`90° CW`, `mean conf = 0.93` vs `0.48`), Hough deskew, blankness mask, and cross-page `column_map` header unification recover **`256 / 256` (`100.00%`) exact row-sum-verified polling stations** (`ECI master coverage ratio = 0.9516`, Tier 3 EVM-Verified).

![Figure 2: Historical 24-Year-Old 4-Strip Scanned PDF Showcase — 2002 Assembly, AC 176 Chikhli (ST) (0 -> 181/182 verified booths, ECI Ratio = 0.9673)](figures/fig_messy_2002_chikhli_fullpage.png)

In **Figure 2 (`2002 Assembly — AC 176 Chikhli (ST)`, `95709fb43a258a0b8ea3`)**, a 24-year-old photocopied Form 20 stored as 4 stitched image strips per page with faint ruled lines and blank EVM auxiliary columns is resolved to **`181 / 182` exact row-sum-verified booths** (`ECI ratio = 0.9673`) while preserving every blank auxiliary cell strictly as `NULL`.

### 2.4 Real-PDF Crop Pathology & Step-by-Step Processing Gallery

Figure 3 zooms directly into **six genuine pixel crops** extracted from official Gujarat Form 20 PDFs (`2002–2019`), illustrating the exact failure mode encountered by naive OCR/VLMs and the corresponding deterministic + neural processing step inside `Form20Former v2`.

![Figure 3: Six Real Form 20 Crop Pathologies — Authentic Pixel Crops, Naive OCR Failure Modes, and Form20Former Processing Steps](figures/fig_crop_pathology_gallery.png)

Each crop reflects a concrete algorithmic defense in our production pipeline:
- **Crop 1 (Vertical Header & Cross-Page Jitter, `2019 20-Kheralu`):** Tall narrow candidate cells (`height / width > 1.7`) are rotated `90° CW` prior to text recognition (`SURAJKUMAR MAHENDRABHAI PARMAR`), and same-`column_map` header unification merges 1–2 character OCR drift across continuation pages (`13 → 256/256` booths).
- **Crop 2 (Grey Scan Background & Border Bleed, `2002 176-Chikhli`):** Low-confidence or non-integer numeric crops (`conf < 0.85`) undergo 2-pixel border inset stripping and multi-threshold binarization (`t ∈ {100, 130, 150}` in `numeric_retry_crops()`), eliminating ruled-line bleed before 2D row×column single-digit confusion triangulation.
- **Crop 3 (Genuine Blank Cell vs Printed Ink, `2002 176-Chikhli`):** Deterministic interior `ink_ratio` and connected-component `max_blob_area` filtering (`compute_cell_blankness()`) coupled with `Form20VisualCellNetV2` (`100.0%/100.0%` blank P/R) ensures scan speckles never trigger blank-to-zero hallucinations.
- **Crop 4 (Borderless `rot=90` Digital Table, `2002 27-Kalawad`):** With `0` drawn vector rectangles, `pdfplumber` returns `0` tables; projecting `page.get_text("words")` through `page.rotation_matrix` recovers the exact digital grid with zero OCR error.
- **Crop 5 (Backwards Vertical Text & Shadow-Bold Glyphs, `2007 53-Kundla`):** Reversed character streams (`latoT`, `setoVdilaV`) and offset shadow-bold duplicates (`2255--TTAARRAABBHH--33`, `110000`) are restored losslessly before layout classification (`numeric_cells_changed = 0`).
- **Crop 6 (Official Returning Officer Excel `=SUM()` Bug, `2007 1-Abdasa`):** Booth 1 (`Cher Nani`) prints candidate votes `[35, 17, 79, 247, 93, 32]` (true sum `503`) alongside printed `Valid = 131` (`35 + 17 + 79 = 131`!), and identical prefix-3 truncation repeats on Booths 2 (`23+7+9=39`), 3 (`13+8+35=56`), and 4 (`23+16+55=94`). Rather than dropping the constituency or fabricating totals, `detect_ro_formula_truncation()` preserves every raw official vote and emits `source_defect_flags = 'ro_excel_truncated_valid_sum_first_3_of_6'`.

---

## 3. Universal Multimodal PDF-to-Grid Frontend (`grid_extractor.py` & `deskew.py`)

Every PDF enters a tiered, non-destructive extraction cascade (`native vector → rotated coordinate-stream virtual grid → 4-way orientation-probed printed-scan grid`) so clean digital integers are never degraded by rasterization, while borderless digital files and sideways pure scans both converge to a unified `pages.json`-compatible 2D cell matrix.

### 3.1 Algorithm 1: Rotated Coordinate-Stream Virtual Grid Reconstruction

```text
Algorithm 1: Rotated Coordinate-Stream Virtual Grid (extract_coordinate_stream_tables)
Input : PyMuPDF page P with rotation angle rho in {0, 90, 180, 270}
Output: Reconstructed 2D text grid G with exact digital integers (zero OCR)
1.  Extract word tuples W = P.get_text("words")  # (x0, y0, x1, y1, text, block, line, word)
2.  Transform every word box into upright display coordinates: R_w <- Rect(w.bbox) * P.rotation_matrix
3.  Sort words by vertical midpoint y_mid(R_w) and cluster into row bands via 1D tolerance
    clustering _cluster_1d(y_mids, tol = 0.45 * median_word_height)
4.  Identify numeric body rows (>= 4 integer or '-' dash tokens) and collect right-edge/center
    x-coordinates of all numeric tokens to form canonical column centers C = _cluster_1d(x_centers, tol_x)
5.  Assign every word in header and body rows to its nearest column bin c in C; concatenate
    multi-word header/station tokens preserving left-to-right order and literal '-' dashes
6.  Validate structural density (>= 3 numeric rows, >= 5 columns); return G (numeric_cells_changed = 0)
```

On the 35 pre-2008 `TEXT-NO-TABLE` PDFs (e.g., `2002 AC 27 Kalawad`, `2002/2004 Jodiya`, `2007 Tankara`), Algorithm 1 eliminates OCR entirely and recovers exact digital integers directly from the PDF text stream.

### 3.2 Algorithm 2: 4-Way Orientation-Probed Printed-Scan Extractor & Blank Guard

Earlier grid extractors failed on sideways scans because they short-circuited at `rot = 0°` whenever any horizontal/vertical lines existed (a sideways table still has perpendicular ruled lines at `0°`!). We replace this with an explicit **4-way orientation probe (`PrintedScanCellRecognizer`)** combined with deterministic pixel-ink blankness masking and per-document rotation caching:

```text
Algorithm 2: 4-Way Orientation-Probed Printed-Scan Grid Extractor
Input : Pure-scan PDF D (pages 1..P), RapidOCR PP-OCRv5 recognizer R, DPI = 200
Output: Deskewed 2D string matrices + deterministic boolean visual_blank masks per page
1.  cached_rot <- None
2.  For each page p = 1..P:
3.      Render grayscale/BGR raster I_p at 200 DPI; apply projection-variance/Hough deskew (-6°..+6°)
4.      If cached_rot is not None:
5.          Try G <- extract_visual_grid_and_cells(I_p, rotation_deg = cached_rot)
6.          Recognize full grid with R; if mean_conf >= 0.78 and pure_ints >= 12: accept & continue
7.      Probe candidate rotations theta in {0°, 90°, 270°, 180°}:
8.          G_theta <- morphological horizontal/vertical ruled-line intersection (5..55 cols)
9.          For each cell (r, c) in top 8 rows of G_theta:
10.             Compute interior mask (trimmed 12% margin) -> ink_ratio, max_blob_area
11.             visual_blank[r, c] <- (ink_ratio < tau_ink) AND (max_blob_area < tau_blob)
12.             If NOT visual_blank[r, c]:
13.                 Crop tight ink box; if r < 3 and height > 1.7 * width: rotate 90° CW
14.                 Read with R; if r >= 2 and (conf < 0.85 or non-integer):
15.                     Retry numeric_retry_crops() (2-px border inset, binary thresholds 100/130/150)
16.         Score rotation: J(theta) = mean_conf * ln(1 + N_pure_int) + 0.45 * I[guide 1..4] + 0.35 * I[serial 1..3]
17.     Select theta* = argmax_theta J(theta); set cached_rot <- theta* and recognize remaining rows of p
18. Return page matrices with visual_blank masks (blank cells strictly emitted as None/NULL)
```

Across real scanned PDFs, upright orientations score `mean_conf ∈ [0.91, 0.96]` with positive guide/serial bonuses, whereas `90°/180°/270°` misorientations drop to `0.45–0.73`, yielding unambiguous orientation selection on Page 1 and amortizing probe overhead across Pages $2\dots P$ via `cached_rot`.

---

## 4. `Form20Former v2` Neural Architecture, Feature Engineering & Pure-NumPy Distillation

### 4.1 Leak-Free Constituency-Grouped Partitioning & Rotation-Aligned Crop Sampling

A critical methodological pitfall in document-AI benchmarks is **page-level random splitting**: if Page 1 of an Assembly Constituency appears in `train` and Page 2 appears in `test`, models memorize candidate names and column widths rather than generalizing to unseen elections. We eliminate cross-split leakage via deterministic hashing:

$$\text{split}(S, E, a) = \begin{cases} \text{train} & \text{if } \text{SHA-256}(S \| E \| a) \bmod 100 < 82, \\ \text{val} & \text{if } 82 \le \text{SHA-256}(S \| E \| a) \bmod 100 < 91, \\ \text{test} & \text{otherwise } (9\%). \end{cases}$$

This partition governs both multimodal training corpora:
- **Real-PDF Visual Cell Corpus (`45,000` crops):** Sampled from `489` Gujarat PDFs (`1,126` pages across 21 elections, `2002–2026`: `36,900` train / `4,050` val / `4,050` test), mixing real text/digit cells with genuine white interior blank patches. Projecting `pdfplumber` coordinates through `page.rotation_matrix` before cropping was decisive: on `rot ∈ {90, 180, 270}` PDFs, naive unrotated coordinates yielded only ~50% ink-aligned crops, whereas `page.rotation_matrix` raised upright ink alignment to **`99.2%`**.
- **2D Tabular Structure & Forensic Anomaly Corpus (`13,163` tables):** `11,389` train / `895` val / `879` test tables combining real Gujarat tables (`2002–2026`) with `6,000` sampled real 11-state polling-station matrices rendered across our **10-script Indian header lexicon** (`English, Gujarati, Devanagari, Bengali, Gurmukhi, Odia, Tamil, Telugu, Kannada, Malayalam`) and augmented with controlled forensic corruption synthesis (`digit_corruption`, `blank_to_zero`, `column_shift`, `ro_formula_truncation`, and `blind_zero_header` masking where 100% of header cells are erased).

### 4.2 `Form20VisualCellNetV2` (`4.39M` Params, `8.39 MB` FP16)

`Form20VisualCellNetV2` processes fixed `48 × 192` grayscale cell crops through a 5-stage Residual CNN backbone (He et al., 2016) followed by a 2-layer Bidirectional GRU (Shi et al., 2017) with three joint heads: (i) a CTC character sequence decoder (Graves et al., 2006), (ii) a binary blank-vs-printed classifier weighted at `1.5×` to penalize blank-to-zero fabrications asymmetrically, and (iii) a 4-way (`0°/90°/180°/270°`) cell orientation classifier (`0.5×` weight):

$$\mathcal{L}_{\text{vis}} = \mathcal{L}_{\text{CTC}}(y_{\text{seq}}, \hat{y}_{\text{seq}}) + 1.5\,\mathcal{L}_{\text{BCE}}(y_{\text{blank}}, \hat{y}_{\text{blank}}) + 0.5\,\mathcal{L}_{\text{CE}}(y_{\text{orient}}, \hat{y}_{\text{orient}}).$$

### 4.3 256-Dimensional Domain-Engineered 2D Cell Representation

Rather than relying on brittle raw text embeddings that fail across regional Indian scripts or blank headers, `Form20AxialFormer` encodes every cell $(r, c)$ of a table $T \in \mathbb{R}^{R \times C \times 256}$ using **256 domain-engineered features** (`extract_2d_cell_features` in `pollsheet_former.py`):
1. **Morphology & Null Signals (17 dims):** Structural blank flag, visual blank mask, zero/positive/magnitude buckets (`1`-digit, `<50`, `<500`, `>=500`), decimal/auxiliary-booth (`56A`, `90(A)`)/combined-booth patterns, alphabetic & Indic-Unicode flags, dummy-header indicator, inline party tag `(BJP)/(INC)/(IND)`, reversed-metric marker, and preamble-banner signal.
2. **Overflow-Safe Magnitude & Distribution Ratios (4 dims):** Clamped log-magnitude $\ln(1 + \min(v_{r,c}, 10^{12})) / 12$ (guarding against arbitrary-precision `> int64` OCR concatenations that otherwise crash NumPy `ufunc` loops), digit-length ratio, row-normalized ratio $v_{r,c} / \max_j v_{r,j}$, and column-mean ratio $v_{r,c} / \bar{v}_{\cdot,c}$.
3. **Exact Conservation & Structural Algebra Cues (14 dims):** Per-cell indicators firing when $v_{r,c}$ equals the left prefix sum of preceding candidate cells (standard Form 20), Form-20A NOTA-before-Valid prefix sum, omitted-Valid total sum, RO prefix-truncation sum, duplicate adjacent equality (`v[r,c] == v[r,c-1]`), monotonic serial increment (`+1`), vertical column sum match, auxiliary booth delta, column serial-reset rate, all-blank column flag, and row/column numeric & empty densities.
4. **10-Script Multi-Lingual Anchor & Hashed Character Trigram Features (221 dims):** Normalized lexical anchor hits across all 10 Indian scripts (`MULTISCRIPT_HEADER_LEXICON`) plus position-encoded hashed character trigrams, which are zeroed out during blind zero-header training so the axial attention layers learn to infer column roles purely from conservation algebra and numeric distributions.

### 4.4 `Form20AxialFormer-Base` (`22.85M`), KL Distillation to Pure-NumPy `Nano` (`3.99M`), and 22× OpenBLAS Optimization

`Form20AxialFormer-Base` (`d_model = 384`, 6 layers, 6 heads, `22,852,064` params, `43.60 MB` FP16) alternates **Row-wise Multi-Head Self-Attention** (capturing horizontal candidate-to-Valid-to-Total conservation across wide ballots) and **Column-wise Multi-Head Self-Attention** (capturing vertical serial monotonicity, repeated headers, and EVM/Postal/Grand Total rows) (Ho et al., 2019; Vaswani et al., 2017). Four task heads predict:
- **15 Column Roles** (`serial_no`, `booth_id`, `station_name`, `candidate_votes`, `valid_votes`, `rejected_votes`, `nota`, `total_votes`, `tendered_votes`, `extra_meta`, `duplicate_total`, `derived_trailing`, `blank_placeholder`, `combined_id`, `unknown`),
- **10 Row Roles** (`preamble`, `header_top`, `header_names`, `guide_row`, `booth_data`, `evm_total`, `postal_total`, `grand_total`, `subtotal_carry`, `noise_footer`),
- **6 Per-Cell Forensic Anomalies** (`clean`, `digit_corruption`, `blank_to_zero`, `column_shift`, `ro_formula_truncation`, `merged_cell`), and
- **1 Document Cleanliness Probability** $\hat{r}(T) \in [0, 1]$.

To run instantaneously on laptops with **zero GPU and zero PyTorch installation**, we distill `Base` into **`Form20AxialFormer-Nano`** (`d_model = 192`, 4 layers, 4 heads, `3,987,968` params, `7.03 MB` compressed FP16 `.npz`) using temperature-scaled KL divergence (Hinton et al., 2015) combined with ground-truth supervision, and execute it in pure NumPy (`NumpyPollSheetFormer`).

**Critical Systems Finding (22.4× CPU Speedup):** During initial live-daemon deployment on an 18-thread laptop CPU, pure-NumPy `Nano` inference unexpectedly consumed `1,352 ms/table` and spawned `43` threads burning `400%` CPU. Profiling revealed OpenBLAS thread-pool lock thrashing across small `[40 × 192]` attention GEMMs. Dynamically pinning BLAS to a single thread via `ctypes` (`openblas_set_num_threads(1)` / `scipy_openblas_set_num_threads64_(1)` / `MKL_Set_Num_Threads(1)`) inside `_pin_single_thread_blas_for_numpy()` reduced inference latency **22.4× — from `1,352 ms` to `60.25 ms/table`** on standard sheets (`118.8 ms` median across 40–60-row multi-state tables) and dropped live daemon CPU overhead to a single clean thread.

---

## 5. Conservation-Gated Split-Conformal Abstention & 2D Algorithmic Triangulation

### 5.1 Proposition 1: Zero-Hallucination Conservation-Gated Split-Conformal Abstention

For any candidate table structure prediction $T$ emitted by `Form20AxialFormer`, let $\hat{r}(T) \in [0, 1]$ denote predicted cleanliness probability, $\hat{a}(T) = \max_{r,c} \bigl(1 - P(\text{clean}_{r,c})\bigr)$ denote maximum per-cell anomaly probability, and $p(T) = \frac{1}{|B|} \sum_{b \in B} \mathbb{I}\bigl[\sum_{k=1}^K v_{b,k} = V_b\bigr]$ denote the empirical all-booth exact horizontal conservation rate. Following split-conformal prediction (Vovk et al., 2005; Angelopoulos & Bates, 2023) and selective classification (Geifman & El-Yaniv, 2017), we define the bounded nonconformity score:

$$s(T) = \max\bigl(1 - \hat{r}(T),\; 1 - p(T),\; \hat{a}(T)\bigr) \in [0, 1].$$

> **Proposition 1 (Zero-Hallucination Conservation-Gated Split-Conformal Abstention).** *Let $\hat{q}$ be the empirical $(1 - \alpha)(1 + 1/n_{\text{val}})$ quantile of $s(T)$ calibrated on an exchangeable held-out validation split $\mathcal{D}_{\text{val}}$, and accept a neural table decoding $T$ under the strict zero-hallucination contract if and only if $p(T) = 1.0 \;\land\; s(T) \le \hat{q} \;\land\; \hat{r}(T) \ge \tau$. Then:*  
> *(a) **Deterministic Conservation Closure:** Every accepted table satisfies exact integer vote conservation across every single polling station row with `numeric_cells_changed = 0`.*  
> *(b) **Zero Uncompensated Silent Corruption:** Any single-cell digit corruption, blank-to-zero fabrication on a non-zero blank, column shift, or prefix RO formula truncation that changes $\sum_k v_{b,k} - V_b \ne 0$ on even one booth row yields $p(T) < 1$ and is deterministically rejected with probability 1.*  
> *(c) **Conformal Risk Control on Compensating Corruptions:** For any residual structural or compensating corruption exchangeable with $\mathcal{D}_{\text{val}}$, the silent false-acceptance probability is distribution-free upper-bounded by $\alpha$.*

*Proof Sketch.* Part (a) follows directly from the hard conjunction $p(T) = 1.0$ over the unmodified integer matrix (`numeric_cells_changed = 0`). For Part (b), if any uncompensated perturbation alters a candidate cell $v_{b,k}$ by $\Delta \ne 0$ or shifts a column across any row $b \in B$, then $\sum_k v'_{b,k} = \sum_k v_{b,k} + \Delta \ne V_b$, forcing $p(T) \le 1 - 1/|B| < 1$ and failing the acceptance conjunct deterministically. Part (c) follows from the standard exchangeability theorem of split-conformal prediction on $s(T)$ (Vovk et al., 2005). $\square$

### 5.2 Algorithm 3: Cross-Page Stitching, 2D Triangulation & Pareto Selection

After per-page cleanup and neural structure decoding, whole-document recovery runs in a **strictly ordered pipeline** (`layout.py` → `parse.py v0.8.1` → `triangulate.py` → `usable_extractor.py`):

```text
Algorithm 3: Whole-Document Stitching, 2D Algorithmic Triangulation & Pareto Selection
1.  Cross-Page Horizontal Wide-Ballot Stitching (BEFORE zero-sum neural fallback!):
      Detect adjacent page pairs (p, p+1) sharing identical booth serial sequences where p is
      unclassified (left candidates) and p+1 fails horizontal sums (right candidates + totals).
      Stitch columns horizontally ONLY if stitched rows prove exact conservation (>= 80% rows).
      [Ordering invariant: running zero-sum neural fallback BEFORE stitching falsely re-labels
       the right half of split ballots; placing it AFTER stitching prevents all false splits.]
2.  Post-Stitch Zero-Sum Neural Fallback & Cross-Page OCR Header Unification:
      For any still-unclassified or 0-sum-hit page, trim trailing 100%-empty columns and invoke
      conservation-gated Form20AxialFormer-Nano. Unify 1-2 char OCR header jitter across
      scanned pages sharing identical column_map tuples.
3.  Conservative Parsing (v0.8.1) & 2D Algorithmic Triangulation (triangulate.py):
      a. Standardize auxiliary booth IDs ('56-A', '56(A)', '56/A', '1/326' -> '56A', '1').
      b. Legacy printed '-'/'--'/'NIL' -> 0 ONLY when sum(cands) == valid_votes closes exactly.
      c. Drop redundant all-zero duplicate booth rows when a counted peer exists.
      d. Subset-blank zero fill & single-blank imputation ONLY when horizontal & vertical sums agree.
      e. Split merged adjacent numeric tokens ('13 9', '48' -> 4, 8) ONLY on unique sum closure.
      f. Repair classic 1-digit OCR confusions (3<->8, 1<->7, 5<->6, 0<->8, 0<->6, 2<->7, 1<->4, 0<->9)
         ONLY when confirmed simultaneously by horizontal row sum AND vertical column/total sum.
      g. Verify constituency identity via ECI vote-vector cosine similarity; quarantine wrong-AC PDFs.
      h. Run detect_ro_formula_truncation(); record explicit source_defect_flags without mutating votes.
4.  Pareto Best-of-Both Multi-Run Selection (usable_extractor.py):
      Compare legacy cascade result.json against additive Form20Former v2 sidecar on
      (exact_row_sum_verified_booths, total_exported_booths, verification_tier). Always retain the
      strictly higher verified candidate so upgrades achieve monotonic improvement (0 regressions).
```

---

## 6. Comprehensive Empirical Evaluation (24 Years of Gujarat & 11 Indian States)

### 6.1 Held-Out Leak-Free Neural & Split-Conformal Benchmarks (`eval_report_v2.json`)

#### Table 2: Held-Out Leak-Free Tabular Structure Benchmarks (`Form20AxialFormer` vs `Nano-v1`)

| Model | Params | FP16 / `.npz` | Test Col Acc | Blind Zero-Hdr Col Acc | Gujarat Col Acc | 11-State Col Acc | Row Acc | Anomaly F1 | CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Form20StructNet` (`Nano-v1`, legacy) | `303,117` | `1.18 MB` | `99.62%` | `99.19%` | `99.62%` | — | — | — | `10.5 ms` |
| **`Form20AxialFormer-Base` (`v2`)** | `22,852,064` | `43.60 MB` | **`99.89%`** | **`99.77%`** | `99.92%` | **`99.87%`** | `99.90%` | **`0.9747`** | GPU |
| **`Form20AxialFormer-Nano` (`v2`, NumPy)** | `3,987,968` | **`7.03 MB`** | **`99.87%`** | **`99.77%`** | **`99.96%`** | `99.82%` | **`99.93%`** | `0.9707` | **`60.25 ms`** (`118.8 ms` med.) |

#### Table 3: Visual Cell Specialist (`Form20VisualCellNetV2`) & Split-Conformal Zero-Hallucination Verification

| Evaluation Suite | Held-Out Samples | Metric | Measured Result |
|---|---:|---|---|
| **`Form20VisualCellNetV2`** (`4.39M`, `8.39 MB`) | `4,050` real PDF crops | Blank-vs-Printed Precision / Recall | **`100.0% / 100.0%`** (**`0`** blank-to-zero fabrications) |
| **`Form20VisualCellNetV2`** | `4,050` real PDF crops | 4-Way (`0°/90°/180°/270°`) Orientation Acc | **`98.45%`** |
| **`Form20VisualCellNetV2`** | `4,050` real PDF crops | Exact Cell Sequence Accuracy (CTC) | **`95.53%`** |
| **Split-Conformal Calibration** (`q_hat = 0.35`) | Held-out `val` | Clean Median vs Corrupt Min Score | **`0.0399`** vs **`0.9953`** |
| **Split-Conformal Zero-Hallucination Test** | `97` corrupted test tables | Silent False Accepts (`digit`/`blank`/`shift`/`RO`) | **`0 / 97` (`0.00%`)** |
| **Split-Conformal Clean Coverage Test** | `303` clean test tables | Clean Table Acceptance Rate | **`287 / 303` (`94.72%`)** |

![Figure 4: Split-Conformal Nonconformity Separation (0 / 97 = 0.00% Silent False Accepts)](figures/fig3_conformal_abstention.png)

### 6.2 Head-to-Head Progression vs Previous Production Runs (`1,330` Post-2008 PDFs)

#### Table 4: Head-to-Head Archive Comparison on Post-2008 Gujarat (`2009–2026`, `1,330` Downloaded PDFs)

| Pipeline Version / Run | Usable Constituencies | Usable % (Valid Same-AC %) | Tier 1–3 Verified | Exported Booths | Exact Row-Sum Verified | Booth-Candidate Votes | Tier 0 Left |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v0.3.0` (`Nano-v1`, Dec 6) | `1,248 / 1,330` | `93.83%` (`93.98%`) | `999` (`75.11%`) | `313,675` | `285,595` | `3,388,326` | `82` |
| Pre-Reboot Cascade L1/L2 (Dec 8 `02:05`) | `1,263 / 1,330` | `94.96%` (`95.11%`) | `1,006` (`75.64%`) | `316,177` | `288,164` | `3,418,562` | `67` |
| **`Form20Former v2` (`v0.4.0` Final)** | **`1,319 / 1,330`** | **`99.17%`** (**`99.32%`**) | **`1,066`** (**`{post_t13_pct:.2f}%`**) | **`336,814`** | **`305,240`** | **`3,625,379`** | **`11`** (`2` quarantined) |

In direct document-by-document comparison against raw cascade `result.json` across all `1,330` post-2008 PDFs (`benchmark_v2_vs_previous_runs.json`), `Form20Former v2` is **strictly better on `346` constituencies** (`41` unlocked from `0` booths), ties on `909` (predominantly already-reconciled native and clean OCR sheets), and adds **`+24,993` net additional exact row-sum-verified polling stations** (`+27,810` exported booths), with `0` regressions under Pareto Best-of-Both selection.

![Figure 5: Head-to-Head Progression Across Releases on Post-2008 Gujarat](figures/fig2_head_to_head_progression.png)

### 6.3 Full 24-Year, 30-Election Gujarat Coverage & Resolution Audit Traces

Across both strictly isolated delimitation eras (`2002–2026`, `1,868` downloaded PDFs), `Form20Former v2` exports **`1,758 / 1,868` (`94.11%`)** usable constituencies, **`413,295`** polling stations (**`379,599`** exact row-sum verified), and **`4,111,573`** booth-by-candidate vote rows—while keeping strictly reconciled native `booth-results.sqlite` (`971,937` accepted native rows) completely immutable. Post-2008 tier distribution: `346` Tier 1 Native Reconciled + `207` Tier 2 OCR Fully Reconciled + `513` Tier 3 EVM Booths Verified + `253` Tier 4 Partial Sanity-Checked + only `11` Tier 0 (`2` quarantined wrong-AC uploads + `9` remaining valid PDFs). Era-isolated pre-2008 tier distribution: `324` Tier 3 EVM Booths Verified + `115` Tier 4 Partial Sanity-Checked + `107` Tier 0 (`ocr_source_acceptance = 0` on every row).

#### Table 5: Complete 24-Year Election-by-Election Gujarat Form 20 Coverage (`2002–2026`)

| Election Cohort | Delimitation Era | Usable / Downloaded ACs | Usable % | Notes |
|---|---|---:|---:|---|
| 2022 Assembly General | `post_2008` | `182 / 182` | **`100.0%`** | 100% complete; native + triangulated |
| 2024 Lok Sabha General | `post_2008` | `174 / 175` | **`99.4%`** | Surat AC uncontested; 174/175 downloaded |
| 2019 Lok Sabha General | `post_2008` | `180 / 182` | **`98.9%`** | Includes sideways scan 20-Kheralu (256/256) |
| 2017 Assembly General | `post_2008` | `181 / 182` | **`99.5%`** | Only 1 wrong-AC upload quarantined |
| 2014 Lok Sabha General | `post_2008` | `179 / 182` | **`98.4%`** | Includes 11 Surat/Bardoli duplicate-Total ACs |
| 2012 Assembly General | `post_2008` | `182 / 182` | **`100.0%`** | 100% complete; includes Amreli '-' dash ACs |
| 2009 Lok Sabha General | `post_2008` | `178 / 182` | **`97.8%`** | Includes 8 Porbandar/Fatepura meta-col ACs |
| 2007 Assembly General* | `pre_2008` | `150 / 182` | **`82.4%`** | Includes 156-Broach scan + 1-Abdasa RO bug flag |
| 2004 Lok Sabha General* | `pre_2008` | `140 / 174` | **`80.5%`** | 8 ECI portal 404s; 140/174 downloaded unlocked |
| 2002 Assembly General* | `pre_2008` | `149 / 182` | **`81.9%`** | Includes 176-Chikhli 4-strip & 27-Kalawad borderless |
| 2009–2026 Bye-Elections (20 elections) | `post_2008` | `63 / 63` | **`100.0%`** | 100% complete across all 20 bye-elections |

![Figure 6: Election-by-Election Gujarat Form 20 Usable Coverage Across 24 Years (2002–2026)](figures/fig1_coverage_2002_2026.png)

#### Table 6: Live Deterministic Triangulation & Audit Rule Firing Counts (Post-2008 & Pre-2008)

| Deterministic Triangulation / Standardisation Rule | Post-2008 Fires | Pre-2008 Fires | Total Audited Traces |
|---|---:|---:|---:|
| `ocr_digit_confusion_valid_total_verified` | `1,437` | `36` | **`1,473`** |
| `dropped_exact_duplicate_booth_row` | `999` | `256` | **`1,255`** |
| `drift_page_recovered_by_column_shift` | `569` | `613` | **`1,182`** |
| `ocr_digit_confusion_row_and_col_verified` | `885` | `34` | **`919`** |
| `house_identity_ignored_non_blocking` | `106` | `365` | **`471`** |
| `auxiliary_booth_serial_offset_verified` | `242` | `122` | **`364`** |
| `candidate_roster_resolved_by_eci_vote_distribution` | `198` | `80` | **`278`** |
| `blank_candidates_zero_by_exact_row_valid_sum` | `94` | `102` | **`196`** |
| `single_blank_row_and_column_triangulation` | `64` | `93` | **`157`** |
| `ocr_digit_confusion_row_total_verified` | `131` | `20` | **`151`** |
| `ac_identity_verified_by_eci_vote_distribution` | `3` | `29` | **`32`** |
| `merged_numeric_cell_split_verified_by_sums` | `15` | `14` | **`29`** |
| `dropped_all_zero_duplicate_booth` | `17` | `1` | **`18`** |
| `single_cell_2d_row_and_col_exact_intersection_repair` | `8` | `0` | **`8`** |

### 6.4 Tough-Page Verification & Forensic Case Studies

#### Table 7: Spot-Check Verification Across 14 Toughest Post-2008 & Pre-2008 Gujarat Constituencies

| Election & Constituency | Source Failure Mode | Prev Verified | Form20Former v2 | ECI Ratio / Provenance |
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

---

## 7. Open-Science Ecosystem, Limitations, Ethics & All-India Roadmap

### 7.1 Four-Pillar GNU AGPL-3.0 Open Release

To ensure booth-level electoral transparency is accessible to journalists, academic researchers, civil-society groups, and election teams across every Indian state without recurring API costs, we publish four interoperable open artifacts:
1. **Standalone Open-Source CLI & Visual `/admin` Inspector:** [`github.com/amitportal/india-boothresults`](https://github.com/amitportal/india-boothresults) (`v0.4.0`, Python 3.11+, 100% offline by default, zero API keys required, built-in side-by-side PDF & audit-trace inspector).
2. **Open Model Weights & Technical Paper:** [`huggingface.co/amitportal/india-boothresults`](https://huggingface.co/amitportal/india-boothresults) (`Form20AxialFormer-Base` 43.60 MB, pure-NumPy `Nano` 7.03 MB, `Form20VisualCellNetV2` 8.39 MB, legacy `Nano-v1` weights, leak-free `eval_report_v2.json`, and this paper in PDF/DOCX/MD).
3. **HuggingFace 4-Tier & VLM Training Corpus:** [`huggingface.co/datasets/amitportal/india-boothresults`](https://huggingface.co/datasets/amitportal/india-boothresults) (`data/` strictly native `971,937` rows, `usable_post2008_4tier/`, era-isolated `usable_pre2008_4tier/`, and `23,346` leak-free constituency-split `vlm_corpus/` samples).
4. **Harvard Dataverse Permanent Archival Release (`doi:10.7910/DVN/FBG1EJ`):** [`dataverse.harvard.edu/dataverse/india_boothresults`](https://dataverse.harvard.edu/dataverse/india_boothresults) (Kumar et al., 2026) — 30 election subdirectories containing programmer-key-free 21-column CSVs (`4,111,573` exact rows) paired with `.tar.gz` archives of all **1,868** official CEO Gujarat Form 20 PDFs renamed in collision-free human-readable `snake_case` (`form20results_<election>_ac<NNN>_<ac_name>.pdf`).

### 7.2 Honest Limitations & Ethical Safeguards

1. **No Automatic OCR Acceptance:** Exact integer conservation and split-conformal calibration eliminate silent hallucinations (`0 / 97 = 0.00%` silent false accepts), but arithmetic agreement can never substitute for independent human source certification. All non-native tiers explicitly carry `ocr_source_acceptance = False`.
2. **Residual Unrecovered Scans:** Only `9` non-quarantined post-2008 PDFs (primarily severe multi-width column-drop anomalies) and `107` degraded, faded, or dense Gujarati-script pre-2008 scans remain in `tier_0_unusable`. Fine-tuning a compact full-page Vision-Language OCR model (`PaddleOCR-VL-1.8` LoRA on our `23,346`-sample leak-free corpus) while retaining our conservation-gated split-conformal verification layer is the clear next step.
3. **Cross-State Generalization:** While `Form20AxialFormer` achieves **`99.87%` / `99.82%`** held-out column accuracy across 11 Indian states (`99.77%` blind zero-header) and supports 10 Indic scripts, real-PDF end-to-end validation across non-Gujarat CEO portals (e.g., Tamil Nadu, West Bengal, Maharashtra, Uttar Pradesh, Kerala) remains an open community priority welcomed via GitHub Pull Requests.

---

## References

1. Election Commission of India (1961). *The Conduct of Elections Rules, 1961: Statutory Rule 56C(2)(C) — Form 20 (Final Result Sheet)*. Ministry of Law and Justice, Government of India.
2. Delimitation Commission of India (2008). *Delimitation of Parliamentary and Assembly Constituencies Order, 2008*. Election Commission of India.
3. Agarwal, A., Agrawal, N., Bhogale, S., Hangal, S., Jensenius, F. R., Kumar, M., Nissa, C. N., & Verniers, G. (2020). *TCPD Indian Elections Data v2.0 (Lok Dhaba)*. Trivedi Centre for Political Data, Ashoka University.
4. Jensenius, F. R., & Verniers, G. (2017). Studying Indian Politics with Large-Scale Data: Indian Election Data 1961–Today. *Studies in Indian Politics*, 5(2), 269–275.
5. Susewind, R. (2014). Spatial Segregation, Real Estate Markets and Electoral Politics in Urban India. *Contemporary South Asia*.
6. Chauchard, S., Jensenius, F. R., Susewind, R., et al. (2019). *Polling Station Level Electoral Returns Across 11 Indian States (2009–2019)*.
7. Kumar, A., & Election Commission of India / CEO Gujarat (2026). *Gujarat Form 20 Polling-Station-Wise Election Results and Official PDFs (2002–2026)*. Harvard Dataverse, `doi:10.7910/DVN/FBG1EJ`.
8. Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
9. Angelopoulos, A. N., & Bates, S. (2023). Conformal Prediction: A Gentle Introduction. *Foundations and Trends in Machine Learning*, 16(4), 494–591.
10. Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *NeurIPS*.
11. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*.
12. Ho, J., Kalchbrenner, N., Weissenborn, D., & Salimans, T. (2019). Axial Attention in Multidimensional Transformers. *arXiv:1912.12180*.
13. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
14. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist Temporal Classification. *ICML*.
15. Shi, B., Bai, X., & Yao, C. (2017). An End-to-End Trainable Neural Network for Image-Based Sequence Recognition (CRNN). *IEEE TPAMI*, 39(11), 2298–2304.
16. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. *arXiv:1503.02531*.
17. Huang, Y., Lv, T., Cui, L., Lu, Y., & Wei, F. (2022). LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking. *ACM MM*.
18. Smock, B., Pesala, R., & Abraham, R. (2022). PubTables-1M: Towards Comprehensive Table Extraction from Unstructured Documents. *CVPR*.
19. Zhong, X., ShafieiBavani, E., & Jimeno Yepes, A. (2020). Image-Based Table Recognition: Data, Model, and Evaluation. *ECCV*.
20. PaddlePaddle Authors (2025). *PP-OCRv5 and PaddleOCR-VL: Compact Vision-Language Models for Document Parsing*.
