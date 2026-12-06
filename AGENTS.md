# AGENTS.md — Guide for AI Coding Agents

This repository (`india-boothresults`) is designed to be operated and extended cleanly by both humans and autonomous coding agents.

## Plug-and-Play Workflow for Any Form 20 PDF Folder

1. **Initialize**: `india-boothresults init ./workspace`
2. **Run offline cascade**: `india-boothresults run --pdf-dir <folder> --out ./workspace/output --year <YYYY> --house <assembly|parliament>`
3. **Inspect results programmatically**: Query `./workspace/output/boothresults_usable.sqlite` (`documents`, `candidates`, `booths`, `candidate_booth_votes`, `resolution_traces`, `missing_or_imputed_booths`) and `./workspace/output/manifest.json`.
4. **Launch visual QA**: `india-boothresults admin --workspace ./workspace/output --port 8810`
5. **Optional Vision L2**: Only when the user supplies `FORM20_L2_BASE_URL`, `FORM20_L2_API_KEY`, and `FORM20_L2_MODEL`, pass `--enable-l2`. Never send expected vote totals to an L2 model.

## Engineering Invariants

- Target Python 3.11+ (`ruff check --target-version py312 src tests` and `pytest -q tests` must pass).
- Preserve raw source provenance (`source_sha256`, `raw_booth_id`, `pages.json`, `resolution_traces`).
- Keep `ocr_source_acceptance = false` for OCR-derived rows; distinguish Tier 1 (`native_reconciled`) from OCR/triangulated tiers (`Tier 2`–`Tier 4`).
- Add a focused regression test in `tests/test_boothresults.py` for every layout or triangulation rule you add.
