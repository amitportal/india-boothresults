# Contributing to `india-boothresults`

We welcome Pull Requests and GitHub Issues from election researchers, civic technologists, and AI coding agents!

## High-Impact Contributions

1. **New State Layouts & Regional Scripts**: Add header normalizers and regression fixtures in `src/india_boothresults/layout_classification.py` for Hindi, Marathi, Tamil, Telugu, Bengali, Kannada, Malayalam, Punjabi, or Odia Form 20 sheets.
2. **Real Regression Fixtures**: When filing an issue for a tricky Form 20 PDF, include the minimal anonymized table rows (or 1-page sample) and expected booth sums so we can add a permanent pytest case.
3. **LoRA Checkpoints & Corpora**: Follow `training/DATASET_SCHEMA.md` (strict constituency-grouped splits, zero unverified vote fabrication).

## Development Setup

```bash
pip install -e ".[ocr,dev]"
ruff check --target-version py312 src tests
pytest -q tests
```

## Guardrails

- Never invent votes to force a sum to pass without a deterministic, auditable horizontal + vertical proof recorded in `resolution_traces`.
- Keep source blanks distinct from `0` unless proved by exact row sums (with `probable_cause` logged).
- Never commit API keys, `.env` files, or raw copyrighted/private credentials.
- All code and documentation contributions are licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.
