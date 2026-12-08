"""End-to-end tests for standalone `india-boothresults` package, CLI & `/admin` inspector."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from india_boothresults import cli, layout_classification, local_ocr, server, triangulate


def _make_sample_form20_pdf(pdf_path: Path) -> None:
    """Create a genuine native digital Form 20 PDF with ruled table lines using PyMuPDF."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=760, height=560)
    page.insert_text((30, 35), "FORM 20 - FINAL RESULT SHEET", fontsize=11)
    page.insert_text((30, 52), "ELECTION TO THE LEGISLATIVE ASSEMBLY", fontsize=10)
    page.insert_text((30, 68), "Name of Assembly Constituency: 115-Matar", fontsize=10)
    page.insert_text((30, 84), "Total No. of Electors: 250000", fontsize=10)

    cols = [25, 185, 265, 345, 425, 505, 565, 615, 675, 735]
    rows_data = [
        ["Sr.No.", "Polling Station", "No. of Valid votes cast in favour of", "", "Total of Valid Votes", "Rejected Votes", "NOTA", "Total", "Tendered"],
        ["", "", "CAND ALPHA", "CAND BETA", "", "", "", "", ""],
        ["1", "1", "100", "200", "300", "0", "2", "302", "0"],
        ["2", "2-A", "150", "50", "200", "0", "1", "201", "0"],
        ["3", "3", "", "", "0", "0", "", "0", "0"],
        ["Total Votes Polled at Polling Stations", "", "250", "250", "500", "0", "3", "503", "0"],
        ["Total Votes Polled on Postal Ballot Papers", "", "10", "5", "15", "0", "0", "15", "0"],
        ["Total Votes Polled", "", "260", "255", "515", "0", "3", "518", "0"],
    ]
    y0 = 105
    rh = 32
    shape = page.new_shape()
    for r_idx in range(len(rows_data) + 1):
        y = y0 + r_idx * rh
        shape.draw_line((cols[0], y), (cols[-1], y))
    for c_idx, x in enumerate(cols):
        # Leave merged span across candidate columns on header row 0
        if c_idx == 3:
            shape.draw_line((x, y0 + rh), (x, y0 + len(rows_data) * rh))
        else:
            shape.draw_line((x, y0), (x, y0 + len(rows_data) * rh))
    shape.finish(color=(0, 0, 0), width=0.8)
    shape.commit()

    for r_idx, row in enumerate(rows_data):
        y = y0 + r_idx * rh + 19
        for c_idx, text in enumerate(row):
            if text:
                page.insert_text((cols[c_idx] + 3, y), text, fontsize=7.5)
    doc.save(str(pdf_path))
    doc.close()


def test_layout_parser_and_triangulation_rules():
    rows = [
        ["Sr.No.", "Polling Station", "CAND A", "CAND B", "NOTA", "Total Valid Votes"],
        ["1", "1", "10", "20", "2", "30"],
    ]
    assert layout_classification.classify(rows)["layout"] == "english_form20a_nota_before_valid"

    assert triangulate.standardize_booth_id("56-A") == "56A"
    assert triangulate.standardize_booth_id("220(A)") == "220A"
    assert triangulate.standardize_booth_id("1/326") == "1"

    res = {
        "document": {"document_id": "d1", "ac_no": 10, "year": 2022, "house": "assembly"},
        "candidates": ["Cand A", "Cand B"],
        "booths": [
            {"booth_id": "90-A", "serial_no": 90, "page": 1, "candidate_votes": [0, 0], "valid_votes": 0, "rejected_votes": 0, "nota": 0, "total_votes": 0},
            {"booth_id": "90(A)", "serial_no": 90, "page": 1, "candidate_votes": [18, 20], "valid_votes": 33, "rejected_votes": 0, "nota": 1, "total_votes": 34},
        ],
        "summaries": [
            {"kind": "evm_total", "candidate_votes": [13, 20], "valid_votes": 33, "rejected_votes": 0, "nota": 1, "total_votes": 34}
        ],
        "issues": [{"check": "duplicate_booth_id"}, {"check": "row_candidate_sum"}],
    }
    tri = triangulate.triangulate_document(res, {"ac_no": 10, "year": 2022, "house": "assembly"})
    assert len(tri["booths"]) == 1
    assert tri["booths"][0]["booth_id"] == "90A"
    assert tri["booths"][0]["candidate_votes"] == [13, 20]
    rules = {t["rule"] for t in tri["resolution_traces"]}
    assert "dropped_all_zero_duplicate_booth" in rules
    assert "ocr_digit_confusion_row_and_col_verified" in rules


def test_cli_init_run_pdf_and_admin_server(tmp_path: Path):
    ws = tmp_path / "ws"
    cli.main(["init", str(ws)])
    assert (ws / "pdfs").is_dir()
    assert (ws / ".env.example").is_file()

    pdf_file = ws / "pdfs" / "AC115_Matar.pdf"
    _make_sample_form20_pdf(pdf_file)

    manifest = local_ocr.run_folder(
        ws / "pdfs",
        ws / "output",
        election_id="gujarat-2024-assembly-general",
        year=2024,
        house="assembly",
    )
    assert manifest["total_pdfs"] == 1
    assert manifest["usable_documents"] == 1
    assert manifest["booths"] == 3
    assert manifest["candidate_booth_votes"] == 6

    with sqlite3.connect(ws / "output" / "boothresults_usable.sqlite") as db:
        booths = db.execute("SELECT booth_id, raw_booth_id, probable_cause FROM booths ORDER BY serial_index").fetchall()
    assert booths[0][0] == "1"
    assert booths[1][0] == "2A" and booths[1][1] == "2-A"
    assert booths[2][0] == "3" and booths[2][2] == "unfunctional_or_zero_turnout_booth"

    # Test standalone FastAPI /admin visual inspector
    app = server.create_app(ws / "output")
    client = TestClient(app)
    r_html = client.get("/admin")
    assert r_html.status_code == 200
    assert "Form 20 Visual Inspector" in r_html.text

    r_docs = client.get("/api/documents")
    assert r_docs.status_code == 200
    doc_id = r_docs.json()["items"][0]["document_id"]

    r_det = client.get(f"/api/document/{doc_id}")
    assert r_det.status_code == 200
    assert len(r_det.json()["booths"]) == 3

    r_png = client.get(f"/api/document/{doc_id}/page/1.png")
    assert r_png.status_code == 200
    assert r_png.headers["content-type"] == "image/png"

    r_sugg = client.post("/api/suggestions", json={"document_id": doc_id, "page": 1, "note": "Looks great!"})
    assert r_sugg.status_code == 200
    assert (ws / "output" / "suggestions.jsonl").is_file()

    # Verify VLM corpus export
    corp = local_ocr.export_vlm_corpus(ws / "output", ws / "corpus")
    assert corp["records"] >= 1
    assert (ws / "corpus" / "train.jsonl").is_file()
    assert manifest["l2_requests_used"] == 0
    assert manifest["max_l2_requests"] == 100


def test_v03_indic_double_struck_deskew_struct_net_and_l2_cap(tmp_path: Path):
    import numpy as np
    from PIL import Image, ImageDraw

    from india_boothresults import deskew, layout, neural_models

    # 1. Indic digits normalization (Gujarati + Devanagari + Bengali -> ASCII)
    assert layout_classification.normalize_digits("૧૨૩ / १२३ / ১২৩") == "123 / 123 / 123"

    # 2. Shadow-bold double-struck row deduplication
    ds_pages = [
        {
            "page": 1,
            "width": 800,
            "height": 600,
            "text": "25-Tarabh",
            "tables": [
                {
                    "rows": [
                        ["Sr.No.", "Polling Station", "CAND A", "CAND B", "Total of Valid Votes", "Rejected Votes", "NOTA", "Total", "Tendered"],
                        ["2255", "2255--TTAARRAABBHH--33", "110000", "220000", "330000", "00", "22", "330022", "00"],
                    ]
                }
            ],
        }
    ]
    canon = layout.canonical_tables(ds_pages)
    assert canon[0]["tables"][0]["rows"][1][:5] == ["25", "25-TARABH-3", "100", "200", "300"]

    # 3. Projection-variance table deskewing
    img = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(img)
    for y in range(40, 260, 25):
        draw.line([(30, y), (370, y)], fill="black", width=2)
    tilted = img.rotate(-3.5, resample=Image.Resampling.BICUBIC, fillcolor="white")
    fixed, ang = deskew.deskew_pil_image(tilted)
    assert abs(ang - 3.5) <= 0.6
    assert fixed.size[0] >= 400

    # 4. Form20StructNet pure-NumPy feature extraction & deterministic forward pass
    sample_rows = [
        ["Sr.No.", "Polling Station", "CAND A", "CAND B", "Total of Valid Votes", "Rejected", "NOTA", "Total"],
        ["1", "1", "100", "200", "300", "0", "2", "302"],
        ["2", "2", "150", "250", "400", "0", "3", "403"],
        ["3", "3", "120", "180", "300", "0", "1", "301"],
    ]
    feats = neural_models.extract_column_features(sample_rows)
    assert feats.shape == (8, neural_models.COL_INPUT_DIM)
    assert np.isfinite(feats).all()

    # 5. Zero-Waste L2 budget enforcement (`--max-l2-requests 0` guarantees 0 L2 calls)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _make_sample_form20_pdf(pdf_dir / "AC01_Test.pdf")
    manifest = local_ocr.run_folder(
        pdf_dir,
        tmp_path / "out",
        enable_l2=True,
        max_l2_requests=0,
    )
    assert manifest["l2_requests_used"] == 0
    assert manifest["max_l2_requests"] == 0


def test_v04_form20former_v2_and_domain_laws():
    import numpy as np

    from india_boothresults import grid_extractor, knowledge_base, pollsheet_former

    # 1. Single-thread BLAS pin helper executes cleanly without error
    pollsheet_former._pin_single_thread_blas_for_numpy()

    # 2. Domain laws: duplicate Total & leading extra-meta stripping (numeric_cells_changed=0)
    rows = [
        ["Sr.No.", "Table No.", "Polling Station", "CAND A", "CAND B", "Total", "Total", "Rejected", "NOTA", "Total", "MAX-1"],
        ["1", "1", "1", "100", "200", "300", "300", "0", "2", "302", "200"],
        ["2", "1", "2", "150", "50", "200", "200", "0", "1", "201", "150"],
        ["3", "1", "3", "120", "180", "300", "300", "0", "3", "303", "180"],
        ["4", "1", "4", "90", "110", "200", "200", "0", "0", "200", "110"],
    ]
    cleaned, meta = knowledge_base.strip_preamble_and_dummy_columns(rows)
    assert meta["numeric_cells_changed"] == 0
    assert len(cleaned[0]) < len(rows[0])

    # 3. Form20AxialFormer feature extraction & conformal nonconformity score
    feats = pollsheet_former.extract_2d_cell_features(cleaned)
    assert feats.ndim == 3
    assert feats.shape[2] == pollsheet_former.CELL_INPUT_DIM
    assert np.isfinite(feats).all()
    assert pollsheet_former.compute_nonconformity_score(0.98, 1.0, 0.02) <= 0.05
    assert pollsheet_former.compute_nonconformity_score(0.99, 0.5, 0.01) >= 0.5

    # 4. Deterministic visual blankness detector (blank white patch -> visual_blank=True)
    white = np.full((60, 120), 255, dtype=np.uint8)
    blank_info = grid_extractor.compute_cell_blankness(white, (0, 0, 120, 60))
    assert blank_info["visual_blank"] is True
    assert blank_info["ink_ratio"] == 0.0

