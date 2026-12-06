"""CLI entrypoint for `india-boothresults` (plug-and-play Form 20 extraction & inspector)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import download_models as dm
from . import local_ocr


def cmd_init(args) -> None:
    target = Path(args.dir).resolve()
    (target / "pdfs").mkdir(parents=True, exist_ok=True)
    (target / "output").mkdir(parents=True, exist_ok=True)
    (target / "models").mkdir(parents=True, exist_ok=True)
    env_example = target / ".env.example"
    if not env_example.exists():
        env_example.write_text(
            "# Optional generic OpenAI-compatible Vision L2 endpoint (leave blank for 100% offline run)\n"
            "# FORM20_L2_BASE_URL=https://api.openai.com/v1\n"
            "# FORM20_L2_API_KEY=\n"
            "# FORM20_L2_MODEL=gpt-4o-mini\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "workspace": str(target),
                "next_steps": [
                    f"1. Copy your Form 20 PDF files into {target / 'pdfs'}",
                    f"2. (Optional) Download open-weights models: india-boothresults download-models --out {target / 'models'}",
                    f"3. Run offline extraction: india-boothresults run --pdf-dir {target / 'pdfs'} --out {target / 'output'}",
                    f"4. Open visual /admin inspector: india-boothresults admin --workspace {target / 'output'} --port 8810",
                ],
            },
            indent=2,
        )
    )


def cmd_download_models(args) -> None:
    receipts = dm.download_models(
        Path(args.out),
        include_base_vlm=args.include_base_vlm,
        include_router=not args.no_router,
    )
    print(json.dumps(receipts, indent=2))


def cmd_run(args) -> None:
    manifest = local_ocr.run_folder(
        Path(args.pdf_dir),
        Path(args.out),
        election_id=args.election_id,
        year=args.year,
        house=args.house,
        local_vlm_url=args.local_vlm_url,
        local_vlm_model=args.local_vlm_model,
        enable_l2=args.enable_l2,
        max_l2_requests=args.max_l2_requests,
    )
    print(json.dumps(manifest, indent=2))


def cmd_admin(args) -> None:
    import uvicorn

    from .server import create_app

    app = create_app(Path(args.workspace))
    uvicorn.run(app, host=args.host, port=args.port)


def cmd_export_vlm_corpus(args) -> None:
    manifest = local_ocr.export_vlm_corpus(Path(args.workspace), Path(args.out))
    print(json.dumps(manifest, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="india-boothresults",
        description="Open-source Indian Election Commission Form 20 extractor, triangulator & /admin inspector",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize a clean Form 20 workspace directory")
    p_init.add_argument("dir", nargs="?", default="./form20-workspace")
    p_init.set_defaults(func=cmd_init)

    p_dl = sub.add_parser("download-models", help="Download public open-weights models from HuggingFace")
    p_dl.add_argument("--out", default="./form20-workspace/models")
    p_dl.add_argument("--include-base-vlm", action="store_true", help="Also download PaddlePaddle/PaddleOCR-VL-1.8 base checkpoint")
    p_dl.add_argument("--no-router", action="store_true", help="Skip downloading the lightweight LFM3 router GGUF")
    p_dl.set_defaults(func=cmd_download_models)

    p_run = sub.add_parser("run", help="Run native -> OCR -> triangulation cascade on a folder of Form 20 PDFs")
    p_run.add_argument("--pdf-dir", required=True, help="Directory containing Form 20 PDF files")
    p_run.add_argument("--out", required=True, help="Output directory for SQLite, CSVs & /admin artifacts")
    p_run.add_argument("--election-id", default="custom-form20")
    p_run.add_argument("--year", type=int, default=None)
    p_run.add_argument("--house", choices=("assembly", "parliament"), default="assembly")
    p_run.add_argument("--local-vlm-url", default=None, help="Optional localhost llama-server URL (e.g. http://127.0.0.1:8841/v1)")
    p_run.add_argument("--local-vlm-model", default="india-boothresults")
    p_run.add_argument("--enable-l2", action="store_true", help="Enable optional OpenAI-compatible L2 via FORM20_L2_* env vars")
    p_run.add_argument(
        "--max-l2-requests",
        type=int,
        default=100,
        help="Hard per-run L2 request budget ceiling (Zero-Waste L2 default: 100 requests per state)",
    )
    p_run.set_defaults(func=cmd_run)

    p_adm = sub.add_parser("admin", help="Launch the standalone /admin visual PDF & triangulation inspector")
    p_adm.add_argument("--workspace", required=True, help="Output directory produced by `india-boothresults run`")
    p_adm.add_argument("--host", default="127.0.0.1")
    p_adm.add_argument("--port", type=int, default=8810)
    p_adm.set_defaults(func=cmd_admin)

    p_exp = sub.add_parser("export-vlm-corpus", help="Export verified HTML table-recognition JSONL for LoRA retraining")
    p_exp.add_argument("--workspace", required=True)
    p_exp.add_argument("--out", required=True)
    p_exp.set_defaults(func=cmd_export_vlm_corpus)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
