"""Download open-weights models from HuggingFace Hub for 100% offline local extraction."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_MODELS = {
    "boothresults_vlm": {
        "repo_id": "amitportal/india-boothresults",
        "description": "Trained Form20Former-v2 (Form20AxialFormer Base/Nano + Form20VisualCellNetV2) & legacy Nano-v1 weights, configs, eval reports & research paper",
        "allow_patterns": [
            "*.safetensors",
            "*.npz",
            "*.gguf",
            "eval_report.json",
            "eval_report_v2.json",
            "config_boothresults.json",
            "config_form20former_v2.json",
            "form20former_paper.pdf",
            "form20former_paper.docx",
            "form20former_paper.md",
            "README.md",
            "DATASET_SCHEMA.md",
        ],
    },
    "paddleocr_vl_base": {
        "repo_id": "PaddlePaddle/PaddleOCR-VL-1.8",
        "description": "Base 0.9B Vision-Language OCR model for high-density multi-column Form 20 tables",
        "allow_patterns": ["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.tiktoken"],
    },
    "lfm3_router": {
        "repo_id": "LiquidAI/LFM3-1.7B-GGUF",
        "description": "Lightweight local JSON router for label triage & document prioritization",
        "allow_patterns": ["*Q4_K_M*.gguf", "*Q4_0*.gguf", "README.md"],
    },
}


def download_models(
    target_dir: Path,
    *,
    include_base_vlm: bool = False,
    include_router: bool = True,
) -> dict:
    """Download public open-weights models from HuggingFace without requiring any API key."""
    from huggingface_hub import snapshot_download

    target_dir = Path(target_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    selected = ["boothresults_vlm"]
    if include_router:
        selected.append("lfm3_router")
    if include_base_vlm:
        selected.append("paddleocr_vl_base")

    receipts = {}
    for key in selected:
        spec = DEFAULT_MODELS[key]
        dest = target_dir / key
        dest.mkdir(parents=True, exist_ok=True)
        local_path = snapshot_download(
            repo_id=spec["repo_id"],
            local_dir=str(dest),
            allow_patterns=spec["allow_patterns"],
        )
        receipts[key] = {
            "repo_id": spec["repo_id"],
            "local_dir": str(local_path),
            "description": spec["description"],
        }

    manifest_path = target_dir / "models-manifest.json"
    manifest_path.write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    return receipts
