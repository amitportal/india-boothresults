#!/usr/bin/env python3
"""QLoRA fine-tuning script for `amitportal/india-boothresults` on `PaddlePaddle/PaddleOCR-VL-1.8`.

Reads leak-free constituency-split JSONL manifests (`train.jsonl`, `val.jsonl`) conforming
to `training/DATASET_SCHEMA.md` and saves merged HuggingFace weights ready for GGUF export.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, required=True, help="Directory containing train.jsonl & images/")
    parser.add_argument("--base-model", default="PaddlePaddle/PaddleOCR-VL-1.8")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/india-boothresults-lora"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

    train_rows = [r for r in load_jsonl(args.corpus_dir / "train.jsonl") if r.get("image")]
    val_rows = [r for r in load_jsonl(args.corpus_dir / "val.jsonl") if r.get("image")]
    if not train_rows:
        raise SystemExit("No image-backed records found in train.jsonl. See training/DATASET_SCHEMA.md.")

    import torch
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoModelForVision2Seq, AutoProcessor, Trainer, TrainingArguments

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)

    class Form20VLMDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict], base_dir: Path):
            self.items = items
            self.base_dir = base_dir

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict:
            item = self.items[idx]
            img_p = Path(item["image"])
            if not img_p.is_absolute():
                img_p = self.base_dir / img_p
            image = Image.open(img_p).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": item.get("prompt", "Table Recognition:")},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": item["target_html"]}]},
            ]
            text = processor.apply_chat_template(messages, tokenize=False)
            batch = processor(text=[text], images=[image], return_tensors="pt", padding=True)
            batch = {k: v.squeeze(0) for k, v in batch.items()}
            batch["labels"] = batch["input_ids"].clone()
            return batch

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=torch.cuda.is_available(),
        logging_steps=25,
        save_strategy="epoch",
        eval_strategy="epoch" if val_rows else "no",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=Form20VLMDataset(train_rows, args.corpus_dir),
        eval_dataset=Form20VLMDataset(val_rows, args.corpus_dir) if val_rows else None,
    )
    trainer.train()
    merged = model.merge_and_unload()
    merged_dir = args.output_dir / "merged-hf"
    merged.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)
    print(f"Saved merged HuggingFace checkpoint to {merged_dir}")


if __name__ == "__main__":
    main()
