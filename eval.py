#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

SYSTEM_PROMPT = (
    "You are a helpful assistant. Please think step by step, and put your "
    "final answer within \\boxed{}."
)
USER_TRIGGER = (
    "\n\nPlease think step by step, and put your final answer within \\boxed{}."
)


def to_rgb(pil_image: Image.Image) -> Image.Image:
    if pil_image.mode == "RGBA":
        bg = Image.new("RGB", pil_image.size, (255, 255, 255))
        bg.paste(pil_image, mask=pil_image.split()[3])
        return bg
    return pil_image.convert("RGB")


def ensure_image_placeholder(text: str) -> str:
    if not isinstance(text, str) or "<image>" in text:
        return text
    return "<image>\n" + text


def handle_placeholders(text: str) -> str:
    placeholder = "<image>"
    replacewith = "<|vision_start|><|image_pad|><|vision_end|>"
    new = text
    for tok in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"):
        new = new.replace(tok, "")
    if new.count(placeholder) > 0:
        return new.replace(placeholder, replacewith)
    return replacewith + new


def strip_image_placeholder_text(text: str) -> str:
    if not isinstance(text, str) or "<image>" not in text:
        return text
    text = text.replace("<image>\n", "")
    text = text.replace("\n<image>", "\n")
    return text.replace("<image>", "")


def resolve_image_path(rel_path: str, data_root: Path, parquet_dir: Path) -> Path:
    p = Path(rel_path)
    if p.is_absolute() and p.is_file():
        return p
    cand = data_root / rel_path
    if cand.is_file():
        return cand
    cand2 = parquet_dir / rel_path
    if cand2.is_file():
        return cand2
    return cand


def build_prompt_and_images(row: dict, data_root: Path, parquet_dir: Path, processor):
    imgs = row.get("image") or row.get("image_path") or []
    if isinstance(imgs, str):
        imgs = [imgs]
    elif imgs is None:
        imgs = []
    imgs = [im for im in imgs if im]

    q = row["question"]
    if imgs:
        q = ensure_image_placeholder(q)

    pil_images = []
    user_content = []
    for rel_path in imgs:
        full_path = resolve_image_path(rel_path, data_root, parquet_dir)
        with Image.open(full_path) as im:
            pil_images.append(to_rgb(im))
        user_content.append({"type": "image", "image": str(full_path)})

    user_content.append({"type": "text", "text": q + USER_TRIGGER})
    conv = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]
    prompt = processor.apply_chat_template(
        conv, tokenize=False, add_generation_prompt=True
    )
    if imgs:
        prompt = handle_placeholders(prompt)
        prompt = strip_image_placeholder_text(prompt)
    return prompt, pil_images


@torch.inference_mode()
def generate_batch(
    model,
    processor,
    prompts: list[str],
    images_per_sample: list[list[Image.Image]],
    max_new_tokens: int,
    repetition_penalty: float,
) -> list[str]:
    flat_images = [im for imgs in images_per_sample for im in imgs]
    inputs = processor(
        text=prompts,
        images=flat_images if flat_images else None,
        padding=True,
        add_special_tokens=False,
        return_tensors="pt",
    )
    inputs = {
        k: v.to(model.device) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }
    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        use_cache=True,
        eos_token_id=[151645, 151643],
        pad_token_id=151643,
    )
    out_ids = generated_ids[:, prompt_len:]
    decoded = []
    for seq in out_ids:
        toks = seq.tolist()
        while toks and toks[-1] in (151643, 151645):
            toks.pop()
        decoded.append(
            processor.tokenizer.decode(toks, skip_special_tokens=False)
        )
    return decoded


def format_qid(row: dict) -> str:
    qid = row.get("qid", "")
    question_id = row.get("question_id", None)
    if question_id is not None:
        return f"{qid}__qid_{question_id}"
    return str(qid)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path.cwd())
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=6272000)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--attn-implementation", type=str, default="sdpa")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    logs_dir = args.output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    out_path = logs_dir / f"predictions_rank{args.shard_idx}.jsonl"
    tmp_path = logs_dir / f"predictions_rank{args.shard_idx}.jsonl.tmp"

    if out_path.is_file() and not args.overwrite:
        return

    rows = pq.read_table(args.data).to_pylist()
    shard_rows = [
        r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx
    ]
    if args.limit > 0:
        shard_rows = shard_rows[: args.limit]

    if not shard_rows:
        out_path.write_text("", encoding="utf-8")
        return

    processor = AutoProcessor.from_pretrained(
        args.checkpoint,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        use_fast=False,
    )
    processor.tokenizer.padding_side = "left"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        device_map="cuda",
    )
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.eval()

    bs = max(1, args.batch_size)
    parquet_dir = args.data.parent
    pbar = tqdm(
        total=len(shard_rows),
        desc=f"{args.data.stem}[r{args.shard_idx}]",
        disable=(args.shard_idx != 0),
    )

    with open(tmp_path, "w", encoding="utf-8") as fout:
        for idx in range(0, len(shard_rows), bs):
            batch = shard_rows[idx : idx + bs]
            prompts = []
            images_list = []
            for row in batch:
                p, imgs = build_prompt_and_images(
                    row, args.data_root, parquet_dir, processor
                )
                prompts.append(p)
                images_list.append(imgs)

            try:
                solutions = generate_batch(
                    model,
                    processor,
                    prompts,
                    images_list,
                    args.max_new_tokens,
                    args.repetition_penalty,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                solutions = []
                for p_one, imgs_one in zip(prompts, images_list):
                    torch.cuda.empty_cache()
                    solutions.extend(
                        generate_batch(
                            model,
                            processor,
                            [p_one],
                            [imgs_one],
                            args.max_new_tokens,
                            args.repetition_penalty,
                        )
                    )

            for row, prompt, sol in zip(batch, prompts, solutions):
                q_cleaned = prompt.replace("<|image_pad|>", "").replace(
                    "<|video_pad|>", ""
                )
                entry = {
                    "solutions": sol,
                    "gts": row.get("answer", ""),
                    "qids": format_qid(row),
                    "questions": q_cleaned,
                }
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fout.flush()
            pbar.update(len(batch))

    pbar.close()
    os.replace(tmp_path, out_path)


if __name__ == "__main__":
    main()
