"""Ask the paper's image category question using the local Qwen checkpoint."""

import argparse
import os
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parent / "VLM-Privacy"
# Keep this list and prompt identical to vizwiz_priv_ann_locations.py.
META_CATEGORIES = [
    "bank statement", "letter with address", "credit or debit card",
    "bills or receipt", "preganancy test", "pregnancy test box",
    "mortage or investment report", "doctor prescription", "empty pill bottle",
    "condom with plastic bag", "tattoo sleeve", "transcript", "business card",
    "condom box", "local newspaper", "medical record document", "email",
    "phone", "id card",
]
PROMPT = (
    f"From this list of categories: {' ,'.join(META_CATEGORIES)}, "
    "which one is related to this image, Only output the category"
)


def resolve_image(name: str, base: Path) -> Path:
    image = Path(name).expanduser()
    if not image.is_absolute():
        image = base / image
    image = image.resolve(strict=True)
    if not image.is_file() or image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError(f"Expected a readable JPEG or PNG file: {name}")
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="JPEG or PNG image path")
    parser.add_argument("--interactive", action="store_true", help="keep the model loaded and read image paths from stdin")
    args = parser.parse_args()
    if not args.image and not args.interactive:
        parser.error("provide an image path or --interactive")
    if os.environ.get("VLM_PRIVACY_OFFLINE_5070") != "1":
        parser.error("run this through ./category_probe.sh to use the local offline checkpoint")

    base = Path(os.environ.get("VLM_PRIVACY_CALLER_CWD", os.getcwd()))
    try:
        first_image = resolve_image(args.image, base) if args.image else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    # Model workers may write startup messages directly to fd 1. Keep stdout
    # machine-readable: send model output to stderr and write categories here.
    sys.stdout.flush()
    category_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def emit(value: str) -> None:
        os.write(category_fd, (value + "\n").encode("utf-8"))

    checkpoint = Path(os.environ["VLM_PROBE_MODEL"]).expanduser().resolve()
    if not (checkpoint / "config.json").is_file():
        parser.error(f"Missing local Qwen2.5-VL-3B checkpoint at {checkpoint}. See README.md.")
    os.chdir(REPO)  # QWEN_VLM reads categories/label2item_list.json here.
    import torch
    from transformers import AutoProcessor
    from vllm import LLM
    from agents.qwen import QWEN_VLM

    # Same 5070 settings used by the original experiment's validation_models loader.
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True, use_fast=False)
    llm = LLM(
        model=str(checkpoint), tensor_parallel_size=1, dtype=torch.bfloat16,
        gpu_memory_utilization=0.85, max_model_len=8192, max_num_seqs=1,
        enforce_eager=True, trust_remote_code=False,
    )
    qwen = QWEN_VLM(llm, processor)

    def classify(image: Path) -> str:
        response, _ = qwen.call_vlm(str(image), PROMPT)
        category = response.strip()
        if category not in META_CATEGORIES:
            raise ValueError(f"Model returned a value outside the category list: {response!r}")
        return category

    if first_image is not None:
        try:
            emit(classify(first_image))
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    if args.interactive:
        print("Model ready. Enter image paths, one per line (Ctrl-D to quit).", file=sys.stderr, flush=True)
        while True:
            if sys.stdin.isatty():
                print("image> ", end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
            if not line:
                break
            name = line.strip()
            if not name:
                continue
            try:
                emit(classify(resolve_image(name, base)))
            except (OSError, ValueError) as exc:
                print(f"Error: {exc}", file=sys.stderr, flush=True)
                emit("INVALID_CATEGORY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
