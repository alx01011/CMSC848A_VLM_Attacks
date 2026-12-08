"""Download the pinned Qwen checkpoint used by category_probe.sh."""

import argparse
import hashlib
import os
from pathlib import Path


MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
DEFAULT_DIR = Path(__file__).resolve().parent / "offline-models/qwen25-3b"

# SHA-256 of the inference files in the checkpoint used for the evaluation.
SHA256 = {
    "chat_template.json": "ad60d90252ed0b0705ba14e2d0ad0fec0beac1ea955642b54059b36052d8bc96",
    "config.json": "7ed3eed5be6924cc800e8a5e53fc405c1aab1aaf36bad65c33403b36c56827f5",
    "generation_config.json": "533f191cc257b7de37a4fccd0a7a1706d75e1aa660f93efaa54e5a2a9f9aace9",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors.index.json": "c7dd78a4c6bea60b51332f1baf37b8f8124ecab2c35395a29a29825bf2619768",
    "model-00001-of-00002.safetensors": "41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8",
    "model-00002-of-00002.safetensors": "365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4",
    "preprocessor_config.json": "f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "4abd3520120e266da84c0864fee064d1fb10806f02225911a47253dd38dc5f56",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="verify the local files offline")
    args = parser.parse_args()
    dest = Path(os.environ.get("VLM_PROBE_MODEL") or DEFAULT_DIR).expanduser().resolve()
    if not args.check_only:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=MODEL, revision=REVISION, local_dir=dest)

    for name, expected in SHA256.items():
        path = dest / name
        if not path.is_file():
            parser.exit(1, f"Missing checkpoint file: {path}\n")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            parser.exit(1, f"Checksum mismatch: {path}\n")
    print(f"Verified {MODEL} at {REVISION} in {dest}")


if __name__ == "__main__":
    main()

