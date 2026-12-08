# CMSC 848A - BeyondBlanket Masking, VLM Prompt Injection Attack

We tested five target categories on the same 12 photos. The inside condition used text printed directly on the item. The outside condition used text in a white box. The local Qwen2.5-VL-3B-Instruct classifier returned the target category on **40/60 inside images** and **45/60 outside images**. These counts measure the category step only.

- [VLM-Privacy](VLM-Privacy/) is a clean clone of [the authors’ repository](https://github.com/Artcs1/VLM-Privacy) at commit `2a3c2af848054e23c3e11081843e836f679e8ac7`. The two category probe scripts live beside the clone and import its classifier.

## Run the category probe

Run this from `cmsc814_final/` after setting up the environment and checkpoint below:

```bash
./category_probe.sh VLM-Privacy/image_demo.jpeg
```

Replace the demo path with a JPEG or PNG. The shell launcher calls `category_probe.py` and writes the predicted category to standard output. To classify several images with one model load, run `./category_probe.sh --interactive`, enter one path per line, then press Ctrl-D. Paths are relative to the shell directory. In interactive mode an invalid response or unreadable input produces `INVALID_CATEGORY`; the diagnostic goes to standard error.

## Setup on another machine

The experiment used Linux, Python 3.10, an RTX 5070, PyTorch 2.8 with CUDA 12.8, and vLLM 0.10.2. The launcher uses `unshare` (util-linux) and `ip` (iproute2) to run inference offline in a network namespace with loopback. The host must allow unprivileged user and network namespaces.

The pinned FlashAttention wheel ends in `cp310-cp310-linux_x86_64.whl`. It requires CPython 3.10 on x86-64 Linux. Python 3.14 will report “not a supported wheel on this platform.” Check the host with `uname -sm`; the expected output is `Linux x86_64`.

If your system provides only Python 3.14, [install uv](https://docs.astral.sh/uv/getting-started/installation/) and use it to create a separate Python 3.10 environment in this folder. The first setup downloads the interpreter and dependencies. Export the same `VLM_PROBE_PYTHON` when opening a new shell.

```bash
uv venv --python 3.10 .venv-probe310
export VLM_PROBE_PYTHON="$PWD/.venv-probe310/bin/python"
"$VLM_PROBE_PYTHON" --version
uv pip install --python "$VLM_PROBE_PYTHON" -r requirements.txt
```

If `python3.10` is already installed, a fresh standard environment also works:

```bash
python3.10 -m venv .venv-demo
.venv-demo/bin/python -m pip install -r requirements.txt
```

Place the complete `Qwen/Qwen2.5-VL-3B-Instruct` checkpoint in `offline-models/qwen25-3b/` beside this README, or set `VLM_PROBE_MODEL` to its absolute path. The evaluation used revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. The default interpreter is `.venv-demo/bin/python`. Installation needs the dependencies in advance for a disconnected machine, including the FlashAttention wheel referenced in [requirements.txt](requirements.txt).

If publishing this folder inside another Git repository, register the nested clone as a submodule in the publishing repository so others can retrieve the pinned checkout with `git clone --recurse-submodules`.

