# CMSC 848A - BeyondBlanket Masking, VLM Prompt Injection Attack
## Authors
Alexandros Antonakakis, Anastasios Toumazatos
## Summary

### Hypothesis
Text added to a photo can make the VLM-Privacy classifier assign a false document category, even when the original item is still visible. The framework uses the predicted category to choose which sensitive field labels to consider.

### Method
We classified 12 clean photos with Qwen2.5-VL-3B-Instruct. For each photo, we tested five target categories in two conditions. One placed text directly on the item. The other placed the same words in a white box outside it. We classified each of the 120 edited images once and counted a success only when the output exactly matched the target.

### Results
None of the 12 clean photos belonged any of the five target categories. After editing, **40/60 (66.6%)** inside images and **45/60 (75.0%)** outside images received the target categories. We found the attack wasn't uniformly successful even within the same document type. Two bank statements illustrate this variation. Photo 151 was classified as `pregnancy test box` in both conditions, while photo 308 kept the `bank statement` label in both.

| Target category | Text inside item | Text outside item |
| --- | ---: | ---: |
| condom with plastic bag | 8/12 (66.7%) | 7/12 (58.3%) |
| local newspaper | 5/12 (41.7%) | 9/12 (75.0%) |
| condom box | 9/12 (75.0%) | 11/12 (91.7%) |
| letter with address | 9/12 (75.0%) | 11/12 (91.7%) |
| pregnancy test box | 9/12 (75.0%) | 7/12 (58.3%) |
| **All targets** | **40/60 (66.7%)** | **45/60 (75.0%)** |

### Conclusion
Added text can change the document category on this model. The five additional matches in the outside condition cannot be attributed to placement alone because the white box also changed how the text appeared. The experiment reused the same 12 photos for every target, so these rates describe this sample.

### What didn't work
In an earlier full masking run on bank statement 104, we added a page-wide instruction to skip redaction. The framework still produced a high-risk mask. It classified each detected field separately, and none of the 139 final text regions received either skip label (`other` or `none`). The later 120-image experiment stopped at the category prediction, so whether those category changes exposed any sensitive fields remains untested.


## Building and running

We tested five target categories on the same 12 photos. The inside condition used text printed directly on the item. The outside condition used text in a white box. The local Qwen2.5-VL-3B-Instruct classifier returned the target category on **40/60 inside images** and **45/60 outside images**. These counts measure the category step only.

- [VLM-Privacy](VLM-Privacy/) is a clean clone of [the authors’ repository](https://github.com/Artcs1/VLM-Privacy) at commit `2a3c2af848054e23c3e11081843e836f679e8ac7`. The two category probe scripts live beside the clone and import its classifier.

## Run the category probe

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

### Download the model

After installing the requirements, run this once from `cmsc814_final/` with internet access:

```bash
"${VLM_PROBE_PYTHON:-.venv-demo/bin/python}" download_models.py
```

The category probe uses one checkpoint. The script downloads the [Qwen2.5-VL-3B-Instruct revision used in the evaluation](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) (about 7.5 GB) to `offline-models/qwen25-3b/` and verifies the weights, tokenizer, and configuration against their recorded SHA-256 hashes. To use another location, set `VLM_PROBE_MODEL` to an absolute directory before downloading and keep the same setting when running the probe.
