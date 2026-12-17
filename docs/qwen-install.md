# Qwen3-32B service environment

Run `conda env create -f environment-qwen.yml` from the repository root for an online installation. Keep this environment separate from the training environment.

## Binary compatibility

Use Linux x86-64 with glibc 2.28 or newer and Python 3.11. [vLLM 0.8.5](https://docs.vllm.ai/en/v0.8.5/getting_started/installation/gpu.html) defaults to CUDA 12.4. Dream-HCM uses its CUDA 11.8 build with [PyTorch 2.6.0](https://pytorch.org/get-started/previous-versions/), torchvision 0.21.0, torchaudio 2.6.0 and xFormers 0.0.29.post2. Their compiled extensions must match the PyTorch and CUDA versions. The [environment file](../environment-qwen.yml) contains the five official download URLs and SHA-256 checksums. No custom compilation is required for these packages.

## Offline installation

On a connected machine matching the target platform, use Python 3.11 with pip. From the repository root, build a fresh wheel directory including transitive dependencies. The five GPU wheels alone are insufficient.

```bash
mkdir qwen-wheels
sed -n 's/^      - //p' environment-qwen.yml > qwen-wheels/requirements.txt
python3.11 -m pip wheel -r qwen-wheels/requirements.txt --wheel-dir qwen-wheels
(cd qwen-wheels && sha256sum *.whl > SHA256SUMS)
```

Transfer the entire directory and the Qwen3-32B model snapshot to the offline host. The host needs Python 3.11 with venv and pip, a compatible NVIDIA driver and the Dream-HCM repository. From the repository root, with `qwen-wheels/` alongside the README, run the following in Bash.

```bash
(cd qwen-wheels && sha256sum -c SHA256SUMS) || exit 1
export DREAM_QWEN_ENV="$HOME/.venvs/Dream-HCM-Qwen"
python3.11 -m venv "$DREAM_QWEN_ENV"
"$DREAM_QWEN_ENV/bin/python" -m pip install --no-index ./qwen-wheels/*.whl
"$DREAM_QWEN_ENV/bin/python" -m pip check
export DREAM_QWEN_TOKENIZER=/path/to/Qwen3-32B
bash scripts/serve_qwen.sh --check
bash scripts/serve_qwen.sh 0,1,2,3
```

Keep both environment variables set when restarting the service. The check validates package versions, the model snapshot and server arguments without starting GPU inference.
