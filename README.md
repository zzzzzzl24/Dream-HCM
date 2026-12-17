<h1 align="center">Dream-HCM: Agent-driven Multimodal SCD Risk Prediction</h1>

<p align="center"><strong>English</strong> | <a href="./README_zh-CN.md">简体中文</a></p>

Dream-HCM estimates sudden cardiac death risk in hypertrophic cardiomyopathy using clinical variables, LGE-CMR images and imaging reports. CRO-Agent selects and constructs clinical features. CER-Agent uses similar cases to adjust how the model combines the three modalities.

## 📊 Main Results

Dream-HCM achieved the highest mean AUROC among the seven methods in both cross-center validation (0.808 ± 0.058) and independent external testing (0.736 ± 0.046).

![Five-fold comparison of Dream-HCM and six baselines on the validation and external cohorts](./docs/test_result.png)

## Quick start

### Data and environment

[Request the dataset](https://drive.google.com/drive/folders/1bfNfOT-UXgjpfco6OWB6sbkL68D4g4Ob?usp=drive_link) (1,884 patients across seven centers). Center A is used for training only, B–F serve as validation folds 0–4 respectively, and G is reserved for external testing.

Point `DREAM_DATASET` to the directory containing `centerA` through `centerG`. Run from the repository root on Linux x86-64. Set the paths to your local files. Pretrained models are linked below.

```bash
conda env create -f environment.yml
conda activate Dream-HCM
export DREAM_DATASET=/path/to/Dream_HCM_dataset
export DREAM_BERT=/path/to/biomedbert
export DREAM_SWIN=/path/to/model_swinvit.pt
export DREAM_QWEN_TOKENIZER=/path/to/Qwen3-32B
python -m dream_hcm check
```

### Local Qwen service

Both agents use Qwen3-32B. In a separate terminal, set the same model path and start the service on four GPUs. Use a trusted host because the local endpoint has no authentication.

```bash
export DREAM_QWEN_TOKENIZER=/path/to/Qwen3-32B
bash scripts/serve_qwen.sh 0,1,2,3
```

For an existing vLLM environment, set `DREAM_QWEN_ENV` to its directory. To create one, set `DREAM_QWEN_WHEELS` to the absolute directory containing the wheels listed in [environment-qwen.yml](environment-qwen.yml) and run `conda env create -f environment-qwen.yml`.

Keep the service running. In the original terminal, select a separate GPU with `export CUDA_VISIBLE_DEVICES=4` and choose one workflow below.

### Use released weights

[Request the weights](https://drive.google.com/drive/folders/1bfzNvx3rl0gohOvbH5B9eQNAclU2LoPC?usp=drive_link). Place `table`, `CRO-agent`, `image`, `report`, `fusion` and `CER-agent` under `checkpoint/`, each with `fold_0` through `fold_4`. See the [manifest](configs/checkpoints.json).

Prepare the experience bank once per fold on CUDA using the original cohort and full BiomedBERT snapshot. Keep the patient-derived cache in `~/.local/share/Dream-HCM/frozen/` private.

```bash
python inference.py --checkpoints checkpoint --fold 0 --prepare
python inference.py --checkpoints checkpoint --fold 0 --check
python inference.py --checkpoints checkpoint --fold 0 --case-json /path/to/new_case/new_case.json
```

To evaluate all five folds, run `bash scripts/reproduce.sh checkpoints`. Results go to `outputs/checkpoint_metrics/`.

### Train from scratch

Start with a clean output directory. The full run trains the encoders, runs CRO-Agent, trains the fusion model and runs CER-Agent with evaluation.

```bash
unset DREAM_BRANCHES
bash scripts/reproduce.sh all
```

To run individual stages, replace `all` with `branches`, `cro`, `fusion` or `cer` in order. Use `python evaluate.py` to recompute metrics from saved predictions and write them to `outputs/metrics/`.

For inference after training, omit `--checkpoints checkpoint`.

```bash
python inference.py --fold 0 --case-json /path/to/new_case/new_case.json
```

### New case format

Place `new_case.json`, processed `LGE.nii.gz` and the matching `LGE_gt.nii.gz` mask together outside the study directory. Include a unique ID, all clinical variables and the report. Omit `center`, `event` and `followup_days`.

The JSON output includes risk probability, validation threshold, binary prediction and routing weights (clinical, report, image). For research use only.

## Resources and references

### Pretrained Models

| Component | Pretrained weights | Reference |
|---|---|---|
| MRI report encoder | [BiomedBERT (abstracts only)](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract/tree/d673b8835373c6fa116d6d8006b33d48734e305d) | Gu et al. [Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing](https://arxiv.org/abs/2007.15779) |
| LGE image encoder | [Swin Transformer backbone](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt) · [License](licenses/Swin-UNETR-LICENSE) | Tang et al. [Self-Supervised Pre-Training of Swin Transformers for 3D Medical Image Analysis](https://openaccess.thecvf.com/content/CVPR2022/papers/Tang_Self-Supervised_Pre-Training_of_Swin_Transformers_for_3D_Medical_Image_Analysis_CVPR_2022_paper.pdf). CVPR, 2022. |
| CRO-Agent and CER-Agent | [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) | Yang et al. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). 2025. |

Baseline references include [HCM Risk-SCD](https://doi.org/10.1093/eurheartj/eht439), [ESC](https://doi.org/10.1093/eurheartj/ehac262), [AHA/ACC](https://doi.org/10.1161/CIR.0000000000001250), [MAARS](https://doi.org/10.1038/s44161-025-00679-1). ESC and AHA/ACC denote logistic regression models fitted to guideline variables.
