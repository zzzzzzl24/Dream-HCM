<h1 align="center">Dream-HCM: Agent-driven Multimodal SCD Risk Prediction</h1>

<p align="center"><strong>English</strong> | <a href="./README_zh-CN.md">简体中文</a></p>

## 📰 News

**2026-12-17** · The peer-review version includes code for five-fold training, external evaluation and single-case inference.

## 📑 Overview

Dream-HCM estimates the risk of sudden cardiac death (SCD) in patients with hypertrophic cardiomyopathy (HCM). It combines structured clinical variables, late gadolinium enhancement cardiac MRI (LGE-CMR) images and MRI reports.

- **CRO-Agent** selects clinical variables and constructs nonlinear features using statistical evidence and validation feedback.
- **CER-Agent** retrieves similar training cases, refines clinical and report features, and adjusts the weight of each modality for the individual patient.

[![Dream-HCM architecture, clinical feature selection and case-guided fusion](docs/Figure2.png)](docs/Figure2.pdf)

### Repository Structure

```text
Dream-HCM/
├── dream_hcm/          # Data loading, modality encoders and fusion
├── cro_agent/          # Clinical variable selection and feature construction
├── cer_agent/          # Similar-case retrieval and routing adjustments
├── experience_bank/    # Training features and routing trials for fold_0 to fold_4
├── configs/            # Experiment settings, clinical schema and checkpoint manifest
├── scripts/            # Qwen service and experiment scripts
├── docs/               # Figures and offline installation guide
├── environment.yml     # Training and inference environment
├── environment-qwen.yml  # Qwen service environment
├── inference.py        # Single-case prediction
└── evaluate.py         # Metrics from saved predictions
```

Each fold in `experience_bank/` contains `train.npz` (features), `bank.npz` (routing gains), `trials.json` (trial details) and `metrics.json` (calibration). Downloaded weights go in `checkpoint/`. Runs write results to `outputs/`.

## ⚙️ Quick Start

### Data Preparation

- **Study data (training and evaluation)** · [Request the Dream-HCM dataset](https://drive.google.com/file/d/19e0b27P-3p0Tz7AzAGkKzIQlRmXCcdeQ/view?usp=drive_link). Set `DREAM_DATASET` to the directory containing `centerA` through `centerG`.
- **Model weights** · For inference without retraining, [request the Dream-HCM checkpoints](https://drive.google.com/drive/folders/1FkhWosexa8lg5JGOxAoWARejxrhQwud9?usp=drive_link). Place the six [module directories](configs/checkpoints.json) under `checkpoint/`, each with `fold_0` through `fold_4`.
- **Pretrained models** · Download [BiomedBERT, Swin Transformer and Qwen3-32B](#models). Use full snapshots for BiomedBERT and Qwen3-32B.

#### Dataset Structure

The study cohort is organized by center and case ID. This example uses a de-identified case with all three modalities. The folder name, JSON filename stem and `case_id` must match.

```text
Dream_HCM_dataset/          # DREAM_DATASET
├── centerA/
│   ├── case0315/
│   │   ├── case0315.json   # Clinical data, report, file references and outcome
│   │   ├── LGE_raw.nii.gz  # Original scan for reference
│   │   ├── LGE.nii.gz      # Processed image used by the model
│   │   └── LGE_gt.nii.gz   # Segmentation mask aligned with LGE.nii.gz
│   └── …
├── centerB/
├── …
└── centerG/
```

| Fields in `case0315.json` | Format |
|---|---|
| `case_id`, `center` | `case0315`, `centerA` |
| `clinical` | Object containing all [61 clinical fields](configs/table_template.json). Use numbers or `null` for missing values. |
| `report` | MRI report text, or `null` if unavailable in the study cohort. |
| `raw_image_path`, `image_path`, `mask_path` | Local filenames shown above, in that order. Set all three to `null` for study cases without imaging. |
| `event`, `followup_days` | Event indicator (0 or 1) and follow-up duration in days. |

New-case inference requires all three modalities. Omit `center`, `event` and `followup_days`. The original scan and `raw_image_path` are optional.

### Environment Setup

**Terminal 1 · Dream-HCM**. Run from the repository root on Linux x86-64 and replace the example paths.

```bash
conda env create -f environment.yml
conda activate Dream-HCM
export DREAM_BERT=/path/to/biomedbert
export DREAM_SWIN=/path/to/model_swinvit.pt
export DREAM_QWEN_TOKENIZER=/path/to/Qwen3-32B
```

**Terminal 2 · Qwen3-32B**. Create the service environment once. The installer downloads CUDA 11.8 builds automatically. Keep the service running on four GPUs. See [offline installation](docs/qwen-install.md) if needed.

```bash
conda env create -f environment-qwen.yml
export DREAM_QWEN_TOKENIZER=/path/to/Qwen3-32B
bash scripts/serve_qwen.sh --check
bash scripts/serve_qwen.sh 0,1,2,3
```

### Model Training & Inference

In **Terminal 1**, select a separate GPU. The examples use GPU 4.

```bash
export CUDA_VISIBLE_DEVICES=4
```

**Train from scratch**. Start with a clean output directory. The full run trains the encoders, runs CRO-Agent, trains the fusion model and runs CER-Agent. Five-fold metrics are saved to `outputs/metrics/`.

```bash
export DREAM_DATASET=/path/to/Dream_HCM_dataset
unset DREAM_BRANCHES
bash scripts/reproduce.sh all
```

**Inference with supplied weights**. The [five CER experience banks](experience_bank/) populate missing local cache files automatically. Skip `--prepare`. Single-case inference does not require the original study cohort.

```bash
python inference.py --checkpoints checkpoint --fold 0 --case-json /path/to/new_case/new_case.json
```

Place `new_case.json`, processed `LGE.nii.gz` and the matching `LGE_gt.nii.gz` mask together outside the study directory. Include a unique ID, clinical variables and the report. Omit `center`, `event` and `followup_days`. For a locally trained model, omit `--checkpoints checkpoint` from the last command.

**Evaluation**. Set `DREAM_DATASET` as shown above. Run `bash scripts/reproduce.sh checkpoints` to evaluate all five supplied models and save metrics to `outputs/checkpoint_metrics/`. Run `python evaluate.py` to recompute metrics from your own saved predictions.

## 📊 Experimental Results

The study included 1,884 patients from seven centers. Center A contributed only to training. Centers B–F each served once as the validation center. All five models were tested on the same independent cohort from center G.

Dream-HCM had the highest mean AUROC among seven methods in both **cross-center validation** (791 cases, **0.808 ± 0.058**) and **external testing** (160 cases, **0.736 ± 0.046**). Values are means ± standard deviations across five folds.

![Five-fold comparison of Dream-HCM and six baselines on the validation and external cohorts](./docs/test_result.png)

## 📚 Resources and References

<a id="models"></a>

### Pretrained Models

| Component | Pretrained weights | Reference |
|---|---|---|
| MRI report encoder | [BiomedBERT (abstracts only)](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract/tree/d673b8835373c6fa116d6d8006b33d48734e305d) | Gu et al. [Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing](https://arxiv.org/abs/2007.15779) |
| LGE image encoder | [Swin Transformer backbone](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt) · [License](licenses/Swin-UNETR-LICENSE) | Tang et al. [Self-Supervised Pre-Training of Swin Transformers for 3D Medical Image Analysis](https://openaccess.thecvf.com/content/CVPR2022/papers/Tang_Self-Supervised_Pre-Training_of_Swin_Transformers_for_3D_Medical_Image_Analysis_CVPR_2022_paper.pdf). CVPR, 2022. |
| CRO-Agent and CER-Agent | [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) | Yang et al. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). 2025. |

### Baseline Methods

- [HCM Risk-SCD](https://doi.org/10.1093/eurheartj/eht439) estimates five-year SCD risk.
- The ESC and AHA/ACC baselines use logistic regression fitted to variables from the [2022 ESC](https://doi.org/10.1093/eurheartj/ehac262) and [2024 AHA/ACC](https://doi.org/10.1161/CIR.0000000000001250) guidelines.
- [MAARS](https://doi.org/10.1038/s44161-025-00679-1) is a published multimodal model. Fusion MLP and Fusion MoE are study-specific fusion baselines.

## 📝 Citation

Provisional citation for the manuscript under review

> *Agent-driven multimodal prediction of sudden cardiac death risk in hypertrophic cardiomyopathy: a multicentre study*. Manuscript under review.

<a id="license"></a>

## 📄 License

**The code and experience banks are provided solely for peer review of the manuscript.** The banks include pseudonymous case IDs, centers, outcomes and model-derived features. The original dataset is not included. To request access online, contact the corresponding author using the contact details in the manuscript.
