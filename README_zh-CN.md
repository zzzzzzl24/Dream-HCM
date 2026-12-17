<h1 align="center">Dream-HCM：基于多模态数据的肥厚型心肌病心源性猝死风险预测</h1>

<p align="center"><a href="./README.md">English</a> | <strong>简体中文</strong></p>

## 📰 最新动态

**2026-12-17** · 提供论文审查版本，包含五折训练、独立外部评估和单病例推理代码。

## 📑 方法概述

Dream-HCM 结合结构化临床变量、心脏磁共振延迟强化（LGE-CMR）影像和磁共振报告，预测肥厚型心肌病（HCM）患者的心源性猝死（SCD）风险。

- **CRO-Agent（临床表征优化智能体）** 根据统计证据和验证集反馈筛选临床变量，构建非线性特征。
- **CER-Agent（病例经验引导优化智能体）** 检索训练集中的相似病例，优化临床与报告特征，并为当前患者调整三种模态的融合权重。

[![Dream-HCM 总体框架、临床特征筛选与病例经验引导的多模态融合](docs/Figure2.png)](docs/Figure2.pdf)

### 仓库结构

```text
Dream-HCM/
├── dream_hcm/          # 数据读取、单模态编码器与多模态融合
├── cro_agent/          # 临床变量筛选与特征构建
├── cer_agent/          # 相似病例检索与路由权重调整
├── experience_bank/    # fold_0 至 fold_4 的训练特征和路由调整经验
├── configs/            # 实验配置、临床字段模板与权重清单
├── scripts/            # Qwen 服务启动与实验复现脚本
├── docs/               # 论文插图与离线安装说明
├── environment.yml     # 训练与推理环境
├── environment-qwen.yml  # Qwen 服务环境
├── inference.py        # 单病例预测
└── evaluate.py         # 根据已有预测计算指标
```

`experience_bank/` 每折包含 `train.npz`（训练特征）、`bank.npz`（路由调整收益）、`trials.json`（试验明细）和 `metrics.json`（校准参数）。下载的权重放在 `checkpoint/`，实验结果写入 `outputs/`。

## ⚙️ 快速开始

### 数据准备

- **研究数据（训练与评估）** · [申请下载 Dream-HCM 数据集](https://drive.google.com/file/d/19e0b27P-3p0Tz7AzAGkKzIQlRmXCcdeQ/view?usp=drive_link)。将 `DREAM_DATASET` 指向包含 `centerA` 至 `centerG` 的目录。
- **模型权重** · 如需直接推理，请[申请下载 Dream-HCM 权重](https://drive.google.com/drive/folders/1FkhWosexa8lg5JGOxAoWARejxrhQwud9?usp=drive_link)。将[清单](configs/checkpoints.json)中的六个模块目录放入 `checkpoint/`，每个目录包含 `fold_0` 至 `fold_4`。
- **预训练模型** · 下载 [BiomedBERT、Swin Transformer 和 Qwen3-32B](#models)。BiomedBERT 和 Qwen3-32B 需使用完整模型目录。

#### 数据结构

研究队列按中心和病例编号分层存放。以下以三种模态齐全的真实去标识化病例 `case0315` 为例。病例目录名、JSON 文件名（不含扩展名）和 `case_id` 必须一致。

```text
Dream_HCM_dataset/          # DREAM_DATASET 指向此目录
├── centerA/
│   ├── case0315/
│   │   ├── case0315.json   # 临床变量、报告、影像路径及结局
│   │   ├── LGE_raw.nii.gz  # 原始影像，供参考
│   │   ├── LGE.nii.gz      # 模型使用的预处理影像
│   │   └── LGE_gt.nii.gz   # 与预处理影像对齐的分割掩膜
│   └── …
├── centerB/
├── …
└── centerG/
```

| `case0315.json` 字段 | 格式 |
|---|---|
| `case_id`、`center` | 分别为 `case0315`、`centerA` |
| `clinical` | 包含[全部 61 个临床字段](configs/table_template.json)的对象。字段值为数值，缺失时填 `null`。 |
| `report` | 磁共振报告文本。研究队列中缺少报告时填 `null`。 |
| `raw_image_path`、`image_path`、`mask_path` | 依次填写上图中的原始影像、预处理影像和掩膜文件名。研究队列中无影像时三项均填 `null`。 |
| `event`、`followup_days` | 事件标签（0 或 1）和随访天数。 |

新病例推理需提供全部三种模态，省略 `center`、`event` 和 `followup_days`。原始影像及 `raw_image_path` 可省略。

### 环境配置

**终端 1 · Dream-HCM**。在 Linux x86-64 的项目根目录运行，替换示例路径。

```bash
conda env create -f environment.yml
conda activate Dream-HCM
export DREAM_BERT=/path/to/biomedbert
export DREAM_SWIN=/path/to/model_swinvit.pt
export DREAM_QWEN_TOKENIZER=/path/to/Qwen3-32B
```

**终端 2 · Qwen3-32B**。首次运行时创建服务环境，安装程序会自动下载 CUDA 11.8 对应版本。示例使用四张 GPU，请保持服务运行。另见[离线安装说明](docs/qwen-install.md)。

```bash
conda env create -f environment-qwen.yml
export DREAM_QWEN_TOKENIZER=/path/to/Qwen3-32B
bash scripts/serve_qwen.sh --check
bash scripts/serve_qwen.sh 0,1,2,3
```

### 模型训练与推理

回到**终端 1**，选择一张独立的 GPU，示例使用 4 号卡。

```bash
export CUDA_VISIBLE_DEVICES=4
```

**从头训练**。从空输出目录开始，依次训练单模态编码器、运行 CRO-Agent、训练融合模型并运行 CER-Agent。五折评估结果保存在 `outputs/metrics/`。

```bash
export DREAM_DATASET=/path/to/Dream_HCM_dataset
unset DREAM_BRANCHES
bash scripts/reproduce.sh all
```

**使用已有权重推理**。仓库提供[五折 CER 经验库](experience_bank/)，首次运行时自动补齐本地缓存，无需执行 `--prepare`。单病例推理无需原始研究数据。

```bash
python inference.py --checkpoints checkpoint --fold 0 --case-json /path/to/new_case/new_case.json
```

将 `new_case.json`、预处理后的 `LGE.nii.gz` 和对应掩膜 `LGE_gt.nii.gz` 放在研究队列目录外的同一文件夹中。JSON 需包含唯一病例 ID、全部临床变量及报告，省略 `center`、`event` 和 `followup_days`。使用自行训练的模型时，去掉最后一条命令中的 `--checkpoints checkpoint`。

**实验评估**。先按上例设置 `DREAM_DATASET`。运行 `bash scripts/reproduce.sh checkpoints` 评估提供的五折权重，结果保存在 `outputs/checkpoint_metrics/`。运行 `python evaluate.py` 可根据自行训练后保存的预测重新计算指标。

## 📊 实验结果

研究共纳入 7 个中心的 1,884 例患者。中心 A 仅用于训练，中心 B–F 依次作为验证中心。五个模型均在中心 G 的同一独立队列上测试。

在七种方法中，Dream-HCM 的平均 AUROC 在**跨中心内部验证**（791 例，**0.808 ± 0.058**）和**独立外部测试**（160 例，**0.736 ± 0.046**）中均最高。结果以五折均值 ± 标准差表示。

![Dream-HCM 与六种基线方法在验证集和外部测试集上的五折结果对比](./docs/test_result.png)

## 📚 资源与参考文献

<a id="models"></a>

### 预训练模型

| 模块 | 预训练权重 | 参考文献 |
|---|---|---|
| 心脏磁共振报告编码器 | [BiomedBERT (仅使用摘要预训练)](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract/tree/d673b8835373c6fa116d6d8006b33d48734e305d) | Gu et al. [Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing](https://arxiv.org/abs/2007.15779) |
| LGE 影像编码器 | [Swin UNETR 骨干网络](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt) · [许可证](licenses/Swin-UNETR-LICENSE) | Tang et al. [Self-Supervised Pre-Training of Swin Transformers for 3D Medical Image Analysis](https://openaccess.thecvf.com/content/CVPR2022/papers/Tang_Self-Supervised_Pre-Training_of_Swin_Transformers_for_3D_Medical_Image_Analysis_CVPR_2022_paper.pdf). CVPR, 2022. |
| CRO-Agent 和 CER-Agent | [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) | Yang et al. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). 2025. |

### 基线方法

- [HCM Risk-SCD](https://doi.org/10.1093/eurheartj/eht439) 用于估计五年心源性猝死风险。
- ESC 和 AHA/ACC 基线分别采用 [2022 ESC](https://doi.org/10.1093/eurheartj/ehac262) 和 [2024 AHA/ACC](https://doi.org/10.1161/CIR.0000000000001250) 指南中的相关变量拟合逻辑回归模型。
- [MAARS](https://doi.org/10.1038/s44161-025-00679-1) 为已发表的多模态模型。Fusion MLP 和 Fusion MoE 为本研究构建的融合基线。

## 📝 论文引用

在审稿件暂用以下引用格式。

> *Agent-driven multimodal prediction of sudden cardiac death risk in hypertrophic cardiomyopathy: a multicentre study*. Manuscript under review.

<a id="license"></a>

## 📄 使用许可

**当前代码及经验库仅供论文审查使用。** 经验库含去标识化病例编号、中心、结局和模型衍生特征。原始数据集不随代码分发。如需获取数据集，可通过论文中列出的联系方式在线联系通讯作者申请。
