<h1 align="center">Dream-HCM：基于多模态数据的肥厚型心肌病心源性猝死风险预测</h1>

<p align="center"><a href="./README.md">English</a> | <strong>简体中文</strong></p>

Dream-HCM 结合临床变量、心脏磁共振延迟强化（LGE-CMR）影像及报告，预测肥厚型心肌病患者的心源性猝死风险。CRO-Agent 筛选并构建临床特征，CER-Agent 参考相似病例调整各模态的融合权重。

## 📊 主要结果

在七种方法中，Dream-HCM 在跨中心验证和独立外部测试中的平均 AUROC 均最高，分别为 0.808 ± 0.058 和 0.736 ± 0.046。

![Dream-HCM 与六种基线方法在验证集和外部测试集上的五折结果对比](./docs/test_result.png)

## 快速开始

### 数据准备与环境配置

[申请下载数据集](https://drive.google.com/drive/folders/1pWYGtLXCH0PjSjVetFVm14pUKb8Yayx_?usp=drive_link)（7 个中心，1,884 例）。中心 A 仅用于训练，B–F 依次作为第 0–4 折验证集，G 用于独立外部测试。

将 `DREAM_DATASET` 指向包含 `centerA` 至 `centerG` 的根目录。在 Linux x86-64 的项目根目录执行以下命令，并替换为本地路径。预训练模型链接见文末。

```bash
conda env create -f environment.yml
conda activate Dream-HCM
export DREAM_DATASET=/path/to/Dream_HCM_dataset
export DREAM_BERT=/path/to/biomedbert
export DREAM_SWIN=/path/to/model_swinvit.pt
export DREAM_QWEN_TOKENIZER=/path/to/Qwen3-32B
python -m dream_hcm check
```

### 本地 Qwen 服务

两个智能体均使用 Qwen3-32B。另开终端，设置相同的模型路径，用四张 GPU 启动服务。本地接口未启用身份验证，请在可信主机上运行。

```bash
export DREAM_QWEN_TOKENIZER=/path/to/Qwen3-32B
bash scripts/serve_qwen.sh 0,1,2,3
```

已有 vLLM 环境时，将 `DREAM_QWEN_ENV` 设为环境目录。新建环境时，将 `DREAM_QWEN_WHEELS` 设为存放 [environment-qwen.yml](environment-qwen.yml) 所列 wheel 文件的绝对路径，再执行 `conda env create -f environment-qwen.yml`。

保持服务运行。回到原终端，执行 `export CUDA_VISIBLE_DEVICES=4` 选择另一张 GPU，再任选以下一种流程。

### 使用已发布权重

[申请下载权重](https://drive.google.com/drive/folders/1bfzNvx3rl0gohOvbH5B9eQNAclU2LoPC?usp=drive_link)。将 `table`、`CRO-agent`、`image`、`report`、`fusion` 和 `CER-agent` 放入 `checkpoint/`，每个目录包含 `fold_0` 至 `fold_4`，详见[校验清单](configs/checkpoints.json)。

首次使用每折权重时，需用原始队列和完整的 BiomedBERT 模型在 GPU 上构建经验库。`~/.local/share/Dream-HCM/frozen/` 含患者衍生信息，请勿公开。

```bash
python inference.py --checkpoints checkpoint --fold 0 --prepare
python inference.py --checkpoints checkpoint --fold 0 --check
python inference.py --checkpoints checkpoint --fold 0 --case-json /path/to/new_case/new_case.json
```

运行 `bash scripts/reproduce.sh checkpoints` 评估全部五折，结果保存在 `outputs/checkpoint_metrics/`。

### 从头训练

从空输出目录开始。完整流程依次训练单模态编码器、运行 CRO-Agent、训练融合模型，最后运行 CER-Agent 并评估。

```bash
unset DREAM_BRANCHES
bash scripts/reproduce.sh all
```

分阶段运行时，依次将 `all` 换为 `branches`、`cro`、`fusion`、`cer`。可用 `python evaluate.py` 根据已有预测重新计算指标，结果保存在 `outputs/metrics/`。

训练完成后，单病例推理时省略 `--checkpoints checkpoint`。

```bash
python inference.py --fold 0 --case-json /path/to/new_case/new_case.json
```

### 新病例格式

在研究队列目录外单独建文件夹，放入 `new_case.json`、预处理后的 `LGE.nii.gz` 和对应掩膜 `LGE_gt.nii.gz`。JSON 需包含唯一病例 ID、全部临床变量和报告，省略 `center`、`event` 和 `followup_days`。

输出 JSON 包含风险概率、验证集阈值、二分类结果及路由权重（临床、报告、影像）。仅供科研使用。

## 资源与参考文献

### 预训练模型

| 模块 | 预训练权重 | 参考文献 |
|---|---|---|
| 心脏磁共振报告编码器 | [BiomedBERT (仅使用摘要预训练)](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract/tree/d673b8835373c6fa116d6d8006b33d48734e305d) | Gu et al. [Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing](https://arxiv.org/abs/2007.15779) |
| LGE 影像编码器 | [Swin UNETR 骨干网络](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt) · [许可证](licenses/Swin-UNETR-LICENSE) | Tang et al. [Self-Supervised Pre-Training of Swin Transformers for 3D Medical Image Analysis](https://openaccess.thecvf.com/content/CVPR2022/papers/Tang_Self-Supervised_Pre-Training_of_Swin_Transformers_for_3D_Medical_Image_Analysis_CVPR_2022_paper.pdf). CVPR, 2022. |
| CRO-Agent 和 CER-Agent | [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) | Yang et al. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). 2025. |

基线文献包括 [HCM Risk-SCD](https://doi.org/10.1093/eurheartj/eht439)、[ESC](https://doi.org/10.1093/eurheartj/ehac262)、[AHA/ACC](https://doi.org/10.1161/CIR.0000000000001250)、[MAARS](https://doi.org/10.1038/s44161-025-00679-1)。ESC 和 AHA/ACC 均为基于指南变量拟合的逻辑回归模型。
