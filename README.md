<div align="center">

<h1 align="center">
  <img src="assets/logo.png" height="45" style="vertical-align: middle; margin-right: 5px;"> ATLAS: Agentic or Latent Visual Reasoning?<br>
  One Word is Enough for Both
</h1>

[[🌍 Project Page](https://atlas-oneword.github.io/)] [[📖 Paper](https://arxiv.org/pdf/2605.15198)] [[🤗 Model](https://huggingface.co/ZiyuG/ATLAS)] [[🤗 Data](https://huggingface.co/datasets/ZiyuG/ATLAS)]

</div>

## Overview

<p align="center">
    <img src="assets/intro_v4_00.png" width="95%" alt="ATLAS overview"/>
</p>

## ATLAS

<p align="center">
    <img src="assets/pipe_sep_00.png" width="84%" alt="ATLAS pipeline"/>
</p>

<p align="center">
    <img src="assets/lagrpo_00.png" width="84%" alt="LA-GRPO"/>
</p>

## Visualization

<p align="center">
    <img src="assets/vis1_part1_00.png" width="92%" alt="ATLAS qualitative examples"/>
</p>

<p align="center">
    <img src="assets/vis_attn1_00.png" width="92%" alt="ATLAS attention visualization"/>
</p>

## Getting Started

```bash
conda create -n atlas python=3.10 -y
conda activate atlas
pip install -r requirements.txt
cd ATLAS
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Download the checkpoint from [ZiyuG/ATLAS](https://huggingface.co/ZiyuG/ATLAS):

```bash
hf download ZiyuG/ATLAS --local-dir ./checkpoints/ATLAS
```

Download data from [ZiyuG/ATLAS](https://huggingface.co/datasets/ZiyuG/ATLAS):

```bash
hf download ZiyuG/ATLAS --repo-type dataset --local-dir ./data/eval
```

Download the judge from [Qwen/Qwen3-VL-235B-A22B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Instruct):

```bash
hf download Qwen/Qwen3-VL-235B-A22B-Instruct --local-dir ./checkpoints/Qwen3-VL-235B-A22B-Instruct
```

Run generation, then judge:

```bash
bash eval.sh ./checkpoints/ATLAS atlas
JUDGE_MODEL=./checkpoints/Qwen3-VL-235B-A22B-Instruct bash judge.sh
```

Metrics are written to `results/<dataset>/<tag>-<dataset>/logs/metrics.json`.

## Citation

```bibtex
@article{guo2026atlas,
  title={ATLAS: Agentic or Latent Visual Reasoning? One Word is Enough for Both},
  author={Guo, Ziyu and Liu, Rain and Chen, Xinyan and Heng, Pheng-Ann},
  journal={arXiv preprint arXiv:2605.15198},
  year={2026}
}
```
