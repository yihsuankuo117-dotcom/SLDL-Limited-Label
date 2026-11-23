# SLDL: Semi-supervised Learning & Active Learning

本專案包含兩個 CIFAR-10 Demo，供組員透過同一個 GitHub Repository 協作。

## Demos

1. `demo1_semi_supervised/`：比較少量標記資料下的 Supervised Learning、Pseudo-labeling 與 FixMatch。
2. `demo2_active_learning/`：使用 modAL 比較 Random Sampling 與 Uncertainty Sampling，觀察標記資料預算增加時的模型表現。

## Environment

建議 Python 3.10 或 3.11。所有組員請使用相同 Python 版本及 `requirements.txt`。

```bash
# 建立虛擬環境
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 安裝一般套件
pip install -r requirements.txt
```

PyTorch / torchvision 請依照電腦是否有 NVIDIA GPU，從官方安裝頁選擇對應版本：
https://pytorch.org/get-started/locally/

確認環境：
```bash
python -c "import torch, torchvision, sklearn; print(torch.__version__); print(torchvision.__version__); print(sklearn.__version__)"
```

## Data

使用 `torchvision.datasets.CIFAR10` 自動下載資料。資料放在 `data/`，不會提交到 GitHub。

## Collaboration

- 每個 Demo 建議由不同組員負責。
- 不要直接把未完成的實驗結果推到 `main`。
- 建立分支，例如 `demo1-pseudolabel`、`demo2-uncertainty`。
- 完成後透過 Pull Request 合併。
- 不要提交 `.venv/`、資料集、模型權重或大型輸出檔。

## Reproducibility

每次實驗請固定並記錄 random seed、標記資料數量、訓練 epoch、模型架構及超參數。
