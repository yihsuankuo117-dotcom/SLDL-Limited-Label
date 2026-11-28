# SLDL: Semi-supervised Learning & Active Learning

本專案包含兩個 CIFAR-10 Demo，供組員透過同一個 GitHub Repository 協作。

## Demos

1. `demo1_semi_supervised/`：比較少量標記資料下的 Supervised Learning、Pseudo-labeling 與 FixMatch。
2. `demo2_active_learning/`：比較 Random Sampling、Uncertainty Sampling 與 Core-set，觀察標記資料預算增加時的模型表現。執行方式見 [`demo2_active_learning/README.md`](demo2_active_learning/README.md)，notebook 在 `notebooks/demo2_active_learning.ipynb`。

## Environment

建議 Python 3.10–3.13（學校 ds04 使用 3.12）。所有組員請使用 `requirements.txt`。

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

## GPU / CPU 分工

需要 GPU 的步驟放在學校 ds04 上跑，產出的小檔案（例如特徵檔）再拿到任何電腦上用 CPU 執行。Demo 2 只有 `extract_features.py` 需要 GPU，細節見 `demo2_active_learning/README.md`。

## Notebook 輸出

第一次 clone 後請在 repo 裡執行一次 `nbstripout --install`，commit 時會自動清掉 notebook 輸出，避免組員之間的 merge 衝突。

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
