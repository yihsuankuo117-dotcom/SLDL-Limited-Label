# Demo 2 — Active Learning

> 以下指令都在 `active_learning/` 資料夾裡執行（`cd active_learning`）。特徵檔放在 repo 根目錄的 `data/`。

## Research question
當人工標記預算逐步增加時，Uncertainty Sampling、Core-set、BADGE 是否比 Random Sampling 更有效率？

## Setting
- **資料**：CIFAR-10。訓練集 50,000 張當作未標記的 pool（標籤先藏起來，由程式模擬人工標註），測試集 10,000 張。
- **特徵**：ImageNet 預訓練、凍結的 ResNet-18，輸出 512 維向量。只需要抽一次。
- **模型**：`StandardScaler + LogisticRegression`，每一輪重新訓練。
- **預算**：初始隨機 50 張，每輪查詢 50 張，共 39 輪（50、100、…、**250**、…、2,000 張），5 個 random seeds。
  曲線刻意經過 **250 張**，對應 Demo 1（CIFAR-10 只用 250 個標籤）的設定，兩個 demo 可以直接對照。

## Methods（`al_demo/strategies/`）
| 策略 | 檔案 | 想法 |
| --- | --- | --- |
| `random` | `random_sampling.py` | baseline：隨機挑 |
| `least_confidence` / `margin` / `entropy` | `uncertainty_sampling.py` | 挑模型最不確定的樣本（Lewis & Gale, 1994） |
| `coreset` | `coreset.py` | k-center greedy，挑能覆蓋特徵空間的樣本（Sener & Savarese, 2018） |
| `badge` | `badge.py` | 梯度嵌入 + k-means++，同時考慮不確定性與多樣性（Ash et al., 2020） |

> **為什麼不用 modAL？** modAL 0.4.x 已停止維護，在 scikit-learn ≥ 1.8 會出現
> `check_X_y() got an unexpected keyword argument 'force_all_finite'`。
> 核心迴圈只有幾十行，自己實作更好重現，也更適合教學（見 `al_demo/al_loop.py` 與 notebook 第 3 節）。

## GPU / CPU 分工

只有**抽特徵**需要 GPU，其餘都在 CPU 上執行：

```
 ds04 (GPU)                               任何電腦 (CPU)
 scripts/extract_features.py ──► data/cifar10_resnet18.npz ──► scripts/train.py / notebook
 需要 torch, torchvision     約 55 MB（已在 repo）                只需要 requirements.txt
```

### 步驟 1：抽特徵（ds04 上執行一次；repo 已附特徵檔，通常可以跳過）
```bash
source ~/.venv/bin/activate
cd ~/SLDL-SemiSupervised-ActiveLearning/active_learning
python scripts/extract_features.py          # GB10 約 1–2 分鐘；CPU 約 10–30 分鐘（依電腦而定）
```
會自動下載 CIFAR-10 到 repo 根目錄的 `data/`，輸出 `data/cifar10_resnet18.npz`。

### 步驟 2：取得特徵檔
**特徵檔已經放在 repo 裡**：`data/cifar10_resnet18.npz`（約 55 MB，float16 壓縮）。`git clone` 之後就能直接跑步驟 3 和 notebook，不需要 GPU，也不用自己抽特徵。

只有改了 `extract_features.py`、想重新抽特徵時才需要步驟 1。在 ds04 上抽完之後，可以直接 commit 新的檔案，或從 ds04 複製到自己電腦（Windows PowerShell，在 repo 根目錄執行）：
```powershell
scp ds04:~/SLDL-SemiSupervised-ActiveLearning/data/cifar10_resnet18.npz .\data\
```

### 步驟 3：跑實驗（CPU 即可）
```bash
python scripts/train.py          # 6 策略 × 5 seeds，輸出 results/curves_cifar10.csv
```
沒有特徵檔也能先確認程式可以跑（sklearn 內建 digits，6 策略 × 5 seeds，10→250 張，約 10 秒）。這和 notebook 找不到特徵檔時的設定相同：
```bash
python scripts/train.py --dataset digits --n-init 10 --batch 10 --rounds 24 \
    --out results/curves_digits.csv
```

### 步驟 4：Notebook
```bash
jupyter lab demo_active_learning.ipynb
```
找不到特徵檔時，notebook 會自動改用 digits，方便先檢查流程。

## Files
```
active_learning/
├─ README.md
├─ requirements.txt
├─ demo_active_learning.ipynb   # Demo notebook
├─ al_demo/
│  ├─ al_loop.py                # run_al()：訓練 → 查詢 → 標註 的迴圈
│  ├─ strategies/               # random / uncertainty / coreset / badge
│  └─ utils/                    # data.py 載入特徵檔或 digits；plots.py 畫圖
├─ scripts/
│  ├─ extract_features.py       # GPU：CIFAR-10 → ResNet-18 特徵
│  └─ train.py                  # CPU：所有策略 × seeds → results/*.csv
└─ results/                     # curves_*.csv（會 commit）
```

## 結果（CIFAR-10，5 個 seeds 平均準確率 %）

| 標籤數 | random | least_confidence | entropy | margin | coreset | badge |
| --- | --- | --- | --- | --- | --- | --- |
| 250 | 74.9 | 72.5 | 71.7 | 75.3 | 71.5 | **76.4** |
| 1,000 | 80.0 | 80.4 | 80.1 | 81.3 | 77.6 | **81.5** |
| 2,000 | 81.3 | 82.2 | 82.3 | 82.7 | 79.5 | **83.3** |

全部 50,000 張都標註時為 86.8%。完整曲線見 `results/curves_cifar10.csv` 與 notebook。

## Tested environments
| 環境 | Python | numpy | scikit-learn | 備註 |
| --- | --- | --- | --- | --- |
| ds04（ARM64, NVIDIA GB10, CUDA 13.0） | 3.12 | 2.5.4 | 1.9.1 | torch 2.14.1+cu130 |
| Linux x86_64 CPU | 3.13 | 2.5.5 | 1.9.1 | digits 冒煙測試、notebook 全部執行通過 |

## Environment

建議 Python 3.10–3.13（學校 ds04 使用 3.12）。

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1   /   macOS、Linux: source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch / torchvision 只有 `scripts/extract_features.py` 需要，請依照是否有 NVIDIA GPU 從官方頁面安裝：https://pytorch.org/get-started/locally/
