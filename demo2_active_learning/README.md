# Demo 2 — Active Learning

## Research question
當人工標記預算逐步增加時，Uncertainty Sampling 是否比 Random Sampling 更有效率？

## Setting
- **資料**：CIFAR-10。訓練集 50,000 張當作未標記的 pool（標籤先藏起來，由程式模擬人工標註），測試集 10,000 張。
- **特徵**：ImageNet 預訓練、凍結的 ResNet-18，輸出 512 維向量。只需要抽一次。
- **模型**：`StandardScaler + LogisticRegression`，每一輪重新訓練。
- **預算**：初始隨機 50 張，每輪查詢 50 張，共 39 輪（50、100、…、**250**、…、2,000 張），5 個 random seeds。
  曲線刻意經過 **250 張**，對應 Demo 1（CIFAR-10 只用 250 個標籤）的設定，兩個 demo 可以直接對照。

## Methods（`strategies/`）
| 策略 | 檔案 | 想法 |
| --- | --- | --- |
| `random` | `random_sampling.py` | baseline：隨機挑 |
| `least_confidence` / `margin` / `entropy` | `uncertainty_sampling.py` | 挑模型最不確定的樣本（Lewis & Gale, 1994） |
| `coreset` | `coreset.py` | k-center greedy，挑能覆蓋特徵空間的樣本（Sener & Savarese, 2018） |

> **為什麼不用 modAL？** modAL 0.4.x 已停止維護，在 scikit-learn ≥ 1.8 會出現
> `check_X_y() got an unexpected keyword argument 'force_all_finite'`。
> 核心迴圈只有幾十行，自己實作更好重現，也更適合教學（見 `al_loop.py` 與 notebook 第 3 節）。

## GPU / CPU 分工

只有**抽特徵**需要 GPU，其餘都在 CPU 上執行：

```
 ds04 (GPU)                               任何電腦 (CPU)
 extract_features.py ──► data/cifar10_resnet18.npz ──► train.py / notebook
 需要 torch, torchvision     約 60 MB                 只需要 requirements.txt
```

### 步驟 1：抽特徵（ds04 上執行一次）
```bash
source ~/.venv/bin/activate
cd ~/SLDL-SemiSupervised-ActiveLearning
python demo2_active_learning/extract_features.py          # GB10 約 1–2 分鐘；CPU 約 15 分鐘
```
會自動下載 CIFAR-10 到 `data/`，輸出 `data/cifar10_resnet18.npz`。

### 步驟 2：取得特徵檔（三選一）
- **在 ds04 上直接跑**：不用做任何事。
- **從 ds04 複製到自己電腦**（Windows PowerShell，在 repo 根目錄執行）：
  ```powershell
  scp ds04:~/SLDL-SemiSupervised-ActiveLearning/data/cifar10_resnet18.npz .\data\
  ```
- **同學**：從 GitHub Release 下載，放進 `data/`：
  ```bash
  curl -L -o data/cifar10_resnet18.npz \
    https://github.com/yihsuankuo117-dotcom/SLDL-SemiSupervised-ActiveLearning/releases/download/features-v1/cifar10_resnet18.npz
  ```
  （維護者：在 GitHub → Releases → Draft a new release，tag 填 `features-v1`，把 npz 檔拖進附件後發布。）

### 步驟 3：跑實驗（CPU 即可）
```bash
python demo2_active_learning/train.py          # 4 策略 × 5 seeds，輸出 results/curves_cifar10.csv
```
沒有特徵檔也能先確認程式可以跑（sklearn 內建 digits，約 10 秒）：
```bash
python demo2_active_learning/train.py --dataset digits --n-init 20 --batch 10 --rounds 15 \
    --out demo2_active_learning/results/curves_digits.csv
```

### 步驟 4：Notebook
```bash
jupyter lab notebooks/demo2_active_learning.ipynb
```
找不到特徵檔時，notebook 會自動改用 digits，方便先檢查流程。

## Files
```
demo2_active_learning/
├─ extract_features.py   # GPU：CIFAR-10 → ResNet-18 特徵
├─ train.py              # CPU：所有策略 × seeds → results/*.csv
├─ al_loop.py            # run_al()：訓練 → 查詢 → 標註 的迴圈
├─ strategies/           # random / uncertainty / coreset
├─ utils/data.py         # 載入特徵檔或 digits
├─ utils/plots.py        # learning curves、查詢類別分佈
└─ results/              # curves_*.csv（會 commit）
```

## Tested environments
| 環境 | Python | numpy | scikit-learn | 備註 |
| --- | --- | --- | --- | --- |
| ds04（ARM64, NVIDIA GB10, CUDA 13.0） | 3.12 | 2.5.4 | 1.9.1 | torch 2.14.1+cu130 |
| Linux x86_64 CPU | 3.13 | 2.5.5 | 1.9.1 | digits 冒煙測試、notebook 全部執行通過 |
