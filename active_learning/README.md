# Demo 2 — Active Learning

> 以下指令都在 `active_learning/` 資料夾裡執行（`cd active_learning`）。特徵檔放在 repo 根目錄的 `data/`。

## Research question
當人工標記預算逐步增加時，Uncertainty Sampling（least confidence、entropy）是否比 Random Sampling 更有效率？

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
| `least_confidence` | `uncertainty_sampling.py` | 挑「最有把握的那一類機率」最低的樣本：$1 - \max_c p(c \mid x)$（Lewis & Gale, 1994） |
| `entropy` | `uncertainty_sampling.py` | 挑預測機率分布 entropy 最大的樣本：$-\sum_c p(c \mid x)\log p(c \mid x)$ |

另外還實作了 `margin`、`coreset`、`badge` 三種方法，結果放在最後的[補充資料](#補充資料其他-query-strategies)。

> **為什麼不用 modAL？** modAL 0.4.x 已停止維護，在 scikit-learn ≥ 1.8 會出現
> `check_X_y() got an unexpected keyword argument 'force_all_finite'`。
> 核心迴圈只有幾十行，自己實作更好重現，也更適合教學（見 `al_demo/al_loop.py` 與 notebook 第 4 節的精簡版迴圈）。

## GPU / CPU 分工

主要流程只有**抽特徵**需要 GPU，其餘（`scripts/train.py`、notebook）都在 CPU 上執行。另外的 ResNet-18 實驗（`scripts/train_resnet.py`）也需要 GPU，見[下方](#換成整個網路訓練的-resnet-18需要-gpu)：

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
python scripts/train.py          # 6 策略 × 5 seeds（含補充資料的 3 種），輸出 results/curves_cifar10.csv
python scripts/train.py --strategies random least_confidence entropy   # 只跑主要的 3 種
```
沒有特徵檔也能先確認程式可以跑（sklearn 內建 digits，6 策略 × 5 seeds，10→250 張，約 10 秒）：
```bash
python scripts/train.py --dataset digits --n-init 10 --batch 10 --rounds 24 \
    --out results/curves_digits.csv
```

### 步驟 4：Notebook
```bash
jupyter lab demo_active_learning.ipynb
```
notebook 只比較主要的 3 種方法（random、least confidence、entropy），架構和 Demo 1 的 notebook 相同：

1. 直覺：2D toy，uncertainty sampling 把點挑在決策邊界附近
2. 資料：一開始隨機標註的 50 張圖
3. 核心想法：三種方法只差「怎麼幫圖打分數」；least confidence 和 entropy 的差別
4. 實驗設定，以及實驗用的迴圈（精簡版）
5. 結果：學習曲線，以及和 random 的差距（同一個 seed 相減）
6. 為什麼標籤少時輸給 random：第一輪挑到的圖、類別分布、類別平衡、每批的多樣性
7. 換成 fine-tune / 從頭訓練的 ResNet-18，結論還成立嗎
8. 小結

notebook **不會重新跑完整實驗**，只讀取 `results/` 裡的結果畫圖，CPU 上幾分鐘就能跑完。需要特徵檔 `data/cifar10_resnet18.npz`（已在 repo）；為了顯示圖片，第一次執行若找不到 CIFAR-10 原始圖片，會自動下載到 repo 根目錄的 `data/cifar-10-batches-py/`（約 170 MB，和 Demo 1 共用，不會進 git）。第 7 節需要 `train_resnet.py` 的結果檔（已在 `results/`）。

## Files
```
active_learning/
├─ README.md
├─ requirements.txt
├─ demo_active_learning.ipynb   # Demo notebook
├─ al_demo/
│  ├─ al_loop.py                # run_al()：訓練 → 查詢 → 標註 的迴圈
│  ├─ strategies/               # random / uncertainty / coreset / badge
│  └─ utils/                    # data.py 載入特徵檔、CIFAR-10 圖片或 digits；plots.py 畫圖
├─ scripts/
│  ├─ extract_features.py       # GPU：CIFAR-10 → ResNet-18 特徵
│  ├─ train.py                  # CPU：所有策略 × seeds → results/*.csv
│  └─ train_resnet.py           # GPU：每輪重新訓練整個 ResNet-18（從頭 / --pretrained fine-tune）
└─ results/                     # curves_*.csv（會 commit）
```

## 結果（CIFAR-10，5 個 seeds 平均準確率 %）

| 標籤數 | random | least_confidence | entropy |
| --- | --- | --- | --- |
| 250 | **74.9** | 72.5 | 71.7 |
| 1,000 | 80.0 | **80.4** | 80.1 |
| 2,000 | 81.3 | 82.2 | **82.3** |

全部 50,000 張都標註時為 86.8%。完整曲線見 `results/curves_cifar10.csv` 與 notebook。

- **Cold start**：標籤少時 uncertainty sampling 輸給 random（250 張：74.9% vs 72.5% / 71.7%）。least confidence 到 700 張、entropy 到 1,000 張以後才一直贏 random。
- **標籤夠多以後才划算**：要達到 random 用 2,000 張的準確率（81.3%），least confidence 只要 1,350 張、entropy 1,400 張，約省下 30% 的標註。
- **為什麼前期會輸**：模型還很弱時，uncertainty sampling 挑的圖集中在少數類別（到 2,000 張時最少的類別只有最多的約 1/3，random 約 0.77），同一批 50 張也彼此很像。細節見 notebook 第 6 節。

## 換成整個網路訓練的 ResNet-18（需要 GPU）

上面的模型只在凍結特徵上訓練 logistic regression。下面兩組改成每一輪都**重新訓練整個 ResNet-18**，策略看的是網路自己的 softmax。兩組都用 `scripts/train_resnet.py`，需要 torch + torchvision 和 CUDA GPU（測試用 RTX 4050 Laptop）。

```bash
# A. ImageNet 預訓練 + 整個網路 fine-tune（輸入放大到 128x128）：50 → 2,000 張，每輪 +50，5 個 seeds
python scripts/train_resnet.py --pretrained --seeds 0 1 2 3 4 --full-label
# B. 從頭訓練（不用預訓練權重，CIFAR 版 3x3 stem）：500 → 5,000 張，每輪 +500，5 個 seeds
python scripts/train_resnet.py --full-label
```
CIFAR-10 會自動下載到 repo 根目錄的 `data/`（已經有的話可以用 `--data-dir` 指定位置）。`--full-label` 會在 AL 跑完後，再用同一個模型訓練一次全部 50,000 張，當作上限。中斷後加 `--resume` 可以接著跑。

### A. ImageNet 預訓練 + fine-tune（5 個 seeds 平均準確率 %）

| 標籤數 | random | least_confidence | entropy |
| --- | --- | --- | --- |
| 250 | **73.5** | 73.0 | 73.4 |
| 500 | **79.2** | 78.2 | 78.3 |
| 1,000 | 84.4 | **85.0** | 84.6 |
| 2,000 | 88.2 | **88.7** | 88.4 |

全部 50,000 張 fine-tune 時為 **95.7%**（`results/full_label_acc_cifar10_resnet18_pretrained.json`）。

- 只用 2,000 張就超過上面「凍結特徵 + LR 用全部 50,000 張」的 86.8%。這是因為整個網路一起訓練比只訓練線性分類器強，不是程式錯誤；和同一個模型自己的上限 95.7% 相比還差很多。
- 模型變強以後，三種方法幾乎打平。least confidence 到 700 張以後才一直小贏 random，要達到 random 2,000 張的準確率（88.2%）需要 1,750 張；entropy 和 random 幾乎重疊，要 1,950 張。

### B. 從頭訓練，沒有預訓練（5 個 seeds 平均準確率 %）

| 標籤數 | random | least_confidence | entropy |
| --- | --- | --- | --- |
| 500 | 43.3 | 43.2 | 43.3 |
| 1,000 | 51.9 | **52.5** | 51.2 |
| 2,000 | 62.6 | **64.1** | 64.0 |
| 3,000 | 70.7 | 71.1 | **71.9** |
| 4,000 | 75.7 | **77.7** | 76.9 |
| 5,000 | 78.4 | **81.2** | 80.6 |

全部 50,000 張從頭訓練時為 **94.5%**（`results/full_label_acc_cifar10_resnet18.json`）。

- 沒有預訓練時，少量標籤學不太起來：5,000 張只有約 80%，離上限 94.5% 還很遠；A 組 fine-tune 只用 1,000 張就有 84–85%。
- 標籤少時三種方法差不多，到 3,000 張以後 least confidence 和 entropy 才一直贏 random，差距也越拉越大（5,000 張：81.2% / 80.6% vs 78.4%）。要達到 random 5,000 張的準確率，兩者都只要 4,500 張。

## 補充資料：其他 query strategies

主要比較只用上面 3 種方法。以下 3 種也有實作，`scripts/train.py` 預設會一起跑，notebook 只比較主要 3 種；這 3 種的結果也在同一個 `results/curves_cifar10.csv` 裡，可以用 `al_demo/utils/plots.py` 的 `plot_curves` 自行畫出。

| 策略 | 檔案 | 想法 |
| --- | --- | --- |
| `margin` | `uncertainty_sampling.py` | 挑機率最高兩類差距最小的樣本 |
| `coreset` | `coreset.py` | k-center greedy，挑能覆蓋特徵空間的樣本（Sener & Savarese, 2018） |
| `badge` | `badge.py` | 梯度嵌入 + k-means++，同時考慮不確定性與多樣性（Ash et al., 2020） |

CIFAR-10，同樣設定（凍結特徵 + logistic regression），5 個 seeds 平均準確率 %，random 列出來方便對照：

| 標籤數 | random | margin | coreset | badge |
| --- | --- | --- | --- | --- |
| 250 | 74.9 | 75.3 | 71.5 | **76.4** |
| 1,000 | 80.0 | 81.3 | 77.6 | **81.5** |
| 2,000 | 81.3 | 82.7 | 79.5 | **83.3** |

- **margin** 從 100 張開始就一直贏 random，沒有明顯的 cold start；要達到 random 2,000 張的準確率只要 1,050 張。
- **coreset** 只追求覆蓋特徵空間、完全不看模型，在每個預算都是最差的；挑的類別也最不平均（dog 411 張，automobile 只有 36 張）。
- **badge** 同時考慮不確定性與多樣性，在每個預算都是最好的；只要 1,000 張就能達到 random 2,000 張的準確率。

ResNet-18 fine-tune（A 組，5 個 seeds 平均準確率 %）：

| 標籤數 | random | margin | coreset | badge |
| --- | --- | --- | --- | --- |
| 250 | 73.5 | 75.7 | 70.9 | **76.6** |
| 500 | 79.2 | 81.1 | 79.3 | **81.3** |
| 1,000 | 84.4 | 86.2 | 85.1 | **86.4** |
| 2,000 | 88.2 | 89.6 | 88.1 | **89.8** |

模型變強以後，margin 和 badge 仍然穩定贏 random（從 200 張起每個預算都贏），比主要的兩種 uncertainty sampling 更明顯；兩者都只要 1,450 張就能達到 random 2,000 張的準確率。coreset 和 random 互有輸贏。

ResNet-18 從頭訓練（B 組，只跑了 badge，5 個 seeds 平均準確率 %）：

| 標籤數 | random | badge |
| --- | --- | --- |
| 1,000 | **51.9** | 50.8 |
| 2,000 | 62.6 | **64.6** |
| 3,000 | 70.7 | **73.3** |
| 5,000 | 78.4 | **81.6** |

badge 從 2,000 張起就一直贏 random，比 least confidence / entropy（3,000 張起）更早；要達到 random 5,000 張的準確率只要 4,000 張。

## Tested environments
| 環境 | Python | numpy | scikit-learn | 備註 |
| --- | --- | --- | --- | --- |
| ds04（ARM64, NVIDIA GB10, CUDA 13.0） | 3.12 | 2.5.4 | 1.9.1 | torch 2.14.1+cu130 |
| Linux x86_64 CPU | 3.13 | 2.5.5 | 1.9.1 | digits 冒煙測試、舊版 notebook 全部執行通過 |
| Windows 11（RTX 4050 Laptop） | 3.14 | 2.4.6 | 1.9.0 | 新版 notebook 全部執行通過（pandas 3.0.3）；`train_resnet.py` 用 torch + CUDA |

## Environment

建議 Python 3.10–3.13（學校 ds04 使用 3.12）。

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1   /   macOS、Linux: source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch / torchvision 只有 `scripts/extract_features.py` 和 `scripts/train_resnet.py` 需要（notebook 和 `scripts/train.py` 不需要），請依照是否有 NVIDIA GPU 從官方頁面安裝：https://pytorch.org/get-started/locally/
