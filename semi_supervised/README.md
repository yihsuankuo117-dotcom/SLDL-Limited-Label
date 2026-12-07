# Demo 1 — Semi-supervised Learning：CIFAR-10 只用 250 個標籤

> 以下指令都在 `semi_supervised/` 資料夾裡執行（`cd semi_supervised`）。

## Research question
只有 250 個標籤（每類 25 張）時，**沒有標籤的 49,750 張圖片**能讓模型變好多少？
比較 Supervised only、Pseudo-Label、FixMatch。

## Setting
- **資料**：CIFAR-10。訓練集每類隨機抽 25 張當作有標籤資料（固定 seed，存在 `splits/cifar10_250_seed0.json`），全部 50,000 張訓練圖當作無標籤資料（標籤藏起來，只用來記錄偽標籤正確率），測試集 10,000 張。
- **模型**：WRN-28-2（1.5M 參數，從頭訓練，不用預訓練權重），和 FixMatch 論文相同。
- **共同設定**（FixMatch 論文 Table 2）：SGD + Nesterov，momentum 0.9，lr 0.03 + cosine decay，weight decay 5e-4，B = 64，μ = 7（每步 448 張無標籤），τ = 0.95，用 EMA(0.999) 權重評估。
- **訓練步數**：論文用 2^20 ≈ 1M 步（單張 GPU 要好幾天）；本 Demo 預設 **2^16 = 65,536 步**（`--iters` 可調）。

## Methods（`ssl_demo/train.py`）
| method | 論文 | 無標籤 loss |
| --- | --- | --- |
| `supervised` | — | 無，只用 250 張有標籤圖 |
| `pseudo_label` | Lee (2013) | 弱增強圖的 argmax 當硬標籤，信心 ≥ τ 才算，在**同一張**弱增強圖上算 cross-entropy；權重 α(t) 在前 40% 訓練從 0 線性升到 1（Lee 的 Eq. 16） |
| `fixmatch` | Sohn et al. (2020) | 弱增強圖產生硬標籤，信心 ≥ τ 才算，在**強增強**圖（RandAugment + Cutout）上算 cross-entropy；λ_u = 1 |

> Pseudo-Label 的信心門檻來自 FixMatch 論文 Eq. (2) 對 pseudo-labeling 的寫法（Lee 原文沒有門檻，但用了 α(t) ramp-up）；兩者結合後三個方法只差在「怎麼用無標籤資料」，比較最公平。

## 執行

### 步驟 1：在 ds04 上訓練（GPU）
```bash
ssh ds04
source ~/.venv/bin/activate
cd ~/SLDL-SemiSupervised-ActiveLearning && git pull
cd semi_supervised
pip install -r requirements.txt            # torch 已在 venv 裡就會跳過

# (a) 1 分鐘的程式檢查，不需要資料集
python scripts/train.py --method fixmatch --iters 200 --eval-every 100 --synthetic --workers 2

# (b) 正式訓練：三個方法依序跑，建議在 tmux 裡執行，斷線也不會中斷
tmux new -s ssl
bash scripts/run_all.sh                    # 預設 2^16 步；ITERS=16384 bash scripts/run_all.sh 可以跑短一點
# Ctrl-b d 離開 tmux；之後 tmux attach -t ssl 回來看進度
```
- 第一次執行會自動下載 CIFAR-10（約 170 MB）到 repo 根目錄的 `data/`，並產生 `splits/cifar10_250_seed0.json`。
- 每 1,024 步會評估一次並存 `last.pt`；中斷後重新執行同一個指令會**自動接續**。
- 也可以分開跑：`python scripts/train.py --method fixmatch`（`--help` 看所有參數）。

### 步驟 2：取得結果
每個 run 會輸出到 `results/<method>_250_seed0/`：

| 檔案 | 內容 | 進 git？ |
| --- | --- | --- |
| `config.json` | 超參數 | ✅ |
| `train_log.csv` | 每 128 步：loss、通過門檻的比例（mask rate）、偽標籤正確率、每步秒數 | ✅ |
| `eval_log.csv` | 每 1,024 步：測試準確率（EMA / raw）、50,000 張無標籤圖的偽標籤品質 | ✅ |
| `predictions.npz` | 最終 EMA 模型對 test / train 的機率（float16，約 1 MB），notebook 畫 confusion matrix 用 | ✅ |
| `final.json` | 最終測試準確率 | ✅ |
| `last.pt`、`model_ema.pt` | 權重（約 6–20 MB） | ❌（`.gitignore`） |

訓練完在 ds04 上 commit 這些小檔案（和 `splits/`）並 push，或用 `scp -r ds04:~/SLDL-SemiSupervised-ActiveLearning/semi_supervised/results ./` 複製回自己電腦。

```bash
python scripts/plot_results.py            # -> results/figures/accuracy_curves.png, pseudo_label_quality.png, summary.md
```

### 步驟 3：Notebook（錄 Demo 影片用，CPU 即可）
```bash
jupyter lab demo_semi_supervised.ipynb
```
Notebook 只讀 `results/` 的紀錄，不會重新訓練：250 張標籤長什麼樣子 → 兩個方法的核心 loss → 弱 / 強增強範例 → 準確率曲線 → 偽標籤品質 → confusion matrix → FixMatch 的偽標籤範例 → 小結。

repo 裡的 notebook 已經附上執行結果，在 GitHub 上點開就能直接看到所有圖表（不必自己執行）。

## Results
ds04（NVIDIA GB10）上各訓練 2^16 = 65,536 步，seed 0，1 個 fold。訓練時間：Supervised 約 1.4 小時、Pseudo-Label 約 1.7 小時、FixMatch 約 2 小時（約 0.13 秒／步）。

| 方法 | 步數 | 測試準確率（EMA，最終） | 無標籤圖信心 ≥ τ 的比例 | 這些偽標籤的正確率 |
| --- | --- | --- | --- | --- |
| Supervised only | 65,536 | 43.73% | – | – |
| Pseudo-Label | 65,536 | 43.05% | 81.2% | 44.5% |
| **FixMatch** | 65,536 | **90.20%** | 91.5% | 93.5% |
| FixMatch（論文，2^20 步，5 folds） | 1,048,576 | 94.93 ± 0.65% | | |

![accuracy curves](results/figures/accuracy_curves.png)
![pseudo-label quality](results/figures/pseudo_label_quality.png)

**解讀**
- **FixMatch** 只用論文 1/16 的步數就從 43.7% 進步到 90.2%：偽標籤來自弱增強圖（容易、可靠，正確率約 93%），卻要求模型在強增強圖上答對，迫使模型學到穩健的特徵。
- **Pseudo-Label** 幾乎沒有超越 Supervised：只看過 250 張圖的模型對 80% 的無標籤圖「很有信心」，但其中只有約 45% 正確。模型拿自己的錯誤答案訓練自己（**confirmation bias**），而且在同一張圖上算 loss，偽標籤本來就是模型自己的預測，幾乎沒有新資訊（loss_u 接近 0）。這和文獻中 Pseudo-Label 在 CIFAR-10 / 250 標籤時表現有限的結果一致，也正是 FixMatch 加入「強增強一致性」的動機。
- 只有 1 個 seed／fold，數字會隨抽到的 250 張圖變動；論文用 5 個 fold 取平均。

## Files
```
semi_supervised/
├─ README.md
├─ requirements.txt
├─ demo_semi_supervised.ipynb   # Demo notebook（讀取 results/ 畫圖）
├─ ssl_demo/
│  ├─ train.py                  # 三個方法共用的訓練迴圈（Config 裡有所有超參數）
│  ├─ data.py                   # CIFAR-10、250 標籤 split、弱 / 強增強
│  ├─ randaugment.py            # FixMatch 版 RandAugment + Cutout
│  ├─ wrn.py                    # WRN-28-2
│  └─ plots.py                  # 共用畫圖函式
├─ scripts/
│  ├─ train.py                  # CLI：python scripts/train.py --method fixmatch
│  ├─ run_all.sh                # 依序訓練三個方法並畫圖
│  └─ plot_results.py           # 產生 results/figures/
├─ splits/                      # 250 張有標籤圖片的 index
└─ results/                     # 訓練紀錄與預測
```

## References
- D.-H. Lee. *Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks.* ICML 2013 Workshop on Challenges in Representation Learning.
- K. Sohn et al. *FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence.* NeurIPS 2020.
- RandAugment 運算列表與 WRN 細節參考常見的 FixMatch PyTorch 重現（kekmodel/FixMatch-pytorch、Google Research 官方 TensorFlow 版）。
