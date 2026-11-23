# Demo 2 — Active Learning

## Research question
當人工標記預算逐步增加時，Uncertainty Sampling 是否比 Random Sampling 更有效率？

## Methods
- Random Sampling：每輪隨機挑選未標記資料。
- Uncertainty Sampling：每輪挑選模型最不確定的樣本（例如最小 prediction margin）。

## Suggested experiment
- 使用 CIFAR-10，固定初始標記集與測試集。
- 設定一系列 labeling budgets，例如 250、500、1,000、2,000、4,000。
- 每種策略在相同預算下比較 Test Accuracy。
- 多個 random seeds 重複實驗，呈現平均值與標準差。

## Note
modAL 的傳統分類器工作流程以 scikit-learn estimator 為主。若使用 PyTorch CNN，需自行實作 query strategy / estimator adapter，或先以 scikit-learn 分類器完成 modAL 示範。請在報告中清楚說明實際採用的模型與策略。

執行入口：`python train.py`
