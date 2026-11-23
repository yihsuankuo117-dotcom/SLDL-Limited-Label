# Demo 1 — Semi-supervised Learning

## Research question
在只有 250 筆標記資料的 CIFAR-10 訓練情境下，未標記資料是否能改善分類效果？

## Methods
- Supervised baseline：只使用 250 筆標記資料訓練。
- Pseudo-labeling：使用模型對未標記資料產生 pseudo-label，再納入訓練。
- FixMatch：結合弱增強預測的 pseudo-label 與強增強影像的一致性訓練。

## Suggested outputs
- 各方法的 Test Accuracy / Loss
- Learning curves
- 固定標記資料抽樣與 random seed，確保公平比較

執行入口：`python train.py`
