# SLDL 期末專題：Limited Labels（半監督學習 + 主動學習）

本 repo 包含兩個 Demo，各自有獨立的 README、requirements、notebook、程式碼與結果。

| Demo | 主題 | 入口 |
|---|---|---|
| Demo 1 | 半監督學習（Supervised vs. Pseudo-Label vs. FixMatch） | [semi_supervised/](semi_supervised/README.md) |
| Demo 2 | 主動學習（Active Learning） | [active_learning/](active_learning/README.md) |

## Repo 結構

```
sldl-limited-labels/
├── README.md            ← 本檔：專案總覽、兩個 Demo 的入口
├── .gitignore           ← 排除 CIFAR-10 原始圖片、模型權重、影片、暫存檔
├── slides/              ← 期末簡報 PDF（以及原始檔或雲端連結）
├── data/                ← 抽好的特徵檔 cifar10_resnet18.npz（在 git 裡）；CIFAR-10 原始圖片由程式自動下載，不進 git
├── semi_supervised/     ← Demo 1
└── active_learning/     ← Demo 2
```
