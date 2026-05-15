# Homework12 — ARIA v8.0 The Classification Engine

> NTU 遙測與空間資訊之分析與應用（Prof. Su Wen-Ray）— Week 12 Homework
> Post-Earthquake Land Cover Classification — 秀林／太魯閣研究區

| 項目 | 內容 |
|---|---|
| 作者 | 謝承佑（Cheng-Yu Hsieh） |
| 研究區 | 秀林鄉／太魯閣周邊（121.40–121.80°E, 24.10–24.25°N）|
| 災害事件 | 2024-04-03 花蓮地震 M7.4 |
| 影像來源 | Sentinel-2 L2A via Microsoft Planetary Computer STAC API |
| 主交付 | [ARIA_v8_Classification.ipynb](ARIA_v8_Classification.ipynb)（36 cells，4 Task + 8 補強）|
| 報告 | [ARIA_v8_Report.md](ARIA_v8_Report.md) |

---

## TL;DR

本作業將 ARIA 從 v7.0（pixel-level 閾值）升級到 v8.0（機器學習分類器）。延續 W8–W10 之 STAC API + Sentinel-2 工作流，以使用者於 Google Earth Pro 繪製的 17 個 KMZ 多邊形（5 類 ROI）訓練 Random Forest，輸出秀林／太魯閣震後土地覆蓋分類圖。內部以 confusion matrix + UA/PA 分項表評估，外部以強化版 ΔNDVI 差分（多時序合成 + 形態學清理 + 最小面積過濾）作為獨立驗證（原作業提供之 SWCB KML 連結內容錯誤，故採此延續 W9 之替代方案）。

## 主要結果

| 指標 | 值 |
|---|---:|
| Test accuracy (20% holdout) | **88.8%** |
| OOB accuracy | **89.3%** |
| Cohen κ | **0.85** |
| Macro F1 | 0.83 |
| Weighted F1 | 0.89 |
| JM 最小距離 | 0.83 (Forest vs Cropland) |
| ΔNDVI Recall | **0.957** |
| ΔNDVI Precision | 0.093 |
| ΔNDVI IoU | 0.093 |

**Feature importance 排序（由高至低）**：SWIR1 (B11, 23.2%) > SWIR2 (B12, 22.5%) > NIR (B08, 16.7%) > Blue (B02, 14.7%) > Red (B04, 14.5%) > Green (B03, 8.5%)。在山區震後分類中 SWIR 主導，與課堂示範花蓮市（NIR 主導）的特徵重要性截然不同——同一 RF 分類器在不同地形上會學到不同的判別維度。

## 土地覆蓋面積估計

| Class | 類別 | Area (ha) | % |
|---:|---|---:|---:|
| 1 | Water 水體 | 22,584 | 35.4 |
| 2 | Forest 森林 | 28,893 | 45.3 |
| 3 | Cropland 農田 | 4,217 | 6.6 |
| 4 | Bare/Landslide 裸地/崩塌 | 7,988 | 12.5 |
| 5 | Built-up 建物/都市 | 97 | 0.15 |

---

## Directory Structure

```
.
├── README.md                        # 本檔
├── ARIA_v8_Classification.ipynb     # 主交付 notebook（36 cells，已 nbconvert 全部執行通過）
├── ARIA_v8_Report.md                # 完整中文報告（22 KB）
├── aria_v8_run.py                   # 純 Python 批次執行版
├── build_notebook.py                # Notebook 生成器（從 cell 定義建立 .ipynb）
├── requirements.txt                 # 套件需求
├── KML12/                           # 使用者繪製的 5 類訓練 ROI KMZ
│   ├── 水體.kmz
│   ├── 森林.kmz
│   ├── 農地.kmz
│   ├── 裸露地.kmz
│   └── 建物.kmz
├── data/                            # 外部資料
│   └── 20240802新生崩塌地.kml       # SWCB KML（從作業 Drive 下載到的內容為 ipynb，已標註為錯誤）
└── outputs/                         # 所有輸出
    ├── rgb_falsecolor.png           # RGB + 假色彩
    ├── kmeans_classification.png    # K-means 分類圖
    ├── kmeans_nir_red_scatter.png   # [補強] NIR vs Red 散佈圖
    ├── kmeans_spectra_curves.png    # [補強] 各群平均光譜曲線
    ├── kmeans_k_comparison.png      # [補強] K=3/5/7 + Elbow plot
    ├── kmeans_vs_rf.png             # K-means vs RF 並排
    ├── rf_classification.png        # Random Forest 分類圖
    ├── roi_spatial_distribution.png # [補強] ROI 空間分布疊加 RGB
    ├── feature_importance.png       # Feature importance bar chart
    ├── confusion_matrix.png         # 內部混淆矩陣
    ├── swcb_overlay.png             # RF vs ΔNDVI TP/FN/FP overlay
    ├── fn_fp_grid_heatmap.png       # [補強] FN/FP 10×10 網格量化熱圖
    ├── area_stats.png               # 面積圓餅 + 長條
    ├── class_area_stats.csv         # 面積統計
    ├── kmeans_cluster_spectra.csv   # K-means 各群光譜
    ├── user_producer_accuracy.csv   # [補強] UA/PA 分項表
    ├── results.json                 # 所有數值結果
    └── llm_report.md                # Template 中文災情報告
```

## How to Reproduce

### Option 1: Run the notebook

```bash
pip install -r requirements.txt
jupyter notebook ARIA_v8_Classification.ipynb
# 從上到下依序執行 36 cells
```

### Option 2: Run the Python batch script

```bash
pip install -r requirements.txt
python aria_v8_run.py
# 約 2-3 分鐘執行完成（含 STAC 串流 Sentinel-2 影像）
# 所有輸出寫入 outputs/
```

### Option 3: Rebuild notebook from script

```bash
python build_notebook.py
# 將 aria_v8_run.py 的邏輯重組成 36 cells 的 .ipynb
```

---

## 4 Tasks + 8 Augmentations

| Task | 內容 | 補強項 |
|---|---|---|
| **1 K-means** (15%) | K=5 非監督分類 | (a) NIR vs Red 散佈圖 / (b) 各群光譜曲線 / (c) K=3/5/7 + Elbow |
| **2 RF** (25%) | Method B：使用者 KMZ ROI 訓練 RF (n_est=200) | (d) ROI 4 項智慧驗證 / (e) ROI 空間分布視覺化 |
| **3 Validation** (35%) | Confusion matrix + 外部 ΔNDVI 替代驗證 | (f) UA/PA 分項表 / (g) 形態學清理 + 最小面積過濾 / (h) FN/FP 10×10 網格熱圖 |
| **4 LLM Report** (25%) | 面積統計 + Template 中文災情報告 + Critical Eval | — |

### Key Methodological Choices

1. **K-means cluster label via KMZ anchor**：5 個 cluster 用使用者 KMZ ROI 平均光譜作為 anchor，最近鄰指派 label，確保 5 cluster 都對應到 5 種地物（避免「Forest 重複出現、Bare 缺席」的常見問題）。
2. **`rasterize(all_touched=True)`**：邊界半覆蓋像素也納入訓練（依練習十一作法）。
3. **訓練樣本策略**：使用全部 KMZ ROI 像素，對極大類（Water/Forest）設 3,000 上限避免類別不平衡，配合 `class_weight="balanced"`。
4. **強化版 ΔNDVI**：原始閾值規則 → 形態學開閉清理 → 最小連通面積 ≥ 5 px (0.2 ha) 過濾雜訊。
5. **獨立驗證精神**：震前 Sentinel-2 (2024-02-14) 未進入 RF 訓練 → 滿足獨立性，且延續 W9 的 ΔNDVI 工作流。

---

## SWCB KML Issue (重要說明)

作業提供之 SWCB 崩塌地 KML 下載連結（[Google Drive ID `17ka8y4N3IADSnJ1ymCJuzOfkutRzG-p8`](https://drive.google.com/file/d/17ka8y4N3IADSnJ1ymCJuzOfkutRzG-p8/view)）經實測下載到的檔案內容為 Week12 Student Lab 之 ipynb（檔頭 `{"cells":[`），**而非 SWCB 崩塌多邊形**。詳見 `data/20240802新生崩塌地.kml` 的內容檢視。為保留 Task 3B 之獨立驗證流程，採「強化版 ΔNDVI 差分」作為替代外部參考。一旦取得正確 SWCB KML，程式會自動偵測並切換使用真實 SWCB 模式（已預留檢測邏輯於 `aria_v8_run.py`）。

---

## ARIA Evolution

| 版本 | 核心問題 | 方法 | 輸出 |
|---|---|---|---|
| v5.0 (W8) | 哪裡有異常？ | 假彩色 + 目視 + 指標 | 異常區位 |
| v6.0 (W9) | 變了多少？可信嗎？ | ΔNDVI + Confusion Matrix | 變遷量化 |
| v7.0 (W10) | 雲下面發生什麼？ | 多源閾值 + SAR + 確信度 | 全天候判讀 |
| **v8.0 (W12)** | **每個像素是什麼？** | **K-means + RF + KMZ ROI + 外部驗證** | **完整土地覆蓋圖** |

---

## License & Acknowledgment

學術作業用途，不另設授權。Sentinel-2 影像 © Copernicus / ESA via [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com)。
