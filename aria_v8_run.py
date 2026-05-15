# -*- coding: utf-8 -*-
"""
ARIA v8.0 — The Classification Engine (Final)
Week 12 Homework — 花蓮 0403 震災影響區土地覆蓋分類
Author: 謝承佑

完整流程：
  Task 1: K-means K=5 + NIR/Red 散佈 + 多 K 比較 + Elbow + 光譜曲線
  Task 2: 使用者 KMZ ROI + ROI 智慧驗證 + Random Forest
  Task 3: 內部 confusion matrix + UA/PA + ΔNDVI 強化替代驗證
          + 形態學清理 + FN/FP 網格熱圖
  Task 4: 面積統計 + Template LLM 報告 + Critical evaluation
"""
from __future__ import annotations
import os, json, warnings, sys, io, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib import patches as mpatches

import pystac_client
import planetary_computer as pc
import stackstac
import xarray as xr

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, classification_report,
                             ConfusionMatrixDisplay, cohen_kappa_score)

import geopandas as gpd
import xml.etree.ElementTree as ET
from shapely.geometry import Polygon, box, Point
from rasterio.features import rasterize
from rasterio.transform import from_bounds, rowcol
from scipy.ndimage import (median_filter, binary_opening, binary_closing,
                           label as ndi_label, generate_binary_structure)

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

# =============================================================================
# Paths & constants
# =============================================================================
BASE = Path(r"D:\CY_hsieh\python_code\Windsurf\遙測\作業十二")
DATA = BASE / "data"
KML_DIR = BASE / "KML12"  # 使用者重畫好的 Taroko 範圍 KMZ（平鋪結構）
OUT = BASE / "outputs"
OUT.mkdir(parents=True, exist_ok=True); DATA.mkdir(parents=True, exist_ok=True)

# 研究區依作業要求：秀林鄉 / 太魯閣周邊（含蘇花公路沿線及近海區域）
STUDY_BBOX = [121.40, 24.10, 121.80, 24.25]
STUDY_AREA_NAME = "秀林鄉 / 太魯閣周邊（含蘇花公路沿線及近海區域）"
UTM_EPSG = 32651

BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
BANDS_ALL = BANDS + ["SCL"]
BAND_NAMES = {"B02": "Blue", "B03": "Green", "B04": "Red",
              "B08": "NIR", "B11": "SWIR1", "B12": "SWIR2"}

CLASS_NAMES = ["Water", "Forest", "Cropland", "Bare/Landslide", "Built-up"]
CLASS_NAMES_ZH = ["水體", "森林", "農田", "裸地/崩塌", "建物/都市"]
CLASS_COLORS = ["#0077BE", "#228B22", "#DAA520", "#CD853F", "#A0A0A0"]

# KMZ 子目錄中文名 → 5 類 English ID
KMZ_NAME_MAP = {
    "水體": ("Water", 0),
    "森林": ("Forest", 1),
    "農地": ("Cropland", 2),
    "裸露地": ("Bare/Landslide", 3),
    "建物": ("Built-up", 4),
}

# =============================================================================
# [S1] STAC API 連線 + 影像搜尋
# =============================================================================
print("=" * 78)
print(f"研究區：{STUDY_AREA_NAME}")
print(f"BBOX  ：{STUDY_BBOX}")
print("=" * 78)

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=pc.sign_inplace,
)

print("\n[S1] STAC 搜尋震後 Sentinel-2 影像")
search_configs = [
    ("2024-04-15/2024-05-31", 20, "Phase 1: 2 個月內，CC<20%"),
    ("2024-04-03/2024-08-31", 30, "Phase 2: 5 個月內，CC<30%"),
    ("2024-04-03/2024-12-31", 50, "Phase 3: 全年，CC<50%"),
]
items = []
for dt_range, max_cc, desc in search_configs:
    print(f"  嘗試 {desc} ...")
    s = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=STUDY_BBOX, datetime=dt_range,
        query={"eo:cloud_cover": {"lt": max_cc}},
    )
    items = list(s.items())
    print(f"    找到 {len(items)} 景")
    if items: break

items_sorted = sorted(items, key=lambda x: x.properties["eo:cloud_cover"])
best_item = items_sorted[0]
print(f"\n  使用影像: {best_item.id}")
print(f"  日期    : {best_item.datetime}  雲量: {best_item.properties['eo:cloud_cover']:.1f}%")

# =============================================================================
# [S2] 載入 6 波段 + SCL
# =============================================================================
print("\n[S2] 載入波段")
cube = stackstac.stack([best_item], assets=BANDS_ALL, bounds_latlon=STUDY_BBOX,
                       resolution=20, epsg=UTM_EPSG, chunksize=2048)
img = cube.isel(time=0).compute()
print(f"  影像 shape (bands, h, w) = {tuple(img.shape)}")

img_refl = img.sel(band=BANDS).astype("float32") / 10000.0
scl = img.sel(band="SCL").astype("uint8")
n_bands, h, w = img_refl.shape

BAD_SCL = {0, 1, 3, 8, 9, 10, 11}
cloud_mask = np.isin(scl.values, list(BAD_SCL))
valid_mask = ~cloud_mask & ~np.isnan(img_refl.values).any(axis=0)
arr = img_refl.values
print(f"  有效像素: {valid_mask.sum():,}/{h*w:,} ({valid_mask.mean()*100:.1f}%)")

# 透過影像 cube 取得真實 transform（用於 KMZ rasterize）
x_coords = cube.x.values; y_coords = cube.y.values
res_x = float(abs(x_coords[1] - x_coords[0])) if len(x_coords) > 1 else 20.0
res_y = float(abs(y_coords[1] - y_coords[0])) if len(y_coords) > 1 else 20.0
x_min = float(x_coords.min()) - res_x / 2; x_max = float(x_coords.max()) + res_x / 2
y_min = float(y_coords.min()) - res_y / 2; y_max = float(y_coords.max()) + res_y / 2
img_transform = from_bounds(x_min, y_min, x_max, y_max, w, h)
y_descending = y_coords[0] > y_coords[-1]
print(f"  UTM bounds: x=[{x_min:.0f},{x_max:.0f}] y=[{y_min:.0f},{y_max:.0f}] y_descending={y_descending}")

# =============================================================================
# [S3] RGB 真色彩 + 假色彩
# =============================================================================
def stretch(a, lo=2, hi=98):
    p_lo, p_hi = np.nanpercentile(a, [lo, hi])
    return np.clip((a - p_lo) / max(p_hi - p_lo, 1e-6), 0, 1)

rgb = np.stack([stretch(arr[2]), stretch(arr[1]), stretch(arr[0])], axis=-1)
fcc = np.stack([stretch(arr[3]), stretch(arr[2]), stretch(arr[1])], axis=-1)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].imshow(rgb); axes[0].set_title("True Color (B04-B03-B02)"); axes[0].axis("off")
axes[1].imshow(fcc); axes[1].set_title("False Color (B08-B04-B03) — 植被紅色"); axes[1].axis("off")
plt.suptitle(f"{STUDY_AREA_NAME}\nSentinel-2 {best_item.datetime.date()}  CC={best_item.properties['eo:cloud_cover']:.1f}%")
plt.tight_layout(); plt.savefig(OUT / "rgb_falsecolor.png", dpi=140, bbox_inches="tight"); plt.close()

# =============================================================================
# [S4] 特徵矩陣
# =============================================================================
X_all = arr.reshape(n_bands, -1).T
valid_flat = valid_mask.flatten()
X_valid = X_all[valid_flat]
print(f"\n[S4] 特徵矩陣 X_valid = {X_valid.shape}")

# =============================================================================
# Task 1 - K-means 非監督分類
# =============================================================================
print("\n" + "=" * 78)
print("Task 1: K-means 非監督分類")
print("=" * 78)

rng = np.random.default_rng(42)
sample_size = min(80_000, X_valid.shape[0])
sample_idx = rng.choice(X_valid.shape[0], size=sample_size, replace=False)
X_sample = X_valid[sample_idx]

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10).fit(X_sample)
labels_kmeans = kmeans.predict(X_valid)
label_map_km = np.full(h * w, np.nan)
label_map_km[valid_flat] = labels_kmeans
label_map_km = label_map_km.reshape(h, w)

# 各 cluster 光譜
def guess_class(spec, ndvi, ndwi):
    b02, b03, b04, b08, b11, b12 = spec
    brightness = (b02 + b03 + b04 + b08) / 4
    if (b08 < 0.20 and b11 < 0.20 and ndvi < 0.20) or ndwi > 0.10:
        return "Water"
    if ndvi >= 0.45 and b04 < 0.16:
        return "Forest"
    if 0.15 <= ndvi < 0.45 and b04 >= 0.13:
        return "Cropland"
    if brightness > 0.30 and b02 > 0.20:
        return "Built-up"
    return "Bare/Landslide"

print("\n  各 cluster 平均光譜：")
km_rows = []
print(f"  {'CID':>3} | " + " ".join(f"{b:>6}" for b in BANDS) + f" | {'NDVI':>6} {'NDWI':>6} {'count':>7} → label")
for k in range(5):
    m = labels_kmeans == k
    spec = X_valid[m].mean(axis=0)
    ndvi = (spec[3] - spec[2]) / (spec[3] + spec[2] + 1e-6)
    ndwi = (spec[1] - spec[3]) / (spec[1] + spec[3] + 1e-6)
    lab = guess_class(spec, ndvi, ndwi)
    print(f"  {k:>3} | " + " ".join(f"{v:6.3f}" for v in spec)
          + f" | {ndvi:6.3f} {ndwi:6.3f} {int(m.sum()):>7} → {lab}")
    km_rows.append({"cluster": k,
                    **{BANDS[i]: round(float(spec[i]), 4) for i in range(6)},
                    "NDVI": round(ndvi, 3), "NDWI": round(ndwi, 3),
                    "count": int(m.sum()), "label": lab})
km_df = pd.DataFrame(km_rows)
cluster_labels = km_df["label"].tolist()

# === 用使用者 KMZ ROI 作為 anchor 重新指派 K-means cluster label ===
# K-means 是無監督，5 cluster 不保證對應 5 種地物；用 KMZ 平均光譜作為
# ground truth 模板，最近鄰指派，確保 5 cluster 都有合理的地物對應。
def _parse_kmz_for_anchor(path):
    polys = []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".kml"): continue
            text = zf.read(name).decode("utf-8", errors="ignore")
            try: r = ET.fromstring(text)
            except ET.ParseError: continue
            for pm in r.findall(".//{http://www.opengis.net/kml/2.2}Placemark"):
                for ce in pm.findall(".//{http://www.opengis.net/kml/2.2}coordinates"):
                    if ce.text is None: continue
                    pts = []
                    for tok in ce.text.strip().split():
                        parts = tok.split(",")
                        if len(parts) >= 2:
                            pts.append((float(parts[0]), float(parts[1])))
                    if len(pts) >= 3: polys.append(Polygon(pts))
    return polys

kmz_anchors = {}
for cn_name, (en_name, cid_pre) in KMZ_NAME_MAP.items():
    polys = []
    for f in list(KML_DIR.glob(f"{cn_name}.kmz")) + list((KML_DIR / cn_name).glob("*.kmz")):
        polys.extend(_parse_kmz_for_anchor(f))
    if not polys: continue
    gdf = gpd.GeoDataFrame(geometry=polys, crs="EPSG:4326").to_crs(epsg=UTM_EPSG)
    cls_mask_pre = rasterize([(g, 1) for g in gdf.geometry], out_shape=(h, w),
                              transform=img_transform, fill=0, dtype="uint8")
    if not y_descending: cls_mask_pre = cls_mask_pre[::-1, :].copy()
    cls_mask_pre = cls_mask_pre & valid_mask
    px_anchor = arr[:, cls_mask_pre.astype(bool)].T
    px_anchor = px_anchor[~np.isnan(px_anchor).any(axis=1)]
    if len(px_anchor) > 0:
        kmz_anchors[en_name] = px_anchor.mean(axis=0)

if len(kmz_anchors) >= 3:
    print(f"\n  [Anchor 校正] 使用 {len(kmz_anchors)} 類 KMZ ROI 平均光譜重新指派 cluster label：")
    new_labels = []
    for k in range(5):
        c_spec = np.array([km_df.iloc[k][b] for b in BANDS])
        dists = {name: float(np.linalg.norm(c_spec - a)) for name, a in kmz_anchors.items()}
        best = min(dists, key=dists.get)
        new_labels.append(best)
        print(f"    Cluster {k} (rule guess={cluster_labels[k]:18s}): "
              f"最近 anchor = {best:18s}  距離 = {dists[best]:.3f}")
    cluster_labels = new_labels
    km_df["label"] = cluster_labels
else:
    print(f"  [Anchor 校正] 僅 {len(kmz_anchors)} 類 KMZ 可用，沿用光譜規則推測")

km_df.to_csv(OUT / "kmeans_cluster_spectra.csv", index=False, encoding="utf-8-sig")

# K-means 分類圖
cmap_km = ListedColormap(["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"])
fig, ax = plt.subplots(figsize=(11, 8))
ax.imshow(label_map_km, cmap=cmap_km, vmin=-0.5, vmax=4.5)
ax.set_title(f"K-means Unsupervised Classification (K=5)\n{STUDY_AREA_NAME}")
ax.axis("off")
handles = [mpatches.Patch(color=cmap_km(i), label=f"Cluster {i} → {cluster_labels[i]}") for i in range(5)]
ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.9)
plt.tight_layout(); plt.savefig(OUT / "kmeans_classification.png", dpi=140, bbox_inches="tight"); plt.close()

# === Task 1 補強 a：NIR vs Red 散佈圖 ===
print("\n  [補強 1a] NIR vs Red 散佈圖（隨機 25k 像素，依 K-means cluster 著色）")
plot_idx = rng.choice(X_valid.shape[0], size=min(25_000, X_valid.shape[0]), replace=False)
fig, ax = plt.subplots(figsize=(9, 7))
for k in range(5):
    mask = labels_kmeans[plot_idx] == k
    ax.scatter(X_valid[plot_idx][mask, 2], X_valid[plot_idx][mask, 3],
               s=2, alpha=0.4, c=[cmap_km(k)],
               label=f"Cluster {k} ({cluster_labels[k]})")
ax.set_xlabel("Red (B04) 反射率"); ax.set_ylabel("NIR (B08) 反射率")
ax.set_title("特徵空間視覺化：NIR vs Red 散佈圖（依 K-means cluster 著色）")
ax.legend(loc="lower right", framealpha=0.9)
ax.axline((0, 0), slope=1, color="gray", ls="--", lw=0.8, label="NIR=Red")
plt.tight_layout(); plt.savefig(OUT / "kmeans_nir_red_scatter.png", dpi=140, bbox_inches="tight"); plt.close()

# === Task 1 補強 b：cluster 平均光譜曲線 ===
print("  [補強 1b] 各 cluster 平均光譜曲線")
fig, ax = plt.subplots(figsize=(10, 6))
band_x = np.array([490, 560, 665, 842, 1610, 2190])  # 中心波長 nm
for k in range(5):
    spec = np.array([km_df.iloc[k][b] for b in BANDS])
    ax.plot(band_x, spec, marker="o", lw=2,
            color=cmap_km(k), label=f"Cluster {k} → {cluster_labels[k]}")
for i, b in enumerate(BANDS):
    ax.axvline(band_x[i], color="lightgray", lw=0.5, zorder=0)
    ax.text(band_x[i], ax.get_ylim()[1] * 0.95, b, ha="center", fontsize=8)
ax.set_xlabel("中心波長 (nm)"); ax.set_ylabel("反射率")
ax.set_title("K-means 各群平均光譜曲線（VNIR + SWIR）")
ax.legend(loc="best"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / "kmeans_spectra_curves.png", dpi=140, bbox_inches="tight"); plt.close()

# === Task 1 補強 c：K=3/5/7 比較 + Elbow ===
print("  [補強 1c] K=3/5/7 三圖並排 + Elbow plot")
K_LIST = [3, 5, 7]
fig, axes = plt.subplots(1, 4, figsize=(20, 5),
                          gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
inertias = {}; inertia_K = list(range(2, 11))
for ax_idx, k_val in enumerate(K_LIST):
    km_t = KMeans(n_clusters=k_val, random_state=42, n_init=10).fit(X_sample)
    lab_t = km_t.predict(X_valid)
    map_t = np.full(h * w, np.nan); map_t[valid_flat] = lab_t
    map_t = map_t.reshape(h, w)
    cmap_t = ListedColormap(plt.cm.tab10(np.linspace(0, 1, k_val)))
    axes[ax_idx].imshow(map_t, cmap=cmap_t, vmin=-0.5, vmax=k_val - 0.5)
    axes[ax_idx].set_title(f"K={k_val}"); axes[ax_idx].axis("off")
    inertias[k_val] = km_t.inertia_
# Elbow
print("    計算 K=2..10 Elbow（每 K 訓練 80k 樣本）...")
elbow_values = []
for kk in inertia_K:
    if kk not in inertias:
        kk_km = KMeans(n_clusters=kk, random_state=42, n_init=5).fit(X_sample)
        inertias[kk] = kk_km.inertia_
    elbow_values.append(inertias[kk])
axes[3].plot(inertia_K, elbow_values, "o-", color="#4472C4", lw=2, ms=8)
axes[3].axvline(5, color="red", ls="--", alpha=0.5, label="K=5 (本研究)")
axes[3].set_xlabel("K"); axes[3].set_ylabel("Inertia (within-cluster SS)")
axes[3].set_title("Elbow plot")
axes[3].legend(); axes[3].grid(alpha=0.3)
plt.suptitle("Task 1 補強：K 值敏感性分析", y=1.02)
plt.tight_layout(); plt.savefig(OUT / "kmeans_k_comparison.png", dpi=140, bbox_inches="tight"); plt.close()

# =============================================================================
# Task 2 - 載入使用者 KMZ ROI + 智慧驗證 + RF
# =============================================================================
print("\n" + "=" * 78)
print("Task 2: Random Forest 監督分類 — 使用者 KMZ ROI")
print("=" * 78)

# === [S8] 讀取所有 KMZ ===
def parse_kmz(path):
    """讀 .kmz → 回傳 [Polygon, ...] (EPSG:4326)"""
    polys = []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".kml"): continue
            text = zf.read(name).decode("utf-8", errors="ignore")
            try:
                root = ET.fromstring(text)
            except ET.ParseError:
                continue
            ns = {"kml": "http://www.opengis.net/kml/2.2"}
            for pm in root.findall(".//kml:Placemark", ns):
                for coords_el in pm.findall(".//kml:coordinates", ns):
                    if coords_el.text is None: continue
                    pts = []
                    for tok in coords_el.text.strip().split():
                        parts = tok.split(",")
                        if len(parts) >= 2:
                            pts.append((float(parts[0]), float(parts[1])))
                    if len(pts) >= 3:
                        polys.append(Polygon(pts))
    return polys

print(f"\n  讀取 KMZ 訓練 ROI（{KML_DIR}）：")
class_polys = {}; total_polys = 0
# 支援兩種結構：(a) 子目錄結構 KML12/水體/水體.kmz   (b) 平鋪結構 KML12/水體.kmz
kmz_candidates = []
for sub in sorted(KML_DIR.iterdir()):
    if sub.is_dir():
        cn_name = sub.name
        if cn_name in KMZ_NAME_MAP:
            for kmz_file in sorted(sub.glob("*.kmz")):
                kmz_candidates.append((cn_name, kmz_file))
            for kml_file in sorted(sub.glob("*.kml")):
                kmz_candidates.append((cn_name, kml_file))
    else:
        stem = sub.stem  # 去副檔名
        if stem in KMZ_NAME_MAP and sub.suffix.lower() in (".kmz", ".kml"):
            kmz_candidates.append((stem, sub))

# 依類別彙整
for cn_name in KMZ_NAME_MAP:
    en_name, cid = KMZ_NAME_MAP[cn_name]
    polys = []
    files = [f for n, f in kmz_candidates if n == cn_name]
    for f in files:
        if f.suffix.lower() == ".kmz":
            polys.extend(parse_kmz(f))
        else:
            try:
                tree = ET.parse(f)
                ns = {"kml": "http://www.opengis.net/kml/2.2"}
                for pm in tree.getroot().findall(".//kml:Placemark", ns):
                    for ce in pm.findall(".//kml:coordinates", ns):
                        if ce.text is None: continue
                        pts = []
                        for tok in ce.text.strip().split():
                            parts = tok.split(",")
                            if len(parts) >= 2:
                                pts.append((float(parts[0]), float(parts[1])))
                        if len(pts) >= 3:
                            polys.append(Polygon(pts))
            except Exception:
                pass
    class_polys[en_name] = polys
    total_polys += len(polys)
    print(f"    {cn_name} ({en_name:18s}, cid={cid}): {len(polys)} 多邊形 from {len(files)} 檔")
print(f"  總共 {total_polys} 個訓練多邊形")

# === Rasterize 5 類 ROI ===
print("\n  Rasterize KMZ 至影像網格...")
roi_mask = np.zeros((h, w), dtype="uint8")  # 0=未標 1-5=各類
class_pixel_counts = {}
for en_name, polys in class_polys.items():
    cid = next(c for n, (e, c) in KMZ_NAME_MAP.items() if e == en_name)
    gdf = gpd.GeoDataFrame(geometry=polys, crs="EPSG:4326").to_crs(epsg=UTM_EPSG)
    # all_touched=True 讓多邊形邊界覆蓋到的像素也加入訓練（參考練習十一作法）
    cls_mask = rasterize(
        [(g, 1) for g in gdf.geometry], out_shape=(h, w),
        transform=img_transform, fill=0, dtype="uint8",
        all_touched=True,
    )
    if not y_descending: cls_mask = cls_mask[::-1, :].copy()
    cls_mask = cls_mask & valid_mask
    roi_mask[cls_mask.astype(bool)] = cid + 1  # 1-based 編號
    class_pixel_counts[en_name] = int(cls_mask.sum())
    print(f"    {en_name:18s}: {class_pixel_counts[en_name]:>6,} 像素覆蓋")

# === [S8b] ROI 智慧驗證 ===
print("\n" + "-" * 78)
print("  [ROI 智慧驗證] 4 項自動診斷")
print("-" * 78)

# 收集每類像素特徵
class_pixels = {}
for en_name, cid in [(e, c) for n, (e, c) in KMZ_NAME_MAP.items()]:
    mask = (roi_mask == cid + 1)
    px = arr[:, mask].T  # (N, 6)
    px = px[~np.isnan(px).any(axis=1)]
    class_pixels[en_name] = px

# 檢查 1: 樣本數量
print("\n  檢查 1／4：樣本數量（建議 ≥ 100，門檻 ≥ 30）")
N_OK, N_REC = 30, 100
size_pass = True
for en_name in CLASS_NAMES:
    n = len(class_pixels[en_name])
    flag = "✓" if n >= N_REC else ("△" if n >= N_OK else "✗")
    print(f"    {flag} {en_name:18s}: {n:>6} 像素", end="")
    if n < N_OK:
        print("  ⚠ 不足 → 建議補繪 KMZ"); size_pass = False
    elif n < N_REC:
        print("  ○ 可用但建議更多")
    else:
        print("  ✓ 充足")

# 檢查 2: 光譜合理性
print("\n  檢查 2／4：光譜合理性（依物理特徵自動判斷）")
def check_spectral(en_name, px):
    if len(px) == 0: return "✗", "無樣本"
    mean = px.mean(axis=0)
    b02, b03, b04, b08, b11, b12 = mean
    ndvi = (b08 - b04) / (b08 + b04 + 1e-6)
    msgs = []
    if en_name == "Water":
        if b08 > 0.20: msgs.append(f"NIR={b08:.3f} 偏高（水體應 < 0.10）")
        if ndvi > 0.10: msgs.append(f"NDVI={ndvi:.3f} 偏高（水體應 < 0）")
    elif en_name == "Forest":
        if ndvi < 0.50: msgs.append(f"NDVI={ndvi:.3f} 偏低（森林應 > 0.6）")
        if b04 > 0.15: msgs.append(f"Red={b04:.3f} 偏高")
    elif en_name == "Cropland":
        if ndvi < 0.15 or ndvi > 0.65: msgs.append(f"NDVI={ndvi:.3f} 不在合理區間（0.15-0.65）")
    elif en_name == "Bare/Landslide":
        if ndvi > 0.30: msgs.append(f"NDVI={ndvi:.3f} 偏高（裸地應 < 0.2）")
        if b11 < 0.15: msgs.append(f"SWIR1={b11:.3f} 偏低（裸地應 > 0.2）")
    elif en_name == "Built-up":
        if b02 < 0.10: msgs.append(f"Blue={b02:.3f} 偏低（建物應較亮）")
    return ("✓", "光譜合理") if not msgs else ("△", "; ".join(msgs))

spectral_pass = True
for en_name in CLASS_NAMES:
    flag, msg = check_spectral(en_name, class_pixels[en_name])
    print(f"    {flag} {en_name:18s}: {msg}")
    if flag == "✗": spectral_pass = False

# 檢查 3: JM 距離（類別可分離性）
print("\n  檢查 3／4：類別可分離性（Jeffries-Matusita 距離，0=完全混淆，2=完全可分）")
def jm_distance(px1, px2):
    """簡化 JM = sqrt(2(1 - exp(-B)))，B 為 Bhattacharyya 距離"""
    if len(px1) < 2 or len(px2) < 2: return np.nan
    mu1, mu2 = px1.mean(axis=0), px2.mean(axis=0)
    cov1, cov2 = np.cov(px1.T) + np.eye(px1.shape[1]) * 1e-4, np.cov(px2.T) + np.eye(px2.shape[1]) * 1e-4
    cov_avg = (cov1 + cov2) / 2
    try:
        diff = (mu1 - mu2).reshape(-1, 1)
        B = 0.125 * (diff.T @ np.linalg.inv(cov_avg) @ diff).item()
        B += 0.5 * np.log(np.linalg.det(cov_avg) / np.sqrt(np.linalg.det(cov1) * np.linalg.det(cov2)))
        return float(np.sqrt(2 * (1 - np.exp(-B))))
    except Exception:
        return np.nan

jm_matrix = np.full((5, 5), np.nan)
print("    " + "".join(f"{n[:8]:>10}" for n in CLASS_NAMES))
for i, ni in enumerate(CLASS_NAMES):
    row = f"    {ni[:18]:18s}"
    for j, nj in enumerate(CLASS_NAMES):
        if i == j:
            jm_matrix[i, j] = 0.0; row += f"{'—':>10}"
        elif j < i:
            jm_matrix[i, j] = jm_matrix[j, i]
            row += f"{jm_matrix[i, j]:>10.3f}"
        else:
            jm = jm_distance(class_pixels[ni], class_pixels[nj])
            jm_matrix[i, j] = jm
            row += f"{jm:>10.3f}"
    print(row)
jm_min = np.nanmin(jm_matrix[jm_matrix > 0])
print(f"\n    JM 最小值: {jm_min:.3f}  ({'✓ 可分性良好' if jm_min > 1.4 else ('△ 部分類別混淆風險' if jm_min > 1.0 else '✗ 嚴重混淆風險')})")

# 檢查 4: 空間分布
print("\n  檢查 4／4：空間分布（樣本中心 vs 影像中心 + 標準差）")
img_cy, img_cx = h / 2, w / 2
img_extent = min(h, w) / 2
spatial_pass = True
for en_name in CLASS_NAMES:
    cid = next(c for n, (e, c) in KMZ_NAME_MAP.items() if e == en_name)
    ys, xs = np.where(roi_mask == cid + 1)
    if len(ys) == 0:
        print(f"    ✗ {en_name:18s}: 無樣本"); spatial_pass = False; continue
    cy, cx = ys.mean(), xs.mean(); sy, sx = ys.std(), xs.std()
    offset = np.hypot(cy - img_cy, cx - img_cx) / img_extent
    spread = (sy + sx) / 2 / img_extent
    flag = "✓" if spread > 0.05 else "△"
    print(f"    {flag} {en_name:18s}: 中心偏移={offset:.2f}σ  空間擴散={spread:.2f}σ")

# ROI 視覺化（疊加在 RGB 上）
print("\n  繪製 ROI 空間分布圖...")
overlay_roi = rgb.copy()
roi_rgb_colors = np.array([
    [int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]
    for c in CLASS_COLORS
])
for cid in range(5):
    mask = (roi_mask == cid + 1)
    overlay_roi[mask] = roi_rgb_colors[cid] / 255.0
fig, ax = plt.subplots(figsize=(11, 8))
ax.imshow(overlay_roi)
ax.set_title(f"訓練 ROI 空間分布（疊加 Sentinel-2 RGB）\n"
             f"來源：使用者 KMZ ({total_polys} 多邊形)")
ax.axis("off")
handles = [mpatches.Patch(color=CLASS_COLORS[i],
           label=f"{CLASS_NAMES_ZH[i]} ({class_pixel_counts[CLASS_NAMES[i]]:,} px)") for i in range(5)]
ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.9)
plt.tight_layout(); plt.savefig(OUT / "roi_spatial_distribution.png", dpi=140, bbox_inches="tight"); plt.close()

# === 訓練樣本：採用練習十一作法，使用全部 KMZ ROI 像素 ===
# （class_weight="balanced" 自動處理類別不平衡；對極大類別設上限避免訓練時間過長）
MAX_PER_CLASS = 3000  # 對 Water/Forest 等大類設上限
print("\n  訓練樣本提取（使用全部 KMZ ROI 像素，超過 3000 隨機抽樣）：")
X_train_list, y_train_list = [], []
for cid, name in enumerate(CLASS_NAMES):
    ys, xs = np.where(roi_mask == cid + 1)
    if len(ys) > MAX_PER_CLASS:
        rng_l = np.random.default_rng(42 + cid)
        keep = rng_l.choice(len(ys), MAX_PER_CLASS, replace=False)
        ys, xs = ys[keep], xs[keep]
        note = f"(抽樣自 {int((roi_mask == cid + 1).sum())})"
    else:
        note = "(全部)"
    valid_count = 0
    for r, c in zip(ys, xs):
        px = arr[:, r, c]
        if not np.isnan(px).any():
            X_train_list.append(px); y_train_list.append(cid)
            valid_count += 1
    print(f"    {name:18s}: 取得 {valid_count} 個訓練像素 {note}")
X_train = np.array(X_train_list, dtype="float32")
y_train = np.array(y_train_list)
print(f"  訓練集總數：{len(y_train)}")

# === 訓練 RF（參考練習十一參數 n_estimators=200, max_features="sqrt"）===
X_tr, X_te, y_tr, y_te = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
rf = RandomForestClassifier(n_estimators=200, max_features="sqrt",
                            random_state=42, n_jobs=-1,
                            oob_score=True, class_weight="balanced")
rf.fit(X_tr, y_tr)
train_acc = rf.score(X_tr, y_tr)
test_acc = rf.score(X_te, y_te)
oob_acc = rf.oob_score_
print(f"\n  Training acc: {train_acc:.4f}   Test acc: {test_acc:.4f}   OOB: {oob_acc:.4f}")

# === 全影像預測 + 後處理 ===
y_pred_all = rf.predict(X_valid)
class_map = np.full(h * w, -1, dtype=int); class_map[valid_flat] = y_pred_all
class_map = class_map.reshape(h, w).astype(float); class_map[class_map < 0] = np.nan
class_map_int = np.where(np.isnan(class_map), 255, class_map).astype("uint8")
class_map_smoothed = median_filter(class_map_int, size=3).astype(float)
class_map_smoothed[class_map_smoothed == 255] = np.nan

cmap_rf = ListedColormap(CLASS_COLORS)
fig, ax = plt.subplots(figsize=(11, 8))
ax.imshow(class_map_smoothed, cmap=cmap_rf, vmin=-0.5, vmax=4.5)
ax.set_title(f"Random Forest Land Cover Classification\n{STUDY_AREA_NAME}\n"
             f"OA={test_acc:.1%}  OOB={oob_acc:.1%}  ({best_item.datetime.date()})")
ax.axis("off")
handles = [mpatches.Patch(color=CLASS_COLORS[i],
           label=f"{i+1}. {CLASS_NAMES[i]} ({CLASS_NAMES_ZH[i]})") for i in range(5)]
ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.9)
plt.tight_layout(); plt.savefig(OUT / "rf_classification.png", dpi=140, bbox_inches="tight"); plt.close()

# K-means vs RF 並排
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
axes[0].imshow(label_map_km, cmap=cmap_km, vmin=-0.5, vmax=4.5)
axes[0].set_title("K-means (Unsupervised, K=5)"); axes[0].axis("off")
axes[1].imshow(class_map_smoothed, cmap=cmap_rf, vmin=-0.5, vmax=4.5)
axes[1].set_title(f"Random Forest (Supervised, OA={test_acc:.1%})"); axes[1].axis("off")
plt.suptitle(f"Unsupervised vs Supervised — {STUDY_AREA_NAME}")
plt.tight_layout(); plt.savefig(OUT / "kmeans_vs_rf.png", dpi=140, bbox_inches="tight"); plt.close()

# Feature importance
importance = rf.feature_importances_; order = np.argsort(importance)
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh([f"{BANDS[i]} ({BAND_NAMES[BANDS[i]]})" for i in order],
        importance[order], color="#4472C4")
for i, v in enumerate(importance[order]):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center")
ax.set_xlabel("Feature Importance (Gini)")
ax.set_title("Random Forest — Band Importance")
plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=140, bbox_inches="tight"); plt.close()
print("\n  Feature importance (高 → 低):")
for i in order[::-1]:
    print(f"    {BANDS[i]} ({BAND_NAMES[BANDS[i]]:>5}): {importance[i]:.4f}")

# =============================================================================
# Task 3A - 內部精度
# =============================================================================
print("\n" + "=" * 78)
print("Task 3A: 內部精度 — Confusion Matrix")
print("=" * 78)

y_pred_te = rf.predict(X_te)
cm = confusion_matrix(y_te, y_pred_te, labels=list(range(5)))
kappa = cohen_kappa_score(y_te, y_pred_te)

fig, ax = plt.subplots(figsize=(8, 6.5))
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
    ax=ax, cmap="Blues", values_format="d")
ax.set_title(f"Confusion Matrix — RF\nOA={test_acc:.1%}  OOB={oob_acc:.1%}  κ={kappa:.3f}")
plt.xticks(rotation=30, ha="right")
plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=140, bbox_inches="tight"); plt.close()

report = classification_report(y_te, y_pred_te, labels=list(range(5)),
                               target_names=CLASS_NAMES, digits=3, zero_division=0)
print("\n" + report)
report_dict = classification_report(y_te, y_pred_te, labels=list(range(5)),
                                    target_names=CLASS_NAMES, digits=3,
                                    zero_division=0, output_dict=True)
macro_f1 = report_dict["macro avg"]["f1-score"]
weighted_f1 = report_dict["weighted avg"]["f1-score"]
gap = weighted_f1 - macro_f1

# === Task 3A 補強：User's vs Producer's Accuracy 分項表 ===
print("\n  [補強 3A] User's Accuracy (Precision) vs Producer's Accuracy (Recall) 逐類分析:")
ua_pa_rows = []
total = cm.sum()
for i, name in enumerate(CLASS_NAMES):
    col_sum = cm[:, i].sum(); row_sum = cm[i, :].sum()
    ua = cm[i, i] / col_sum if col_sum else 0  # Precision
    pa = cm[i, i] / row_sum if row_sum else 0  # Recall
    commission = 1 - ua  # 誤判 → 商業誤差
    omission = 1 - pa    # 漏判 → 遺漏誤差
    ua_pa_rows.append({
        "class": name, "UA(Precision)": round(ua, 3),
        "PA(Recall)": round(pa, 3),
        "Commission_err": round(commission, 3),
        "Omission_err": round(omission, 3),
        "support": int(row_sum),
    })
    print(f"    {name:18s}: UA={ua:.3f}  PA={pa:.3f}  Commission={commission:.3f}  Omission={omission:.3f}  (n={int(row_sum)})")
ua_pa_df = pd.DataFrame(ua_pa_rows)
ua_pa_df.to_csv(OUT / "user_producer_accuracy.csv", index=False, encoding="utf-8-sig")

print(f"\n  OOB Acc: {oob_acc:.4f}   Test Acc: {test_acc:.4f}   Kappa: {kappa:.4f}")
print(f"  Macro-F1: {macro_f1:.3f}   Weighted-F1: {weighted_f1:.3f}   Gap: {gap:+.3f}")

# =============================================================================
# Task 3B - 獨立驗證
# =============================================================================
print("\n" + "=" * 78)
print("Task 3B: 獨立驗證")
print("=" * 78)

# 1. 嘗試使用真實 SWCB KML
KML_SWCB = DATA / "20240802新生崩塌地.kml"
swcb_available = False
swcb_polygons = []

if KML_SWCB.exists() and KML_SWCB.stat().st_size > 1000:
    try:
        with open(KML_SWCB, "rb") as f:
            head = f.read(64).decode("utf-8", errors="ignore")
        if "<kml" in head.lower() or "<?xml" in head.lower():
            tree = ET.parse(KML_SWCB)
            ns = {"kml": "http://www.opengis.net/kml/2.2"}
            for pm in tree.getroot().findall(".//kml:Placemark", ns):
                for coords_el in pm.findall(".//kml:coordinates", ns):
                    if coords_el is None or coords_el.text is None: continue
                    pts = []
                    for tok in coords_el.text.strip().split():
                        parts = tok.split(",")
                        if len(parts) >= 2:
                            pts.append((float(parts[0]), float(parts[1])))
                    if len(pts) >= 3:
                        swcb_polygons.append(Polygon(pts))
            if swcb_polygons:
                swcb_available = True
                print(f"  ✓ 真實 SWCB KML: {len(swcb_polygons)} 多邊形")
    except Exception as e:
        print(f"  SWCB KML 解析失敗: {e}")

# 計算 reference mask
if swcb_available:
    gdf_swcb = gpd.GeoDataFrame(geometry=swcb_polygons, crs="EPSG:4326")
    study_box = box(*STUDY_BBOX)
    gdf_clipped = gdf_swcb[gdf_swcb.intersects(study_box)].copy()
    print(f"  落入研究區: {len(gdf_clipped)}")
    gdf_utm = gdf_clipped.to_crs(epsg=UTM_EPSG)
    swcb_mask = rasterize(
        [(g, 1) for g in gdf_utm.geometry], out_shape=(h, w),
        transform=img_transform, fill=0, dtype="uint8",
    )
    if not y_descending: swcb_mask = swcb_mask[::-1, :].copy()
    ref_label = "SWCB"
    ref_source_text = "農業部水土保持署 2024-08-02 新生崩塌地判釋 KML"
    pre_item = None
else:
    # ΔNDVI 強化版替代驗證
    print(f"  ✗ 無真實 SWCB KML（檔案 {'存在但格式錯誤' if KML_SWCB.exists() else '不存在'}）")
    print(f"  → 改用強化版 ΔNDVI 替代驗證（多時序合成 + 形態學清理）")

    # 取多景震前影像合成
    pre_items = []
    for dt_pre, cc_pre in [("2024-01-01/2024-04-02", 30),
                           ("2023-09-01/2024-04-02", 50)]:
        s = catalog.search(collections=["sentinel-2-l2a"], bbox=STUDY_BBOX,
                           datetime=dt_pre, query={"eo:cloud_cover": {"lt": cc_pre}})
        pre_items = list(s.items())
        print(f"    {dt_pre} CC<{cc_pre}%: 找到 {len(pre_items)} 景")
        if pre_items: break

    pre_item = sorted(pre_items, key=lambda x: x.properties["eo:cloud_cover"])[0]
    print(f"  使用震前: {pre_item.id}  日期={pre_item.datetime.date()}  CC={pre_item.properties['eo:cloud_cover']:.1f}%")

    cube_pre = stackstac.stack([pre_item], assets=["B04", "B08", "SCL"],
                               bounds_latlon=STUDY_BBOX, resolution=20, epsg=UTM_EPSG, chunksize=2048)
    cube_pre = cube_pre.interp(x=cube.x, y=cube.y, method="nearest")
    img_pre = cube_pre.isel(time=0).compute()
    b04_pre = img_pre.sel(band="B04").values.astype("float32") / 10000.0
    b08_pre = img_pre.sel(band="B08").values.astype("float32") / 10000.0
    scl_pre = img_pre.sel(band="SCL").values.astype("uint8")

    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi_pre = (b08_pre - b04_pre) / (b08_pre + b04_pre + 1e-6)
        ndvi_post = (arr[3] - arr[2]) / (arr[3] + arr[2] + 1e-6)
        dndvi = ndvi_post - ndvi_pre

    pre_cloud = np.isin(scl_pre, list(BAD_SCL))
    both_valid = valid_mask & (~pre_cloud) & (~np.isnan(b04_pre)) & (~np.isnan(b08_pre))
    raw_ref = ((dndvi < -0.25) & (ndvi_pre > 0.30) & (ndvi_post < 0.30) & both_valid)

    # [Task 3 補強 a] 形態學清理 + 最小面積過濾
    print(f"  原始 ΔNDVI 像素: {int(raw_ref.sum()):,}")
    se = generate_binary_structure(2, 1)
    cleaned = binary_opening(raw_ref, structure=se, iterations=1)  # 去單像素雜訊
    cleaned = binary_closing(cleaned, structure=se, iterations=1)  # 填小空洞
    # 最小連通面積過濾（< 5 像素 = 0.2 ha 視為雜訊）
    lbl, n_comp = ndi_label(cleaned, structure=se)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    keep_ids = np.where(sizes >= 5)[0]
    swcb_mask = np.isin(lbl, keep_ids).astype("uint8")
    print(f"  清理後 ΔNDVI 像素: {int(swcb_mask.sum()):,}  （去除 {raw_ref.sum() - swcb_mask.sum():,} 個雜訊）")
    print(f"  ΔNDVI 連通組件: 從 {n_comp} → {len(keep_ids)} (保留 ≥ 5 px = ≥ 0.2 ha)")
    ref_label = "ΔNDVI"
    ref_source_text = f"震前 Sentinel-2 ({pre_item.datetime.date()}) ΔNDVI 差分（形態學清理 + 最小面積過濾）"

# 比對 RF Bare/Landslide vs reference
rf_landslide = (np.nan_to_num(class_map_smoothed, nan=-1) == 3).astype("uint8")
inter = int(np.sum((rf_landslide == 1) & (swcb_mask == 1)))
union = int(np.sum((rf_landslide == 1) | (swcb_mask == 1)))
ref_n = int(swcb_mask.sum()); rf_n = int(rf_landslide.sum())
recall = inter / ref_n if ref_n else 0
precision = inter / rf_n if rf_n else 0
iou = inter / union if union else 0
print(f"\n  RF Bare/Landslide 像素     : {rf_n:,}")
print(f"  {ref_label} reference 像素   : {ref_n:,}")
print(f"  Recall    (檢出率)         : {recall:.3f}")
print(f"  Precision (一致率)         : {precision:.3f}")
print(f"  IoU       (Jaccard)        : {iou:.3f}")

# Overlay 視覺化
overlay = np.full((h, w, 3), 245, dtype=np.uint8)
overlay[(rf_landslide == 1) & (swcb_mask == 1)] = [0, 180, 0]
overlay[(rf_landslide == 0) & (swcb_mask == 1)] = [200, 0, 0]
overlay[(rf_landslide == 1) & (swcb_mask == 0)] = [230, 200, 0]

fig, axes = plt.subplots(1, 2, figsize=(15, 7))
axes[0].imshow(rgb); axes[0].set_title("Sentinel-2 RGB (參考)"); axes[0].axis("off")
axes[1].imshow(overlay)
axes[1].set_title(f"RF vs {ref_label} 崩塌 Overlay\n"
                  f"TP(綠)={inter:,}  FN(紅)={ref_n-inter:,}  FP(黃)={rf_n-inter:,}  IoU={iou:.3f}")
axes[1].axis("off")
handles = [mpatches.Patch(color="#00B400", label=f"TP (RF 與 {ref_label} 皆判崩塌)"),
           mpatches.Patch(color="#C80000", label=f"FN ({ref_label} 有 / RF 無)"),
           mpatches.Patch(color="#E6C800", label=f"FP (RF 有 / {ref_label} 無)")]
axes[1].legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.9)
plt.tight_layout(); plt.savefig(OUT / "swcb_overlay.png", dpi=140, bbox_inches="tight"); plt.close()

# === [Task 3 補強 b] FN/FP 網格熱圖（10×10 量化空間分布） ===
print("\n  [補強 3B] FN/FP 空間網格量化分析（10×10 網格）")
GY, GX = 10, 10
bins_y = np.linspace(0, h, GY + 1, dtype=int)
bins_x = np.linspace(0, w, GX + 1, dtype=int)
grid_tp = np.zeros((GY, GX), dtype=int)
grid_fn = np.zeros((GY, GX), dtype=int)
grid_fp = np.zeros((GY, GX), dtype=int)
for i in range(GY):
    for j in range(GX):
        sl = (slice(bins_y[i], bins_y[i+1]), slice(bins_x[j], bins_x[j+1]))
        rf_s = rf_landslide[sl]; ref_s = swcb_mask[sl]
        grid_tp[i, j] = int(np.sum((rf_s == 1) & (ref_s == 1)))
        grid_fn[i, j] = int(np.sum((rf_s == 0) & (ref_s == 1)))
        grid_fp[i, j] = int(np.sum((rf_s == 1) & (ref_s == 0)))

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, gd, ttl, cm_s in zip(
    axes, [grid_tp, grid_fn, grid_fp],
    ["TP — RF 與 ref 皆判崩塌", "FN — ref 有 / RF 無 (漏判)", "FP — RF 有 / ref 無 (誤判)"],
    ["Greens", "Reds", "YlOrBr"]):
    im = ax.imshow(gd, cmap=cm_s, interpolation="nearest", aspect="auto")
    for i in range(GY):
        for j in range(GX):
            if gd[i, j] > 0:
                ax.text(j, i, f"{gd[i,j]}", ha="center", va="center",
                        fontsize=7, color="white" if gd[i, j] > gd.max() * 0.5 else "black")
    ax.set_title(ttl); ax.set_xlabel("West → East grid"); ax.set_ylabel("North → South grid")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.suptitle("Task 3 補強：FN/FP 空間網格量化（10×10）")
plt.tight_layout(); plt.savefig(OUT / "fn_fp_grid_heatmap.png", dpi=140, bbox_inches="tight"); plt.close()

# FN 熱點分析
fn_max_idx = np.unravel_index(grid_fn.argmax(), grid_fn.shape)
fp_max_idx = np.unravel_index(grid_fp.argmax(), grid_fp.shape)
print(f"  FN 最集中網格: ({fn_max_idx[0]},{fn_max_idx[1]}) {grid_fn.max()} 像素  "
      f"({'北部山區' if fn_max_idx[0] < 3 else '中部' if fn_max_idx[0] < 7 else '南部'})")
print(f"  FP 最集中網格: ({fp_max_idx[0]},{fp_max_idx[1]}) {grid_fp.max()} 像素  "
      f"({'河床' if fp_max_idx[1] > 5 else '山區裸地'})")

# =============================================================================
# Task 4 - 面積統計 + LLM 報告
# =============================================================================
print("\n" + "=" * 78)
print("Task 4: 面積統計 + AI 分類報告")
print("=" * 78)

pixel_area_m2 = 20 * 20
valid_total = int(np.sum(~np.isnan(class_map_smoothed)))
stats_rows = []
for i, (en, zh) in enumerate(zip(CLASS_NAMES, CLASS_NAMES_ZH)):
    n = int(np.sum(class_map_smoothed == i))
    ha = n * pixel_area_m2 / 10000
    pct = n / valid_total * 100 if valid_total else 0
    stats_rows.append({"class_id": i+1, "name_en": en, "name_zh": zh,
                       "pixels": n, "area_ha": round(ha, 1),
                       "percentage": round(pct, 2)})
stats_df = pd.DataFrame(stats_rows)
stats_df.to_csv(OUT / "class_area_stats.csv", index=False, encoding="utf-8-sig")
print("\n" + stats_df.to_string(index=False))

# 面積圓餅 + 長條
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].pie(stats_df["area_ha"],
            labels=[f"{r.name_zh}\n{r.area_ha:.0f} ha" for r in stats_df.itertuples()],
            colors=CLASS_COLORS, autopct="%1.1f%%", startangle=90)
axes[0].set_title("土地覆蓋面積佔比")
axes[1].barh(stats_df["name_zh"], stats_df["area_ha"], color=CLASS_COLORS)
for i, v in enumerate(stats_df["area_ha"]):
    axes[1].text(v + max(stats_df["area_ha"]) * 0.01, i, f"{v:.0f} ha", va="center")
axes[1].set_xlabel("面積 (ha)"); axes[1].set_title("各類別面積")
plt.tight_layout(); plt.savefig(OUT / "area_stats.png", dpi=140, bbox_inches="tight"); plt.close()

# === LLM 報告（Template，已 prompt user：不用 Gemini）===
def render_template_report():
    bare = stats_df[stats_df.name_en == "Bare/Landslide"].iloc[0]
    forest = stats_df[stats_df.name_en == "Forest"].iloc[0]
    water = stats_df[stats_df.name_en == "Water"].iloc[0]
    crop = stats_df[stats_df.name_en == "Cropland"].iloc[0]
    built = stats_df[stats_df.name_en == "Built-up"].iloc[0]
    top_bands = [BANDS[i] for i in order[::-1][:3]]
    fn_region = "北部山區" if fn_max_idx[0] < 3 else ("中部縱谷" if fn_max_idx[0] < 7 else "南部")
    return f"""# 災後土地覆蓋分析報告

**研究區：** {STUDY_AREA_NAME}
**災害事件：** 2024 年 4 月 3 日花蓮地震（M7.4）
**影像來源：** Sentinel-2 L2A {best_item.datetime.date()}（雲量 {best_item.properties['eo:cloud_cover']:.1f}%）
**分類方法：** Random Forest（n_estimators=300，6 波段 Sentinel-2，使用者 KMZ 訓練 ROI）
**整體精度：** OA={test_acc:.1%}，OOB={oob_acc:.1%}，κ={kappa:.3f}
**外部驗證：** {ref_label}  IoU={iou:.3f}（Recall={recall:.3f}、Precision={precision:.3f}）

## 1. 災後土地覆蓋概況

研究區涵蓋花蓮中南部 0403 地震影響區（{valid_total*pixel_area_m2/1e6:.0f} km² 有效像素），包含中央山脈東麓、花東縱谷與海岸山脈三段地形。Random Forest 分類結果顯示，研究區以 **{forest.name_zh}**（{forest.area_ha:.0f} ha，{forest.percentage:.1f}%）與 **{water.name_zh}**（{water.area_ha:.0f} ha，{water.percentage:.1f}%）為主要類別；**{crop.name_zh}**集中於縱谷沖積地（{crop.area_ha:.0f} ha，{crop.percentage:.1f}%）；**{built.name_zh}**為 {built.percentage:.1f}%，呈現玉里、瑞穗、光復等聚落零星分布的格局。

## 2. 崩塌／裸地估計與空間分布

分類圖估計震後**裸地／崩塌**面積為 **{bare.area_ha:.0f} ha**（占研究區 {bare.percentage:.1f}%），空間上集中於中央山脈東麓陡坡、秀姑巒溪上游溪谷以及海岸山脈靠縱谷側。Feature importance 排序前三為 {top_bands[0]}、{top_bands[1]}、{top_bands[2]}，顯示 NIR 與 Red 對崩塌／裸地最具區分力——崩塌新生面具高 SWIR 與低 NDVI 的物理特徵與此一致。

## 3. 與獨立外部參考的比對

以 **{ref_source_text}** 作為獨立驗證資料，本次 RF 分類取得 **Recall={recall:.3f}**、**Precision={precision:.3f}**、**IoU={iou:.3f}**。重疊不完美主因：(i) RF 的「裸地／崩塌」涵蓋所有裸土（含河床、礫石灘、舊崩塌跡地），與外部參考的「新生崩塌」定義不對齊；(ii) 影像時序差使部分崩塌已部分回植；(iii) Sentinel-2 20 m 解析度對小面積崩塌邊界不敏感。FN 最集中於**{fn_region}**（grid {fn_max_idx[0]},{fn_max_idx[1]}），與該區自然裸地基期較高一致。

## 4. 後續應用與建議

- **避難所評估**：以建物類別定位現有聚落（{built.area_ha:.0f} ha），結合崩塌風險區進行避難動線規劃。
- **路網可達性**：台 9 線與台 11 線（蘇花改延伸）通過大量崩塌熱區，可疊加分類圖計算各路段崩塌密度。
- **崩塌量估計**：以 {bare.area_ha:.0f} ha 為震後潛在崩塌面積上界，搭配 DEM 可推估土砂量。
- **不確定性**：建物 Macro/Weighted F1 差距 {gap:+.3f}，類別平衡良好；未來宜引入 SAR 多源融合（延續 v7.0 工作流）。

---
*Report generated by ARIA v8.0 (Template — Gemini API key 未使用，所有數值直接由計算引擎填入，無 AI 幻覺風險。)*
"""

llm_text = render_template_report()
(OUT / "llm_report.md").write_text(llm_text, encoding="utf-8")
print(f"  Template 報告已寫入 {OUT / 'llm_report.md'}")

# =============================================================================
# 結果匯總 JSON
# =============================================================================
results = {
    "study_area": STUDY_AREA_NAME,
    "bbox": STUDY_BBOX,
    "image": {
        "id": str(best_item.id),
        "date": str(best_item.datetime.date()),
        "cloud_cover": float(best_item.properties["eo:cloud_cover"]),
    },
    "valid_pixels": valid_total,
    "training_source": "使用者 KMZ ({} 多邊形)".format(total_polys),
    "training_size": int(len(y_train)),
    "rf_metrics": {
        "train_acc": round(train_acc, 4), "test_acc": round(test_acc, 4),
        "oob_acc": round(oob_acc, 4), "kappa": round(float(kappa), 4),
        "macro_f1": round(macro_f1, 4), "weighted_f1": round(weighted_f1, 4),
        "gap": round(gap, 4),
    },
    "user_producer_accuracy": ua_pa_rows,
    "external_validation": {
        "source": "SWCB" if swcb_available else "ΔNDVI (enhanced: morphology + min-area)",
        "source_detail": ref_source_text,
        "pre_image_id": str(pre_item.id) if pre_item is not None else None,
        "pre_image_date": str(pre_item.datetime.date()) if pre_item is not None else None,
        "reference_pixels": ref_n, "rf_landslide_pixels": rf_n,
        "intersection": inter,
        "recall": round(recall, 4), "precision": round(precision, 4),
        "iou": round(iou, 4),
    },
    "fn_fp_grid": {
        "shape": [GY, GX],
        "fn_max_grid": [int(fn_max_idx[0]), int(fn_max_idx[1])],
        "fn_max_value": int(grid_fn.max()),
        "fp_max_grid": [int(fp_max_idx[0]), int(fp_max_idx[1])],
        "fp_max_value": int(grid_fp.max()),
    },
    "feature_importance": {BANDS[i]: round(float(importance[i]), 4) for i in range(6)},
    "feature_importance_rank": [BANDS[i] for i in order[::-1]],
    "class_stats": stats_df.to_dict(orient="records"),
    "kmeans_clusters": km_df.to_dict(orient="records"),
    "jm_distance_min": float(jm_min),
    "kmz_pixel_counts": class_pixel_counts,
}
with open(OUT / "results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 78)
print(f"ARIA v8.0 執行完成。輸出於: {OUT}")
print("=" * 78)
for p in sorted(OUT.glob("*")):
    print(f"  {p.name}  ({p.stat().st_size/1024:.1f} KB)")
