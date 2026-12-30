import os
import numpy as np
import rasterio
from rasterio.features import rasterize
import geopandas as gpd
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = r"C:\Users\srivalli sana\Downloads\organic_filed_week2"
ORTHO_PATH = os.path.join(BASE_DIR, "odm_orthophoto", "odm_orthophoto.tif")
ROI_PATH = os.path.join(BASE_DIR, "roi_train.shp")
OUT_CLASSIFIED = os.path.join(BASE_DIR, "rf_classified_week2.tif")

# 1. Load RGB orthophoto & compute ExG
print("Loading orthophoto...")
with rasterio.open(ORTHO_PATH) as src:
    r = src.read(1).astype(np.float32)
    g = src.read(2).astype(np.float32)
    b = src.read(3).astype(np.float32)
    meta = src.meta.copy()
    transform = src.transform
    crs = src.crs
    height, width = src.height, src.width

exg = (2.0 * g) - r - b
features = np.stack([r, g, b, exg], axis=-1)  # 4 bands: [R, G, B, ExG]
# Ignore both pure black (0,0,0) and pure white (255,255,255) background
valid_mask = ((r + g + b) > 0) & ~((r == 255) & (g == 255) & (b == 255))

# 2. Read & auto-map text class_id labels to integers
print("Reading training polygons...")
roi = gpd.read_file(ROI_PATH).to_crs(crs)

# Clean whitespace & lowercase so 'Crop', 'crop ', etc. all match
roi["class_clean"] = roi["class_id"].astype(str).str.strip().str.lower()

# Auto-assign 1, 2, 3, 4... (uses fixed mapping first, falls back to sorted order)
fixed_map = {"crop": 1, "weed": 2, "soil": 3, "tree": 4, "trees": 4}
unique_labels = sorted(roi["class_clean"].unique())
label_map = {}
next_id = 1
for lbl in unique_labels:
    if lbl in fixed_map:
        label_map[lbl] = fixed_map[lbl]
    else:
        while next_id in label_map.values() or next_id in fixed_map.values():
            next_id += 1
        label_map[lbl] = next_id
        next_id += 1

print("Class mapping used:", label_map)
roi["class_num"] = roi["class_clean"].map(label_map)

train_shapes = ((geom, int(val)) for geom, val in zip(roi.geometry, roi["class_num"]))
label_raster = rasterize(
    train_shapes,
    out_shape=(height, width),
    transform=transform,
    fill=0,
    dtype=np.uint8
)

train_mask = (label_raster > 0) & valid_mask
X_train = features[train_mask]
y_train = label_raster[train_mask]

# 3. Train Random Forest
print(f"Training Random Forest on {len(y_train):,} pixels...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# 4. Predict full image & save GeoTIFF
print("Classifying full orthophoto...")
predicted = np.zeros((height, width), dtype=np.uint8)
predicted[valid_mask] = rf.predict(features[valid_mask])

meta.update(count=1, dtype=rasterio.uint8, nodata=0)
with rasterio.open(OUT_CLASSIFIED, "w", **meta) as dst:
    dst.write(predicted, 1)

print(f"Done! Drag this into QGIS -> {OUT_CLASSIFIED}")