import os
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString
from shapely.ops import unary_union
from shapely.affinity import rotate
from sklearn.decomposition import PCA
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

# =========================
# 1. PATHS & PARAMETERS
# =========================
BASE_DIR = r"C:\Users\srivalli sana\Downloads\organic_filed_week2"
PLOTS_PATH = os.path.join(BASE_DIR, "plots.gpkg")
CROPS_PATH = os.path.join(BASE_DIR, "rf_crops_v2.gpkg")
WEEDS_PATH = os.path.join(BASE_DIR, "rf_weeds_v2.gpkg")

MIN_PLANT_AREA = 0.01     # safeguard filter (m^2)
BIN_SIZE = 0.10           # histogram bin width (m) along cross-row axis
SMOOTH_SIGMA = 1.5        # Gaussian smoothing (in bins) to ignore stray noise
MIN_ROW_SPACING = 0.70    # slightly tighter to catch closer rows
MIN_PEAK_PROM = 1.5       # lower threshold so fainter rows aren't skipped       # minimum peak height/prominence (plants per bin)
ROW_HALF_WIDTH = 0.30     # half-width (m) around each row centerline

# =========================
# 2. LOAD DATA
# =========================
plots = gpd.read_file(PLOTS_PATH)
crops = gpd.read_file(CROPS_PATH)
weeds = gpd.read_file(WEEDS_PATH)

if crops.crs != plots.crs:
    crops = crops.to_crs(plots.crs)
if weeds.crs != plots.crs:
    weeds = weeds.to_crs(plots.crs)

crops["area_m2"] = crops.geometry.area
crops = crops[crops["area_m2"] >= MIN_PLANT_AREA].copy()

centroids = crops.copy()
centroids["geometry"] = centroids.geometry.centroid

plot_summaries = []
row_counts_list = []
auto_row_geoms = []
assigned_plants_list = []

# =========================
# 3. PROCESS EACH PLOT
# =========================
for _, plot_row in plots.iterrows():
    pid = plot_row["plot_id"]
    pgeom = plot_row.geometry
    parea = pgeom.area

    p_plants = centroids[centroids.geometry.within(pgeom)].copy()
    p_weeds = gpd.clip(weeds, gpd.GeoDataFrame(geometry=[pgeom], crs=plots.crs))
    overall_weed_area = p_weeds.geometry.area.sum()
    overall_weed_pct = (overall_weed_area / parea * 100.0) if parea > 0 else 0.0

    if len(p_plants) < 5:
        plot_summaries.append({
            "plot_id": pid,
            "plot_area_m2": round(parea, 2),
            "total_plants": len(p_plants),
            "detected_rows": 0,
            "overall_weed_m2": round(overall_weed_area, 2),
            "overall_weed_pct": round(overall_weed_pct, 2),
            "inter_row_area_m2": round(parea, 2),
            "inter_row_weed_m2": round(overall_weed_area, 2),
            "inter_row_weed_pct": round(overall_weed_pct, 2),
        })
        continue

    # Find dominant row orientation via PCA
    coords = np.array([(pt.x, pt.y) for pt in p_plants.geometry])
    origin = coords.mean(axis=0)
    pca = PCA(n_components=2).fit(coords - origin)
    angle_rad = np.arctan2(pca.components_[0, 1], pca.components_[0, 0])
    angle_deg = np.degrees(angle_rad)

    rot_pts = [rotate(pt, -angle_deg, origin=tuple(origin)) for pt in p_plants.geometry]
    x_vals = np.array([pt.x for pt in rot_pts])
    y_vals = np.array([pt.y for pt in rot_pts])

    # Build 1D density profile across rows (y-axis)
    y_min, y_max = y_vals.min(), y_vals.max()
    bins = np.arange(y_min - BIN_SIZE, y_max + 2 * BIN_SIZE, BIN_SIZE)
    hist, edges = np.histogram(y_vals, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    smooth_hist = gaussian_filter1d(hist.astype(float), sigma=SMOOTH_SIGMA)

    # Detect row peaks
    min_dist_bins = max(1, int(round(MIN_ROW_SPACING / BIN_SIZE)))
    peaks, _ = find_peaks(smooth_hist, distance=min_dist_bins, prominence=MIN_PEAK_PROM)

    if len(peaks) == 0:
        row_centers = np.array([np.median(y_vals)])
    else:
        row_centers = np.sort(centers[peaks])

    # Assign each plant to its nearest row center if within ROW_HALF_WIDTH
    dists = np.abs(y_vals[:, None] - row_centers[None, :])
    nearest_idx = np.argmin(dists, axis=1)
    nearest_dist = dists[np.arange(len(y_vals)), nearest_idx]

    p_plants["row_id"] = np.where(nearest_dist <= ROW_HALF_WIDTH, nearest_idx + 1, -1)

    row_corridors = []
    for rid in range(1, len(row_centers) + 1):
        sub_mask = p_plants["row_id"] == rid
        if sub_mask.sum() == 0:
            continue
        sub = p_plants[sub_mask].copy()
        sub["plot_id"] = pid
        assigned_plants_list.append(sub)

        row_counts_list.append({
            "plot_id": pid,
            "row_id": rid,
            "plant_count": int(sub_mask.sum())
        })

        # Build centerline across the plants in this row -> rotate back -> buffer
        sub_x = x_vals[sub_mask.values]
        y_center = float(row_centers[rid - 1])
        line_rot = LineString([(sub_x.min(), y_center), (sub_x.max(), y_center)])
        line_world = rotate(line_rot, angle_deg, origin=tuple(origin))
        corridor = line_world.buffer(ROW_HALF_WIDTH, cap_style=2)  # flat cap
        row_corridors.append(corridor)

        auto_row_geoms.append({
            "plot_id": pid,
            "row_id": rid,
            "plant_count": int(sub_mask.sum()),
            "geometry": corridor
        })

    # Inter-row zone = plot minus row corridors
    if row_corridors:
        rows_union = unary_union(row_corridors)
        inter_row_geom = pgeom.difference(rows_union)
    else:
        inter_row_geom = pgeom

    ir_area = inter_row_geom.area
    ir_weeds = gpd.clip(p_weeds, gpd.GeoDataFrame(geometry=[inter_row_geom], crs=plots.crs))
    ir_weed_area = ir_weeds.geometry.area.sum()
    ir_weed_pct = (ir_weed_area / ir_area * 100.0) if ir_area > 0 else 0.0

    plot_summaries.append({
        "plot_id": pid,
        "plot_area_m2": round(parea, 2),
        "total_plants": int((p_plants["row_id"] != -1).sum()),
        "detected_rows": len(row_corridors),
        "overall_weed_m2": round(overall_weed_area, 2),
        "overall_weed_pct": round(overall_weed_pct, 2),
        "inter_row_area_m2": round(ir_area, 2),
        "inter_row_weed_m2": round(ir_weed_area, 2),
        "inter_row_weed_pct": round(ir_weed_pct, 2),
    })

# =========================
# 4. SAVE OUTPUTS
# =========================
summary_df = pd.DataFrame(plot_summaries)
rows_df = pd.DataFrame(row_counts_list)

summary_csv = os.path.join(BASE_DIR, "week2_plot_summary.csv")
rows_csv = os.path.join(BASE_DIR, "week2_row_counts.csv")
summary_df.to_csv(summary_csv, index=False)
rows_df.to_csv(rows_csv, index=False)

if auto_row_geoms:
    gpd.GeoDataFrame(auto_row_geoms, crs=plots.crs).to_file(
        os.path.join(BASE_DIR, "auto_crop_rows.gpkg"), driver="GPKG"
    )
if assigned_plants_list:
    gpd.GeoDataFrame(pd.concat(assigned_plants_list, ignore_index=True), crs=plots.crs).to_file(
        os.path.join(BASE_DIR, "auto_plants_by_row.gpkg"), driver="GPKG"
    )

print("=== PLOT SUMMARY ===")
print(summary_df.to_string(index=False))
print(f"\nSaved:\n- {summary_csv}\n- {rows_csv}\n- auto_crop_rows.gpkg\n- auto_plants_by_row.gpkg")