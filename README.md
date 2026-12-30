# uav-precision-ag-pipeline
# UAV Precision Agriculture Spatial Pipeline

An end-to-end spatial data science pipeline that processes raw UAV imagery into **automated crop row detection, row-wise plant counts, and inter-row weed infestation metrics**—replacing manual GIS digitizing with a reproducible Python workflow.

![Summary Charts](outputs/summary_charts.png)

## Key Highlights
* **End-to-End Automation:** Raw drone imagery (OpenDroneMap) $\rightarrow$ Random Forest classification (QGIS) $\rightarrow$ spatial noise filtering $\rightarrow$ Python row detection & metric export.
* **Real-World Data Cleaning:** Diagnosed and fixed an integer rounding bug in `area_m2` across **153,971 polygons**, then filtered out **97,686 single-pixel noise speckles** (`area_real < 0.01 m²`).
* **Algorithm Iteration:** Upgraded from `DBSCAN` clustering (which chained adjacent narrow rows together) to a **PCA-aligned 1D Gaussian density peak finder** (`scipy.signal.find_peaks`).
* **Quantified Output:** Automated detection of **37 distinct crop rows** and **1,994 plants** across **8 study plots (2,567.98 m²)**, outputting GeoPackages and summary CSVs.

---

## Repository Structure

```text
uav-precision-ag-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── auto_rows_and_weeds.py
├── data/
│   ├── week2_plot_summary.csv
│   └── week2_row_counts.csv
├── outputs/
│   ├── summary_charts.png
│   └── qgis_screenshots/
│       ├── 01_project_directory.png
│       ├── 02a_area_m2_rounding_bug.png
│       ├── 02_area_real_filtering.png
│       ├── 03_digitized_plots.jpg
│       ├── 04_dbscan_eps_035.jpg
│       ├── 05_dbscan_eps_012.jpg
│       ├── 06_find_peaks_prom_3.jpg
│       └── 07_final_auto_crop_rows.jpg
└── report/
    └── organic_farm_week2_complete_report.pdf
```

---

## Pipeline Workflow

1. **Photogrammetry (OpenDroneMap / Docker):** Stitched raw UAV photos into `odm_orthophoto.tif`.
2. **Classification & Vectorization (QGIS):** Ran Random Forest classification (`rf_classified_week2.tif`), polygonized outputs (`rf_all.gpkg`), and digitized 8 study plots (`plots.gpkg`).
3. **Noise Filtering:** Created a decimal `area_real` field to isolate and remove 97,686 single-pixel classification speckles (`area_real < 0.01 m²`).
4. **Automated Row Detection & Quantification (`src/auto_rows_and_weeds.py`):**
   * Aligned each plot's crop centroids along its dominant orientation using **PCA**.
   * Applied 1D Gaussian smoothing and **`scipy.signal.find_peaks`** (`MIN_ROW_SPACING = 0.70 m`, `MIN_PEAK_PROM = 1.5`) to cleanly separate rows.
   * Buffered row corridors and clipped inter-row zones to compute row-wise plant counts and inter-row weed coverage %.

---

## Methodology Evolution: `DBSCAN` vs. PCA + `find_peaks`

| Method | Parameters | Result |
| :--- | :--- | :--- |
| **DBSCAN (Run 1)** | `ROW_EPS = 0.35 m` | Captured PCA angle accurately, but merged adjacent narrow rows into 1–2 lines. |
| **DBSCAN (Run 2)** | `ROW_EPS = 0.12 m` | Separated dense plots, but left sparser orchard rows fragmented. |
| **1D Peak Finder (Run 1)** | `MIN_PEAK_PROM = 3.0` | Cleanly separated wide-spaced rows, missed lower-density rows. |
| **1D Peak Finder (Final)** | `MIN_PEAK_PROM = 1.5`, `spacing = 0.70 m` | **37 clean yellow row corridors** across the 8 study plots. |

---

## Setup & Usage

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/uav-precision-ag-pipeline.git
cd uav-precision-ag-pipeline

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the automated row detection & weed analysis script
python src/auto_rows_and_weeds.py
```

*Note: Large raw raster and vector files (`.tif`, `.gpkg`, `.shp`) are excluded from version control via `.gitignore`.*

---

## Outputs
* `data/week2_plot_summary.csv` — Plot-level plant counts, area, overall weed %, and inter-row weed %.
* `data/week2_row_counts.csv` — Row-wise plant counts across the 37 detected crop rows.
* `outputs/summary_charts.png` — Dual bar chart comparing plant populations and weed infestation across Plots 1–8.
* `report/organic_farm_week2_complete_report.pdf` — Full 5-page technical report documenting the workflow.
