# Spotify Audio Features & Catalog Explorer

An interactive Exploratory Data Analysis (EDA) dashboard built with Python, Pandas, NumPy, Matplotlib, Seaborn, and Streamlit.

## Student & Course Metadata

| Field | Details |
| :--- | :--- |
| **Student Name** | Muhammad Arham |
| **SAP ID** | 70182239 |
| **Course** | Exploratory Data Analysis |
| **Instructor** | Ali Hassan Sherazi |
| **Submission Date** | 31 December 2026 |
| **Live Deployment URL** | *Pending deployment (run locally via instructions below)* |

---

## Dataset Source & License

- **Dataset:** `spotify_songs.csv` (Spotify Songs — Audio Features & Playlist Metadata)
- **Direct Download URL:** `https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv`
- **Source Repository:** [rfordatascience/tidytuesday (2020-01-21)](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-01-21)
- **License:** MIT / CC0 Public Data (TidyTuesday open-source release of Spotify Web API track metadata via `spotifyr`)
- **Raw Dimensions:** 32,833 rows × 23 columns (7.6 MB)

---

## Project Folder Structure

```text
/
├── .streamlit/
│   └── config.toml                # Custom Warm Ivory & Forest Green theme (UTF-8, no BOM)
├── data/
│   └── spotify_songs.csv          # Original downloaded CSV file
├── notebooks/
│   └── analysis.ipynb             # Executed EDA notebook with saved tables & charts
├── app.py                         # Main Streamlit dashboard application
├── charts.py                      # 11 Matplotlib + Seaborn chart functions
├── filters.py                     # Pandas cleaning pipeline, dynamic schema & 6 linked filters
├── requirements.txt               # Python package dependencies
├── README.md                      # Project documentation and data-backed insights
└── .gitignore                     # Excludes .venv/, __pycache__/, *.pyc, .ipynb_checkpoints/, *.zip
```

---

## Installation & Local Run Instructions

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit dashboard:**
   ```powershell
   streamlit run app.py
   ```
   Open the local URL printed in the terminal (typically `http://localhost:8501`).

---

## Data Cleaning & Preprocessing Summary

The cleaning pipeline in `filters.py` (`load_and_clean_data`) transforms the raw dataset transparently and returns a structured audit dictionary:

- **Raw Shape:** `32,833 rows × 23 columns`
- **Deduplication:** Removed `4,477` duplicate `track_id` entries (retaining the highest-popularity record for tracks appearing across multiple playlists) and `0` exact row duplicates.
- **Date Parsing:** Parsed `track_album_release_date` using mixed-format parsing (`YYYY`, `YYYY-MM`, `YYYY-MM-DD`) so all release dates convert cleanly without dropping 1,886 partial-date rows.
- **Missing Values:** Resolved `15` missing cells (`4` incomplete rows missing track/artist/album names dropped after deduplication; `0` remaining missing cells).
- **Anomaly Handling:** Removed `1` row with zero tempo / invalid duration and capped `6` positive dBFS `loudness` readings at `0.0 dB`.
- **Feature Engineering:** Added `6` analytical columns — `release_year`, `release_decade`, `duration_min`, `mode_label`, `key_label`, and `popularity_tier`.
- **Final Clean Shape:** `28,351 rows × 29 columns`

The dashboard also includes `detect_schema(df)` and a **Column Mapping** expander in the sidebar so any compatible CSV dropped into `data/` adapts automatically.

---

## Visualizations & Interactive Filters

### 11 Matplotlib & Seaborn Charts (`charts.py`)
1. **Pie / Donut Chart** — Proportional share of tracks by category (with automatic "Other" grouping).
2. **Bar Chart** — Ranked comparison of mean metric values across categories with data labels.
3. **Count Plot** — Frequency of top sub-categories ordered by record count.
4. **Line Chart** — Metric trend over release year with a 3-period moving average.
5. **Area Chart** — Cumulative catalog growth over release years.
6. **Histogram** — Frequency distribution with KDE curve, mean, and median reference lines.
7. **Box Plot** — Interquartile range, median, and outliers across categories.
8. **Violin Plot** — Probability density and quartile distribution across categories.
9. **Scatter Plot** — Two-variable relationship colored by category.
10. **Heatmap** — Lower-triangle Pearson correlation matrix (`r`) across numeric features.
11. **Bonus Bubble Chart** — Multi-variable group comparison (`energy` vs. `track_popularity`, bubble size = `danceability`) with uniform-size legend markers.

### 6 Linked Sidebar Filters (`filters.py` + `app.py`)
1. **Year Range Filter** — Synced From/To numeric inputs and range slider.
2. **Category Dropdown** — Single-category filter (`"All"` or specific category).
3. **Numerical Range Slider** — Min/max bounds over the primary numeric metric.
4. **Multi-Select Filter** — Filter by multiple sub-categories (empty = all included).
5. **Keyword Text Search** — Case-insensitive search across track, artist, album, and text columns.
6. **Reset All Filters Button** — One-click `st.session_state` callback resetting every control to default.

---

## Key Data-Backed Insights

1. **Deduplication Prevents Popularity Bias:** Out of `32,833` raw playlist entries, `4,477` (`13.6%`) were duplicate `track_id` rows appearing across multiple playlists. Deduplicating to `28,351` unique tracks prevents multi-playlist hits from skewing genre averages.
2. **Pop & Latin Lead Track Popularity:** **Pop** (`43.64` mean popularity) and **Latin** (`42.67`) achieve the highest average `track_popularity`, whereas **EDM** averages `31.94` despite having the highest average `energy` (`0.81`) and `tempo` (`126.05` BPM).
3. **Strong Energy–Loudness Coupling:** Across all `28,351` unique tracks, `energy` and `loudness` show a strong positive correlation (`r = 0.682`), while `energy` and `acousticness` are strongly inversely correlated (`r = -0.546`).
4. **Danceability Divides Genres:** **Latin** (`0.71` mean danceability, `0.61` valence) and **Rap** (`0.71` danceability) dominate rhythm-driven metrics, while **Rock** records the lowest average danceability (`0.52`).
5. **Streaming-Era Catalog Skew:** Track release years span `1957` to `2020`, with `58.2%` of the unique catalog released in `2015` or later.
6. **Concentrated Hit Distribution:** Only `9.3%` of tracks reach the `Hit (70+)` tier (peaking at `100` for *"Dance Monkey"* by Tones and I), while `9.2%` sit at `0` popularity across `10,691` unique artists.
