"""Data loading, Pandas cleaning pipeline, dynamic schema detection, and linked filters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PITCH_CLASS_MAP: dict[int, str] = {
    0: "C",
    1: "C#/Db",
    2: "D",
    3: "D#/Eb",
    4: "E",
    5: "F",
    6: "F#/Gb",
    7: "G",
    8: "G#/Ab",
    9: "A",
    10: "A#/Bb",
    11: "B",
}


def discover_datasets(data_dir: str | Path = "data") -> list[Path]:
    """Return sorted CSV files inside data_dir, prioritizing spotify_songs.csv first."""
    base = Path(data_dir)
    if not base.exists():
        return []
    csvs = sorted(base.glob("*.csv"), key=lambda p: (p.name != "spotify_songs.csv", p.name.lower()))
    return csvs


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse date strings including YYYY, YYYY-MM, and YYYY-MM-DD formats."""
    try:
        return pd.to_datetime(series, format="mixed", errors="coerce")
    except TypeError:
        return pd.to_datetime(series, errors="coerce")


def load_and_clean_data(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, apply transparent Pandas cleaning, and return (cleaned_df, audit_dict)."""
    path = Path(csv_path)
    raw_df = pd.read_csv(path)
    raw_shape = raw_df.shape
    missing_before = int(raw_df.isna().sum().sum())

    df = raw_df.copy()

    # Normalize string columns: strip whitespace and convert blank strings to NA
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].astype("string").str.strip()
            df[col] = df[col].replace("", pd.NA)

    # 1. Exact duplicate rows
    exact_dupes = int(df.duplicated().sum())
    if exact_dupes > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # 2. Domain-aware ID deduplication (e.g., same Spotify track across multiple playlists)
    id_dupes = 0
    if "track_id" in df.columns and "track_popularity" in df.columns:
        id_dupes = int(df["track_id"].duplicated().sum())
        if id_dupes > 0:
            df = (
                df.sort_values("track_popularity", ascending=False)
                .drop_duplicates(subset=["track_id"], keep="first")
                .reset_index(drop=True)
            )

    # 3. Date parsing for date/time columns
    date_cols_parsed: list[str] = []
    for col in df.columns:
        col_l = col.lower()
        if any(tok in col_l for tok in ("date", "timestamp", "time")) and not pd.api.types.is_numeric_dtype(df[col]):
            parsed = _parse_mixed_dates(df[col])
            if parsed.notna().mean() >= 0.7:
                df[col] = parsed
                date_cols_parsed.append(col)

    # 4. Missing value handling
    rows_before_na = len(df)
    key_text_cols = [c for c in ("track_name", "track_artist", "track_album_name") if c in df.columns]
    if key_text_cols:
        df = df.dropna(subset=key_text_cols).reset_index(drop=True)
    na_rows_dropped = rows_before_na - len(df)

    # Fill any remaining sparse missing values generically
    missing_imputed = 0
    for col in df.columns:
        na_count = int(df[col].isna().sum())
        if na_count == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val if pd.notna(median_val) else 0)
            missing_imputed += na_count
        elif not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].fillna("Unknown")
            missing_imputed += na_count

    # 5. Outlier / anomaly handling (Spotify audio integrity checks)
    anomalies_removed = 0
    anomaly_notes: list[str] = []
    if "tempo" in df.columns and "duration_ms" in df.columns:
        invalid_audio = (df["tempo"] <= 0) | (df["duration_ms"] < 15000) | (df["duration_ms"] > 1_200_000)
        anomalies_removed = int(invalid_audio.sum())
        if anomalies_removed > 0:
            df = df.loc[~invalid_audio].reset_index(drop=True)
            anomaly_notes.append(f"Removed {anomalies_removed} rows with zero tempo or extreme duration (<15s or >20m)")

    if "loudness" in df.columns:
        clipped_loud = int((df["loudness"] > 0).sum())
        if clipped_loud > 0:
            df["loudness"] = df["loudness"].clip(upper=0.0)
            anomaly_notes.append(f"Capped {clipped_loud} positive dBFS loudness readings at 0.0 dB")

    # 6. Feature engineering
    engineered: list[str] = []
    if "track_album_release_date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["track_album_release_date"]):
        df["release_year"] = df["track_album_release_date"].dt.year.astype("Int64")
        df["release_decade"] = ((df["release_year"] // 10) * 10).astype(str) + "s"
        engineered.extend(["release_year", "release_decade"])
    elif date_cols_parsed:
        first_dt = date_cols_parsed[0]
        df["release_year"] = df[first_dt].dt.year.astype("Int64")
        engineered.append("release_year")

    if "duration_ms" in df.columns:
        df["duration_min"] = (df["duration_ms"] / 60000.0).round(2)
        engineered.append("duration_min")

    if "mode" in df.columns and set(df["mode"].dropna().unique()).issubset({0, 1}):
        df["mode_label"] = df["mode"].map({1: "Major", 0: "Minor"}).fillna("Unknown")
        engineered.append("mode_label")

    if "key" in df.columns and pd.api.types.is_numeric_dtype(df["key"]):
        df["key_label"] = df["key"].map(PITCH_CLASS_MAP).fillna("Other")
        engineered.append("key_label")

    if "track_popularity" in df.columns:
        df["popularity_tier"] = pd.cut(
            df["track_popularity"],
            bins=[-1, 39, 69, 100],
            labels=["Niche (<40)", "Moderate (40-69)", "Hit (70+)"],
        ).astype(str)
        engineered.append("popularity_tier")

    # Convert remaining string columns to standard object/str for broad compatibility
    for col in df.columns:
        if isinstance(df[col].dtype, pd.StringDtype):
            df[col] = df[col].astype(str)

    cleaned_shape = df.shape
    missing_after = int(df.isna().sum().sum())
    rows_removed = raw_shape[0] - cleaned_shape[0]

    summary_parts = [
        f"Loaded {raw_shape[0]:,} raw rows across {raw_shape[1]} columns.",
        f"Removed {exact_dupes:,} exact duplicates and {id_dupes:,} duplicate track IDs (keeping highest popularity).",
        f"Parsed {len(date_cols_parsed)} date column(s) with mixed formats (YYYY, YYYY-MM, YYYY-MM-DD).",
        f"Resolved {missing_before:,} missing cells ({na_rows_dropped} incomplete rows dropped, {missing_imputed} imputed).",
    ]
    if anomaly_notes:
        summary_parts.append("; ".join(anomaly_notes) + ".")
    if engineered:
        summary_parts.append(f"Engineered {len(engineered)} features: {', '.join(engineered)}.")
    summary_parts.append(f"Final clean dataset: {cleaned_shape[0]:,} rows x {cleaned_shape[1]} columns.")

    audit = {
        "raw_shape": raw_shape,
        "cleaned_shape": cleaned_shape,
        "rows_removed": rows_removed,
        "exact_duplicates_removed": exact_dupes,
        "id_duplicates_removed": id_dupes,
        "missing_cells_before": missing_before,
        "missing_cells_after": missing_after,
        "na_rows_dropped": na_rows_dropped,
        "missing_imputed": missing_imputed,
        "date_columns_parsed": date_cols_parsed,
        "anomalies_removed": anomalies_removed,
        "anomaly_notes": anomaly_notes,
        "engineered_features": engineered,
        "summary_text": " ".join(summary_parts),
    }
    return df, audit


def detect_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Dynamically classify DataFrame columns using Pandas 2.x/3.x compatible dtype helpers."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    date_cols: list[str] = []
    year_cols: list[str] = []
    text_cols: list[str] = []

    for col in df.columns:
        ser = df[col]
        if pd.api.types.is_datetime64_any_dtype(ser):
            date_cols.append(col)
        elif pd.api.types.is_bool_dtype(ser):
            categorical_cols.append(col)
        elif pd.api.types.is_numeric_dtype(ser):
            numeric_cols.append(col)
            col_l = col.lower()
            if "year" in col_l and ser.dropna().between(1900, 2100).all():
                year_cols.append(col)
        else:
            nunique = ser.nunique(dropna=True)
            if 2 <= nunique <= 60:
                categorical_cols.append(col)
            text_cols.append(col)

    # Smart defaults for Spotify dataset or arbitrary CSVs
    def _pick(candidates: list[str], preferred: list[str], fallback: str | None = None) -> str | None:
        for p in preferred:
            if p in candidates:
                return p
        return candidates[0] if candidates else fallback

    primary_num = _pick(numeric_cols, ["track_popularity", "danceability", "energy", "tempo", "duration_min"])
    secondary_num = _pick(
        [c for c in numeric_cols if c != primary_num],
        ["energy", "danceability", "valence", "loudness", "tempo"],
        primary_num,
    )
    size_num = _pick(
        [c for c in numeric_cols if c not in (primary_num, secondary_num)],
        ["danceability", "tempo", "duration_min", "valence"],
        secondary_num,
    )
    category_col = _pick(categorical_cols, ["playlist_genre", "popularity_tier", "mode_label", "playlist_subgenre"])
    secondary_cat = _pick(
        [c for c in categorical_cols if c != category_col],
        ["popularity_tier", "mode_label", "playlist_subgenre", "release_decade"],
        category_col,
    )
    date_col = _pick(date_cols, ["track_album_release_date"])
    year_col = _pick(year_cols, ["release_year", "year"])
    label_col = _pick(text_cols, ["track_name", "track_artist", "playlist_name"])

    return {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "date_cols": date_cols,
        "year_cols": year_cols,
        "text_cols": text_cols,
        "defaults": {
            "primary_num": primary_num,
            "secondary_num": secondary_num,
            "size_num": size_num,
            "category_col": category_col,
            "secondary_cat": secondary_cat,
            "date_col": date_col,
            "year_col": year_col,
            "label_col": label_col,
        },
    }


def get_default_filter_state(df: pd.DataFrame, schema: dict[str, Any]) -> dict[str, Any]:
    """Build default filter values for all 6 linked sidebar controls."""
    defaults = schema["defaults"]
    year_col = defaults["year_col"]
    primary_num = defaults["primary_num"]

    if year_col and year_col in df.columns and df[year_col].notna().any():
        yr_min = int(df[year_col].min())
        yr_max = int(df[year_col].max())
    else:
        yr_min, yr_max = 1950, 2026

    if primary_num and primary_num in df.columns and df[primary_num].notna().any():
        num_min = float(np.floor(df[primary_num].min()))
        num_max = float(np.ceil(df[primary_num].max()))
    else:
        num_min, num_max = 0.0, 100.0

    return {
        "year_min": yr_min,
        "year_max": yr_max,
        "year_range": (yr_min, yr_max),
        "category_value": "All",
        "num_min": num_min,
        "num_max": num_max,
        "num_range": (num_min, num_max),
        "multi_values": [],
        "search_query": "",
    }


def apply_filters(
    df: pd.DataFrame,
    filter_state: dict[str, Any],
    schema: dict[str, Any],
    mapping: dict[str, str | None] | None = None,
) -> pd.DataFrame:
    """Apply all 6 linked filters simultaneously and return the filtered DataFrame."""
    if df.empty:
        return df.copy()

    active_map = {**schema["defaults"], **(mapping or {})}
    mask = pd.Series(True, index=df.index)

    # 1. Year / Date range filter
    year_col = active_map.get("year_col")
    yr_range = filter_state.get("year_range")
    if year_col and year_col in df.columns and yr_range is not None:
        yr_low, yr_high = yr_range
        mask &= df[year_col].between(yr_low, yr_high, inclusive="both")

    # 2. Category dropdown filter
    cat_col = active_map.get("category_col")
    cat_val = filter_state.get("category_value", "All")
    if cat_col and cat_col in df.columns and cat_val and cat_val != "All":
        mask &= df[cat_col].astype(str) == str(cat_val)

    # 3. Numerical range slider filter
    num_col = active_map.get("primary_num")
    num_range = filter_state.get("num_range")
    if num_col and num_col in df.columns and num_range is not None:
        n_low, n_high = num_range
        mask &= df[num_col].between(n_low, n_high, inclusive="both")

    # 4. Multi-select categorical filter (empty = all included)
    sec_cat = active_map.get("secondary_cat")
    multi_vals = filter_state.get("multi_values") or []
    if sec_cat and sec_cat in df.columns and len(multi_vals) > 0:
        mask &= df[sec_cat].astype(str).isin([str(v) for v in multi_vals])

    # 5. Keyword text search across text columns
    query = (filter_state.get("search_query") or "").strip().lower()
    if query:
        search_cols = [c for c in schema.get("text_cols", []) if c in df.columns][:8]
        if search_cols:
            text_match = pd.Series(False, index=df.index)
            for col in search_cols:
                text_match |= df[col].astype(str).str.lower().str.contains(query, regex=False, na=False)
            mask &= text_match

    return df.loc[mask].copy()
