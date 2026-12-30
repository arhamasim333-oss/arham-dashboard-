"""Main Streamlit application for the Exploratory Data Analysis Dashboard."""

from __future__ import annotations

import html
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from charts import (
    plot_area_chart,
    plot_bar_chart,
    plot_box_plot,
    plot_bubble_chart,
    plot_count_plot,
    plot_heatmap,
    plot_histogram,
    plot_line_chart,
    plot_pie_chart,
    plot_scatter_plot,
    plot_violin_plot,
)
from filters import (
    apply_filters,
    detect_schema,
    discover_datasets,
    get_default_filter_state,
    load_and_clean_data,
)

st.set_page_config(
    page_title="Spotify Audio & Catalog Explorer",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@keyframes fadeInUp {
from { opacity: 0; transform: translateY(6px); }
to { opacity: 1; transform: translateY(0); }
}
.block-container {
padding-top: 1.6rem;
padding-bottom: 2.5rem;
max-width: 1380px;
}
.masthead {
border-bottom: 1px solid #DFD9CE;
padding-bottom: 1rem;
margin-bottom: 1.25rem;
animation: fadeInUp 0.35s ease-out;
}
.masthead-kicker {
font-size: 0.78rem;
font-weight: 600;
letter-spacing: 0.08em;
text-transform: uppercase;
color: #B85D3B;
margin-bottom: 0.25rem;
}
.masthead-title {
font-size: 2.05rem;
font-weight: 700;
color: #1F2421;
line-height: 1.18;
margin: 0 0 0.35rem 0;
}
.masthead-sub {
font-size: 0.98rem;
color: #5C645E;
margin: 0;
max-width: 820px;
}
.kpi-grid {
display: grid;
grid-template-columns: repeat(5, minmax(0, 1fr));
gap: 0.9rem;
margin-bottom: 1.25rem;
}
@media (max-width: 1100px) {
.kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 600px) {
.kpi-grid { grid-template-columns: 1fr; }
}
.kpi-card {
background: #FFFFFF;
border: 1px solid #E5E0D8;
border-top: 3px solid #1B4332;
border-radius: 8px;
padding: 0.9rem 1rem;
transition: transform 0.18s ease, box-shadow 0.18s ease;
animation: fadeInUp 0.4s ease-out;
}
.kpi-card:hover {
transform: translateY(-2px);
box-shadow: 0 6px 16px rgba(27, 67, 50, 0.07);
}
.kpi-card.accent {
border-top-color: #B85D3B;
}
.kpi-label {
font-size: 0.76rem;
font-weight: 600;
text-transform: uppercase;
letter-spacing: 0.05em;
color: #5C645E;
margin-bottom: 0.3rem;
}
.kpi-value {
font-size: 1.48rem;
font-weight: 700;
color: #1F2421;
line-height: 1.2;
margin-bottom: 0.25rem;
}
.kpi-detail {
font-size: 0.8rem;
color: #5C645E;
white-space: nowrap;
overflow: hidden;
text-overflow: ellipsis;
}
.audit-banner {
background: #F1EFEA;
border-left: 4px solid #1B4332;
border-radius: 6px;
padding: 0.75rem 1rem;
font-size: 0.88rem;
color: #1F2421;
line-height: 1.45;
margin-bottom: 1rem;
}
.stTabs [data-baseweb="tab-list"] {
gap: 0.4rem;
border-bottom: 1px solid #DFD9CE;
}
.stTabs [data-baseweb="tab"] {
padding: 0.55rem 1rem;
font-weight: 600;
color: #5C645E;
border-radius: 6px 6px 0 0;
transition: background-color 0.15s ease, color 0.15s ease;
}
.stTabs [aria-selected="true"] {
color: #1B4332 !important;
background-color: #F1EFEA !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading and cleaning dataset...")
def get_cleaned_dataset(csv_path_str: str) -> tuple[pd.DataFrame, dict]:
    return load_and_clean_data(csv_path_str)


def _render_fig(fig: plt.Figure) -> None:
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _init_or_reset_filters(defaults: dict, force: bool = False) -> None:
    if force or "filters_initialized" not in st.session_state:
        st.session_state["year_range_slider"] = defaults["year_range"]
        st.session_state["year_from_input"] = defaults["year_min"]
        st.session_state["year_to_input"] = defaults["year_max"]
        st.session_state["category_dropdown"] = defaults["category_value"]
        st.session_state["num_range_slider"] = defaults["num_range"]
        st.session_state["multi_select_cat"] = list(defaults["multi_values"])
        st.session_state["search_text_input"] = defaults["search_query"]
        st.session_state["filters_initialized"] = True


def _sync_from_slider() -> None:
    yr_low, yr_high = st.session_state["year_range_slider"]
    st.session_state["year_from_input"] = int(yr_low)
    st.session_state["year_to_input"] = int(yr_high)


def _sync_from_inputs() -> None:
    yr_low = int(st.session_state["year_from_input"])
    yr_high = int(st.session_state["year_to_input"])
    if yr_low > yr_high:
        yr_low, yr_high = yr_high, yr_low
        st.session_state["year_from_input"] = yr_low
        st.session_state["year_to_input"] = yr_high
    st.session_state["year_range_slider"] = (yr_low, yr_high)


def _on_reset_click(defaults: dict) -> None:
    _init_or_reset_filters(defaults, force=True)


def _build_kpi_html(
    filtered_df: pd.DataFrame,
    full_df: pd.DataFrame,
    primary_num: str | None,
    label_col: str | None,
    cat_col: str | None,
) -> str:
    total_n = len(filtered_df)
    full_n = max(len(full_df), 1)
    pct_of_total = (total_n / full_n) * 100.0

    if total_n == 0 or not primary_num or primary_num not in filtered_df.columns:
        cards = [
            ("Total Records", "0", f"0.0% of {full_n:,} clean rows", False),
            ("Key Average", "N/A", "No matching records", True),
            ("Notable High", "N/A", "Adjust filters to inspect", False),
            ("Notable Low", "N/A", "Adjust filters to inspect", True),
            ("Domain Metric", "N/A", "No active slice", False),
        ]
    else:
        metric_label = primary_num.replace("_", " ").title()
        series = pd.to_numeric(filtered_df[primary_num], errors="coerce").dropna()
        avg_val = float(series.mean()) if not series.empty else 0.0
        sum_val = float(series.sum()) if not series.empty else 0.0

        max_idx = series.idxmax()
        min_idx = series.idxmin()
        max_val = float(series.loc[max_idx])
        min_val = float(series.loc[min_idx])

        def _row_detail(idx: object) -> str:
            parts: list[str] = []
            if label_col and label_col in filtered_df.columns:
                parts.append(str(filtered_df.loc[idx, label_col]))
            if "track_artist" in filtered_df.columns and label_col != "track_artist":
                parts.append(str(filtered_df.loc[idx, "track_artist"]))
            elif cat_col and cat_col in filtered_df.columns:
                parts.append(str(filtered_df.loc[idx, cat_col]))
            return " - ".join(parts) if parts else f"Row {idx}"

        if "track_popularity" in filtered_df.columns and "track_artist" in filtered_df.columns:
            hit_pct = (filtered_df["track_popularity"] >= 70).mean() * 100.0
            n_artists = filtered_df["track_artist"].nunique()
            domain_card = ("Hit Share (70+)", f"{hit_pct:.1f}%", f"{n_artists:,} unique artists", False)
        elif cat_col and cat_col in filtered_df.columns:
            n_cats = filtered_df[cat_col].nunique()
            top_cat = filtered_df[cat_col].mode().iloc[0] if not filtered_df[cat_col].mode().empty else "N/A"
            domain_card = ("Active Categories", f"{n_cats:,}", f"Top: {top_cat}", False)
        else:
            domain_card = ("Columns", f"{filtered_df.shape[1]}", "Detected schema", False)

        cards = [
            ("Total Records", f"{total_n:,}", f"{pct_of_total:.1f}% of {full_n:,} clean rows", False),
            (f"Avg {metric_label}", f"{avg_val:,.2f}", f"Total sum: {sum_val:,.0f}", True),
            (f"Highest {metric_label}", f"{max_val:,.2f}", _row_detail(max_idx), False),
            (f"Lowest {metric_label}", f"{min_val:,.2f}", _row_detail(min_idx), True),
            domain_card,
        ]

    html_parts = ['<div class="kpi-grid">']
    for title, value, detail, is_accent in cards:
        cls = "kpi-card accent" if is_accent else "kpi-card"
        html_parts.append(
            f'<div class="{cls}">'
            f'<div class="kpi-label">{html.escape(title)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>'
            f'<div class="kpi-detail" title="{html.escape(detail)}">{html.escape(detail)}</div>'
            f"</div>"
        )
    html_parts.append("</div>")
    return "".join(html_parts)


def main() -> None:
    datasets = discover_datasets("data")
    if not datasets:
        st.error("No CSV files found in the `data/` directory. Add a CSV file and reload.")
        st.stop()

    st.sidebar.markdown("### Dataset & Filters")
    selected_path: Path = st.sidebar.selectbox(
        "Dataset Source",
        options=datasets,
        format_func=lambda p: p.name,
        help="Drop any CSV into data/ to inspect it dynamically.",
    )

    if st.session_state.get("active_dataset_name") != selected_path.name:
        st.session_state["active_dataset_name"] = selected_path.name
        st.session_state.pop("filters_initialized", None)

    df_clean, audit = get_cleaned_dataset(str(selected_path))
    schema = detect_schema(df_clean)

    # Column Mapping Expander (supports drop-in CSV flexibility)
    with st.sidebar.expander("Column Mapping", expanded=False):
        num_opts = schema["numeric_cols"]
        cat_opts = schema["categorical_cols"]
        yr_opts = schema["year_cols"] or num_opts
        txt_opts = schema["text_cols"] or cat_opts

        def _idx(opts: list[str], target: str | None) -> int:
            return opts.index(target) if target in opts else 0

        d = schema["defaults"]
        primary_num = st.selectbox("Primary Numeric", num_opts, index=_idx(num_opts, d["primary_num"])) if num_opts else None
        secondary_num = st.selectbox("Secondary Numeric", num_opts, index=_idx(num_opts, d["secondary_num"])) if num_opts else None
        size_num = st.selectbox("Bubble Size Metric", num_opts, index=_idx(num_opts, d["size_num"])) if num_opts else None
        category_col = st.selectbox("Primary Category", cat_opts, index=_idx(cat_opts, d["category_col"])) if cat_opts else None
        secondary_cat = st.selectbox("Secondary Category", cat_opts, index=_idx(cat_opts, d["secondary_cat"])) if cat_opts else None
        year_col = st.selectbox("Time / Year Column", yr_opts, index=_idx(yr_opts, d["year_col"])) if yr_opts else None
        label_col = st.selectbox("Record Label Column", txt_opts, index=_idx(txt_opts, d["label_col"])) if txt_opts else None

    active_mapping = {
        "primary_num": primary_num,
        "secondary_num": secondary_num,
        "size_num": size_num,
        "category_col": category_col,
        "secondary_cat": secondary_cat,
        "year_col": year_col,
        "label_col": label_col,
    }
    schema_for_defaults = {**schema, "defaults": {**schema["defaults"], **active_mapping}}
    defaults = get_default_filter_state(df_clean, schema_for_defaults)

    # Reset slider bounds if user remapped primary_num or year_col
    if st.session_state.get("mapped_sig") != (primary_num, year_col, category_col, secondary_cat):
        st.session_state["mapped_sig"] = (primary_num, year_col, category_col, secondary_cat)
        _init_or_reset_filters(defaults, force=True)
    else:
        _init_or_reset_filters(defaults, force=False)

    st.sidebar.markdown("---")

    # Filter 1: Synced Date / Year Range (From/To inputs + Range Slider)
    yr_min, yr_max = defaults["year_min"], defaults["year_max"]
    if yr_min < yr_max:
        st.sidebar.markdown(f"**1. {year_col.replace('_', ' ').title() if year_col else 'Year'} Range**")
        c_from, c_to = st.sidebar.columns(2)
        c_from.number_input(
            "From",
            min_value=yr_min,
            max_value=yr_max,
            step=1,
            key="year_from_input",
            on_change=_sync_from_inputs,
        )
        c_to.number_input(
            "To",
            min_value=yr_min,
            max_value=yr_max,
            step=1,
            key="year_to_input",
            on_change=_sync_from_inputs,
        )
        st.sidebar.slider(
            "Year Range Slider",
            min_value=yr_min,
            max_value=yr_max,
            key="year_range_slider",
            on_change=_sync_from_slider,
            label_visibility="collapsed",
        )

    # Filter 2: Category Dropdown
    cat_options = ["All"]
    if category_col and category_col in df_clean.columns:
        cat_options += sorted(df_clean[category_col].dropna().astype(str).unique().tolist())
    st.sidebar.selectbox(
        f"2. {category_col.replace('_', ' ').title() if category_col else 'Category'}",
        options=cat_options,
        key="category_dropdown",
    )

    # Filter 3: Numerical Range Slider
    n_min, n_max = defaults["num_min"], defaults["num_max"]
    if n_min < n_max:
        st.sidebar.slider(
            f"3. {primary_num.replace('_', ' ').title() if primary_num else 'Metric'} Range",
            min_value=float(n_min),
            max_value=float(n_max),
            key="num_range_slider",
        )

    # Filter 4: Multi-Select Filter (empty = all included)
    multi_options: list[str] = []
    if secondary_cat and secondary_cat in df_clean.columns:
        multi_options = sorted(df_clean[secondary_cat].dropna().astype(str).unique().tolist())
    st.sidebar.multiselect(
        f"4. {secondary_cat.replace('_', ' ').title() if secondary_cat else 'Sub-Category'} (Empty = All)",
        options=multi_options,
        key="multi_select_cat",
    )

    # Filter 5: Keyword Text Search
    st.sidebar.text_input(
        "5. Keyword Search",
        placeholder="Artist, track, album, or genre...",
        key="search_text_input",
    )

    # Filter 6: Reset / Clear All Filters Button
    st.sidebar.button(
        "Reset All Filters",
        on_click=_on_reset_click,
        args=(defaults,),
        use_container_width=True,
    )

    filter_state = {
        "year_range": st.session_state.get("year_range_slider", defaults["year_range"]),
        "category_value": st.session_state.get("category_dropdown", "All"),
        "num_range": st.session_state.get("num_range_slider", defaults["num_range"]),
        "multi_values": st.session_state.get("multi_select_cat", []),
        "search_query": st.session_state.get("search_text_input", ""),
    }
    filtered_df = apply_filters(df_clean, filter_state, schema, active_mapping)

    # Masthead directly on the canvas
    st.markdown(
        '<div class="masthead">'
        '<div class="masthead-kicker">Exploratory Data Analysis Dashboard</div>'
        '<h1 class="masthead-title">Spotify Audio Features & Catalog Explorer</h1>'
        '<p class="masthead-sub">Interactive analysis of track popularity, acoustic attributes, and release-era trends across genres and playlists. Every chart and metric updates live from the sidebar controls.</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    # KPI Strip
    st.markdown(_build_kpi_html(filtered_df, df_clean, primary_num, label_col, category_col), unsafe_allow_html=True)

    # Plain-text Data Cleaning Audit Summary + Live Filtered Count
    with st.expander("Data Cleaning Audit & Live Slice Summary", expanded=False):
        st.write(audit["summary_text"])
        st.write(
            f"Live filtered view: {len(filtered_df):,} of {len(df_clean):,} cleaned records "
            f"({(len(filtered_df) / max(len(df_clean), 1)) * 100:.1f}% active)."
        )

    # Tabs grouping related charts
    tab_overview, tab_timeline, tab_dist, tab_rel, tab_data = st.tabs(
        ["Overview", "Timeline", "Distributions", "Relationships", "Data Table"]
    )

    with tab_overview:
        col1, col2 = st.columns(2)
        with col1:
            _render_fig(plot_pie_chart(filtered_df, category_col, figsize=(6.8, 4.7)))
        with col2:
            _render_fig(plot_bar_chart(filtered_df, category_col, primary_num, figsize=(6.8, 4.7)))
        _render_fig(plot_count_plot(filtered_df, secondary_cat, figsize=(13.0, 4.6)))

    with tab_timeline:
        _render_fig(plot_line_chart(filtered_df, year_col, primary_num, figsize=(13.0, 4.8)))
        _render_fig(plot_area_chart(filtered_df, year_col, primary_num, figsize=(13.0, 4.6)))

    with tab_dist:
        col1, col2 = st.columns(2)
        with col1:
            _render_fig(plot_histogram(filtered_df, primary_num, figsize=(6.8, 4.7)))
        with col2:
            _render_fig(plot_box_plot(filtered_df, category_col, primary_num, figsize=(6.8, 4.7)))
        _render_fig(plot_violin_plot(filtered_df, category_col, secondary_num, figsize=(13.0, 4.8)))

    with tab_rel:
        col1, col2 = st.columns(2)
        with col1:
            _render_fig(plot_scatter_plot(filtered_df, secondary_num, primary_num, category_col, figsize=(6.8, 4.8)))
        with col2:
            _render_fig(plot_heatmap(filtered_df, schema["numeric_cols"], figsize=(7.2, 5.2)))
        _render_fig(
            plot_bubble_chart(
                filtered_df,
                secondary_num,
                primary_num,
                size_num,
                secondary_cat,
                figsize=(13.0, 5.2),
            )
        )

    with tab_data:
        st.caption(f"Showing {min(len(filtered_df), 1000):,} of {len(filtered_df):,} filtered rows.")
        st.dataframe(filtered_df.head(1000), use_container_width=True, height=440)
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered CSV",
            data=csv_bytes,
            file_name=f"filtered_{selected_path.name}",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
