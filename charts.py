"""Matplotlib and Seaborn visualization library for the EDA dashboard."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# Cohesive Warm Ivory / Deep Forest / Terracotta palette
PALETTE = [
    "#1B4332",  # Deep Forest Green
    "#B85D3B",  # Terracotta
    "#2D6A4F",  # Sage Green
    "#C98A4B",  # Warm Ochre
    "#3D5A80",  # Slate Blue
    "#7A5C61",  # Muted Plum
    "#52796F",  # Eucalyptus
    "#A44A3F",  # Rust
]

BG_COLOR = "#FAF9F6"
PANEL_COLOR = "#FFFFFF"
TEXT_COLOR = "#1F2421"
MUTED_TEXT = "#5C645E"
GRID_COLOR = "#E5E0D8"


def apply_chart_theme() -> None:
    """Configure a single global Matplotlib and Seaborn theme matching the dashboard."""
    sns.set_theme(style="whitegrid", palette=PALETTE)
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": PANEL_COLOR,
            "axes.edgecolor": GRID_COLOR,
            "axes.linewidth": 0.9,
            "axes.labelcolor": TEXT_COLOR,
            "axes.titlecolor": TEXT_COLOR,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.color": MUTED_TEXT,
            "ytick.color": MUTED_TEXT,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "legend.frameon": True,
            "legend.facecolor": PANEL_COLOR,
            "legend.edgecolor": GRID_COLOR,
            "legend.fontsize": 9,
            "text.color": TEXT_COLOR,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
        }
    )


def _format_label(col_name: str | None) -> str:
    if not col_name:
        return "Value"
    return col_name.replace("_", " ").title()


def _empty_figure(title: str, message: str, figsize: tuple[float, float] = (6.8, 4.6)) -> plt.Figure:
    """Return a clean empty-state figure when filtered data is empty or insufficient."""
    apply_chart_theme()
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor(PANEL_COLOR)
    ax.text(
        0.5,
        0.52,
        title,
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=TEXT_COLOR,
        transform=ax.transAxes,
    )
    ax.text(
        0.5,
        0.40,
        message,
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED_TEXT,
        transform=ax.transAxes,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    fig.tight_layout()
    return fig


def _finalize_title(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", pad=20, fontsize=12.5, fontweight="bold", color=TEXT_COLOR)
    ax.text(
        0.0,
        1.02,
        subtitle,
        transform=ax.transAxes,
        fontsize=9.2,
        color=MUTED_TEXT,
        ha="left",
        va="bottom",
    )


# 1. Pie / Donut Chart
def plot_pie_chart(
    df: pd.DataFrame,
    cat_col: str | None,
    figsize: tuple[float, float] = (6.8, 4.8),
) -> plt.Figure:
    """Proportional distribution of a category as a clean donut chart with 'Other' grouping."""
    apply_chart_theme()
    if df.empty or not cat_col or cat_col not in df.columns:
        return _empty_figure("Category Share", "No records match the current filters.", figsize)

    counts = df[cat_col].dropna().astype(str).value_counts()
    if counts.empty:
        return _empty_figure("Category Share", "No categorical values available.", figsize)

    if len(counts) > 6:
        top = counts.iloc[:5]
        other_sum = int(counts.iloc[5:].sum())
        counts = pd.concat([top, pd.Series({"Other": other_sum})])

    fig, ax = plt.subplots(figsize=figsize)
    colors = (PALETTE * ((len(counts) // len(PALETTE)) + 1))[: len(counts)]
    wedges, _, autotexts = ax.pie(
        counts.values,
        labels=None,
        autopct=lambda p: f"{p:.1f}%" if p >= 4.0 else "",
        pctdistance=0.76,
        startangle=140,
        colors=colors,
        wedgeprops={"width": 0.44, "edgecolor": BG_COLOR, "linewidth": 2},
    )
    for txt in autotexts:
        txt.set_color("#FFFFFF")
        txt.set_fontsize(9)
        txt.set_fontweight("bold")

    ax.text(0, 0.04, f"{int(counts.sum()):,}", ha="center", va="center", fontsize=14, fontweight="bold", color=TEXT_COLOR)
    ax.text(0, -0.14, "Records", ha="center", va="center", fontsize=9, color=MUTED_TEXT)

    legend_labels = [f"{idx} ({val:,})" for idx, val in counts.items()]
    ax.legend(
        wedges,
        legend_labels,
        title=_format_label(cat_col),
        loc="center left",
        bbox_to_anchor=(0.95, 0.5),
        frameon=True,
        fontsize=8.8,
        title_fontsize=9.5,
    )
    _finalize_title(ax, f"Share by {_format_label(cat_col)}", "Proportional breakdown of filtered records")
    fig.tight_layout()
    return fig


# 2. Histogram
def plot_histogram(
    df: pd.DataFrame,
    num_col: str | None,
    figsize: tuple[float, float] = (6.8, 4.8),
) -> plt.Figure:
    """Frequency distribution of a numerical column with KDE curve, mean, and median lines."""
    apply_chart_theme()
    if df.empty or not num_col or num_col not in df.columns:
        return _empty_figure("Distribution", "No records match the current filters.", figsize)

    series = pd.to_numeric(df[num_col], errors="coerce").dropna()
    if len(series) < 2 or series.nunique() <= 1:
        return _empty_figure(
            f"{_format_label(num_col)} Distribution",
            "Need at least 2 distinct values to plot a histogram.",
            figsize,
        )

    fig, ax = plt.subplots(figsize=figsize)
    sns.histplot(
        series,
        bins=min(30, max(8, int(np.sqrt(len(series))))),
        kde=True,
        color=PALETTE[0],
        edgecolor=BG_COLOR,
        alpha=0.72,
        line_kws={"linewidth": 2.0, "color": PALETTE[1]},
        ax=ax,
    )

    mean_val = float(series.mean())
    med_val = float(series.median())
    ax.axvline(mean_val, color=PALETTE[1], linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f}")
    ax.axvline(med_val, color=PALETTE[4], linestyle=":", linewidth=2.0, label=f"Median: {med_val:.2f}")

    ax.set_xlabel(_format_label(num_col))
    ax.set_ylabel("Track Count")
    ax.legend(loc="upper right")
    sns.despine(ax=ax, top=True, right=True)
    _finalize_title(
        ax,
        f"Distribution of {_format_label(num_col)}",
        f"Histogram with KDE density curve (n = {len(series):,})",
    )
    fig.tight_layout()
    return fig


# 3. Line Chart
def plot_line_chart(
    df: pd.DataFrame,
    time_col: str | None,
    num_col: str | None,
    figsize: tuple[float, float] = (13.0, 4.8),
) -> plt.Figure:
    """Trend over time with raw annual/period average and 3-period moving average."""
    apply_chart_theme()
    if df.empty or not time_col or not num_col or time_col not in df.columns or num_col not in df.columns:
        return _empty_figure("Trend Over Time", "No records match the current filters.", figsize)

    sub = df[[time_col, num_col]].dropna()
    if sub.empty:
        return _empty_figure("Trend Over Time", "No valid time-series observations available.", figsize)

    grouped = sub.groupby(time_col, as_index=False)[num_col].mean().sort_values(time_col)
    if len(grouped) < 2:
        return _empty_figure(
            f"{_format_label(num_col)} Over Time",
            "Select a wider time range (at least 2 periods) to view the trend.",
            figsize,
        )

    grouped["moving_avg"] = grouped[num_col].rolling(window=min(3, len(grouped)), min_periods=1).mean()

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(
        grouped[time_col],
        grouped[num_col],
        color=PALETTE[2],
        linewidth=1.8,
        marker="o",
        markersize=4,
        alpha=0.75,
        label=f"Period Mean ({_format_label(num_col)})",
    )
    ax.plot(
        grouped[time_col],
        grouped["moving_avg"],
        color=PALETTE[1],
        linewidth=2.6,
        label="3-Period Moving Average",
    )
    ax.fill_between(grouped[time_col], grouped[num_col], alpha=0.08, color=PALETTE[0])

    ax.set_xlabel(_format_label(time_col))
    ax.set_ylabel(f"Average {_format_label(num_col)}")
    ax.legend(loc="upper left")
    sns.despine(ax=ax, top=True, right=True)
    _finalize_title(
        ax,
        f"{_format_label(num_col)} Trend Over {_format_label(time_col)}",
        "Period average with smoothed 3-period moving average",
    )
    fig.tight_layout()
    return fig


# 4. Bar Chart
def plot_bar_chart(
    df: pd.DataFrame,
    cat_col: str | None,
    num_col: str | None,
    figsize: tuple[float, float] = (6.8, 4.8),
) -> plt.Figure:
    """Ranked horizontal bar comparison across top categories with data labels."""
    apply_chart_theme()
    if df.empty or not cat_col or not num_col or cat_col not in df.columns or num_col not in df.columns:
        return _empty_figure("Category Comparison", "No records match the current filters.", figsize)

    grouped = (
        df.dropna(subset=[cat_col, num_col])
        .groupby(cat_col, as_index=False)[num_col]
        .mean()
        .sort_values(num_col, ascending=False)
        .head(10)
    )
    if grouped.empty:
        return _empty_figure("Category Comparison", "No grouped data available.", figsize)

    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=grouped,
        y=cat_col,
        x=num_col,
        hue=cat_col,
        palette=PALETTE[: len(grouped)],
        legend=False,
        ax=ax,
    )

    max_val = float(grouped[num_col].max()) if len(grouped) else 1.0
    pad = max_val * 0.015 if max_val != 0 else 0.05
    for bar in ax.patches:
        width = bar.get_width()
        ax.text(
            width + pad,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}" if abs(width) >= 10 else f"{width:.2f}",
            va="center",
            ha="left",
            fontsize=8.8,
            color=TEXT_COLOR,
            fontweight="bold",
        )

    ax.set_xlim(right=max_val * 1.15 if max_val > 0 else 1.0)
    ax.set_xlabel(f"Average {_format_label(num_col)}")
    ax.set_ylabel("")
    sns.despine(ax=ax, top=True, right=True)
    _finalize_title(
        ax,
        f"Average {_format_label(num_col)} by {_format_label(cat_col)}",
        "Ranked top categories by mean metric value",
    )
    fig.tight_layout()
    return fig


# 5. Scatter Plot
def plot_scatter_plot(
    df: pd.DataFrame,
    x_col: str | None,
    y_col: str | None,
    cat_col: str | None = None,
    figsize: tuple[float, float] = (6.8, 4.8),
) -> plt.Figure:
    """Relationship between two numerical variables colored by category."""
    apply_chart_theme()
    if df.empty or not x_col or not y_col or x_col not in df.columns or y_col not in df.columns:
        return _empty_figure("Scatter Relationship", "No records match the current filters.", figsize)

    cols = [x_col, y_col] + ([cat_col] if cat_col and cat_col in df.columns else [])
    sub = df[cols].dropna()
    if len(sub) < 2:
        return _empty_figure("Scatter Relationship", "Need at least 2 observations to plot relationships.", figsize)

    if len(sub) > 2500:
        sub = sub.sample(n=2500, random_state=42)

    fig, ax = plt.subplots(figsize=figsize)
    if cat_col and cat_col in sub.columns:
        top_cats = sub[cat_col].value_counts().head(6).index
        sub = sub[sub[cat_col].isin(top_cats)]
        sns.scatterplot(
            data=sub,
            x=x_col,
            y=y_col,
            hue=cat_col,
            palette=PALETTE[: sub[cat_col].nunique()],
            alpha=0.55,
            s=32,
            edgecolor="none",
            ax=ax,
        )
        ax.legend(title=_format_label(cat_col), loc="best", fontsize=8.2, title_fontsize=8.8)
    else:
        sns.scatterplot(data=sub, x=x_col, y=y_col, color=PALETTE[0], alpha=0.55, s=32, edgecolor="none", ax=ax)

    ax.set_xlabel(_format_label(x_col))
    ax.set_ylabel(_format_label(y_col))
    sns.despine(ax=ax, top=True, right=True)
    _finalize_title(
        ax,
        f"{_format_label(y_col)} vs. {_format_label(x_col)}",
        f"Sampled relationship across {len(sub):,} records",
    )
    fig.tight_layout()
    return fig


# 6. Box Plot
def plot_box_plot(
    df: pd.DataFrame,
    cat_col: str | None,
    num_col: str | None,
    figsize: tuple[float, float] = (6.8, 4.8),
) -> plt.Figure:
    """Spread, median, and outliers across top categories."""
    apply_chart_theme()
    if df.empty or not cat_col or not num_col or cat_col not in df.columns or num_col not in df.columns:
        return _empty_figure("Spread & Outliers", "No records match the current filters.", figsize)

    sub = df[[cat_col, num_col]].dropna()
    if sub.empty:
        return _empty_figure("Spread & Outliers", "No valid observations available.", figsize)

    top_cats = sub[cat_col].value_counts().head(8).index.tolist()
    sub = sub[sub[cat_col].isin(top_cats)]

    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(
        data=sub,
        x=cat_col,
        y=num_col,
        hue=cat_col,
        palette=PALETTE[: len(top_cats)],
        legend=False,
        width=0.58,
        fliersize=2.8,
        ax=ax,
    )
    ax.tick_params(axis="x", rotation=22)
    ax.set_xlabel(_format_label(cat_col))
    ax.set_ylabel(_format_label(num_col))
    sns.despine(ax=ax, top=True, right=True)
    _finalize_title(
        ax,
        f"{_format_label(num_col)} Spread by {_format_label(cat_col)}",
        "Interquartile range, median line, and outlier points",
    )
    fig.tight_layout()
    return fig


# 7. Heatmap
def plot_heatmap(
    df: pd.DataFrame,
    numeric_cols: list[str],
    figsize: tuple[float, float] = (12.0, 5.6),
) -> plt.Figure:
    """Correlation matrix of numerical features with annotated Pearson r."""
    apply_chart_theme()
    valid_cols = [c for c in numeric_cols if c in df.columns and df[c].nunique(dropna=True) > 1][:10]
    if df.empty or len(valid_cols) < 2 or len(df) < 3:
        return _empty_figure("Feature Correlation Matrix", "Need at least 3 rows and 2 varying numeric columns.", figsize)

    corr = df[valid_cols].corr(numeric_only=True)
    if corr.empty:
        return _empty_figure("Feature Correlation Matrix", "Unable to compute correlations.", figsize)

    fig, ax = plt.subplots(figsize=figsize)
    cmap = sns.diverging_palette(150, 18, s=65, l=48, as_cmap=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        linewidths=0.8,
        linecolor=BG_COLOR,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    labels = [_format_label(c) for c in corr.columns]
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels, rotation=0)
    _finalize_title(
        ax,
        "Numerical Feature Correlation Heatmap",
        "Lower-triangle Pearson correlation coefficients (r)",
    )
    fig.tight_layout()
    return fig


# 8. Area Chart
def plot_area_chart(
    df: pd.DataFrame,
    time_col: str | None,
    num_col: str | None,
    figsize: tuple[float, float] = (13.0, 4.8),
) -> plt.Figure:
    """Cumulative volume / metric trend over time."""
    apply_chart_theme()
    if df.empty or not time_col or not num_col or time_col not in df.columns or num_col not in df.columns:
        return _empty_figure("Cumulative Trend", "No records match the current filters.", figsize)

    sub = df[[time_col, num_col]].dropna()
    if sub.empty:
        return _empty_figure("Cumulative Trend", "No valid observations available.", figsize)

    grouped = sub.groupby(time_col, as_index=False).size().sort_values(time_col)
    if len(grouped) < 2:
        return _empty_figure(
            f"Cumulative Volume Over {_format_label(time_col)}",
            "Select at least 2 time periods to render an area chart.",
            figsize,
        )

    grouped["cumulative_count"] = grouped["size"].cumsum()

    fig, ax = plt.subplots(figsize=figsize)
    ax.fill_between(grouped[time_col], grouped["cumulative_count"], color=PALETTE[0], alpha=0.22)
    ax.plot(grouped[time_col], grouped["cumulative_count"], color=PALETTE[0], linewidth=2.4, label="Cumulative Records")

    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel(_format_label(time_col))
    ax.set_ylabel("Cumulative Track Count")
    ax.legend(loc="upper left")
    sns.despine(ax=ax, top=True, right=True)
    _finalize_title(
        ax,
        f"Cumulative Catalog Growth Over {_format_label(time_col)}",
        "Running total of filtered records across release periods",
    )
    fig.tight_layout()
    return fig


# 9. Count Plot
def plot_count_plot(
    df: pd.DataFrame,
    cat_col: str | None,
    figsize: tuple[float, float] = (6.8, 4.8),
) -> plt.Figure:
    """Frequency of categorical values (top 10) with value labels."""
    apply_chart_theme()
    if df.empty or not cat_col or cat_col not in df.columns:
        return _empty_figure("Category Frequency", "No records match the current filters.", figsize)

    sub = df[[cat_col]].dropna()
    if sub.empty:
        return _empty_figure("Category Frequency", "No categorical observations available.", figsize)

    order = sub[cat_col].astype(str).value_counts().head(10).index.tolist()
    sub = sub[sub[cat_col].astype(str).isin(order)].copy()
    sub[cat_col] = sub[cat_col].astype(str)

    fig, ax = plt.subplots(figsize=figsize)
    sns.countplot(
        data=sub,
        y=cat_col,
        order=order,
        hue=cat_col,
        hue_order=order,
        palette=PALETTE[: len(order)],
        legend=False,
        ax=ax,
    )

    max_count = int(sub[cat_col].value_counts().max()) if len(sub) else 1
    for bar in ax.patches:
        w = bar.get_width()
        ax.text(
            w + max_count * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w):,}",
            va="center",
            ha="left",
            fontsize=8.8,
            color=TEXT_COLOR,
            fontweight="bold",
        )

    ax.set_xlim(right=max_count * 1.15)
    ax.set_xlabel("Record Count")
    ax.set_ylabel("")
    sns.despine(ax=ax, top=True, right=True)
    _finalize_title(
        ax,
        f"Record Count by {_format_label(cat_col)}",
        "Top categories ordered by frequency",
    )
    fig.tight_layout()
    return fig


# 10. Violin Plot
def plot_violin_plot(
    df: pd.DataFrame,
    cat_col: str | None,
    num_col: str | None,
    figsize: tuple[float, float] = (6.8, 4.8),
) -> plt.Figure:
    """Distribution and probability density across categories."""
    apply_chart_theme()
    if df.empty or not cat_col or not num_col or cat_col not in df.columns or num_col not in df.columns:
        return _empty_figure("Density by Category", "No records match the current filters.", figsize)

    sub = df[[cat_col, num_col]].dropna()
    if len(sub) < 4 or sub[num_col].nunique() <= 1:
        return _empty_figure(
            f"{_format_label(num_col)} Density",
            "Need at least 4 varied observations to estimate density.",
            figsize,
        )

    top_cats = sub[cat_col].value_counts().head(6).index.tolist()
    sub = sub[sub[cat_col].isin(top_cats)]
    # Keep categories that have at least 2 rows so KDE never fails
    valid_cats = [c for c in top_cats if (sub[cat_col] == c).sum() >= 2 and sub.loc[sub[cat_col] == c, num_col].nunique() > 1]
    if not valid_cats:
        return _empty_figure(
            f"{_format_label(num_col)} Density",
            "Filtered groups have constant or single-row values.",
            figsize,
        )
    sub = sub[sub[cat_col].isin(valid_cats)]

    fig, ax = plt.subplots(figsize=figsize)
    sns.violinplot(
        data=sub,
        x=cat_col,
        y=num_col,
        hue=cat_col,
        palette=PALETTE[: len(valid_cats)],
        legend=False,
        inner="quartile",
        cut=0,
        ax=ax,
    )
    ax.tick_params(axis="x", rotation=22)
    ax.set_xlabel(_format_label(cat_col))
    ax.set_ylabel(_format_label(num_col))
    sns.despine(ax=ax, top=True, right=True)
    _finalize_title(
        ax,
        f"{_format_label(num_col)} Density by {_format_label(cat_col)}",
        "Probability density and quartile markers per group",
    )
    fig.tight_layout()
    return fig


# 11. Bonus Chart: Bubble Chart
def plot_bubble_chart(
    df: pd.DataFrame,
    x_col: str | None,
    y_col: str | None,
    size_col: str | None,
    cat_col: str | None,
    figsize: tuple[float, float] = (13.0, 5.2),
) -> plt.Figure:
    """Multi-variable bubble chart aggregated by category/sub-group with uniform legend markers."""
    apply_chart_theme()
    if (
        df.empty
        or not x_col
        or not y_col
        or not size_col
        or not cat_col
        or any(c not in df.columns for c in (x_col, y_col, size_col, cat_col))
    ):
        return _empty_figure("Multi-Variable Bubble Chart", "No records match the current filters.", figsize)

    grouped = (
        df.dropna(subset=[x_col, y_col, size_col, cat_col])
        .groupby(cat_col, as_index=False)
        .agg(
            x_mean=(x_col, "mean"),
            y_mean=(y_col, "mean"),
            size_mean=(size_col, "mean"),
            count=(cat_col, "size"),
        )
        .sort_values("count", ascending=False)
        .head(14)
    )
    if len(grouped) < 2:
        return _empty_figure(
            "Multi-Variable Bubble Chart",
            "Need at least 2 distinct groups to compare in bubble view.",
            figsize,
        )

    fig, ax = plt.subplots(figsize=figsize)
    s_vals = grouped["size_mean"].to_numpy(dtype=float)
    s_min, s_max = float(s_vals.min()), float(s_vals.max())
    if s_max > s_min:
        sizes = 180 + ((s_vals - s_min) / (s_max - s_min)) * 950
    else:
        sizes = np.full_like(s_vals, 420.0)

    for idx, (_, row) in enumerate(grouped.iterrows()):
        color = PALETTE[idx % len(PALETTE)]
        ax.scatter(
            row["x_mean"],
            row["y_mean"],
            s=sizes[idx],
            color=color,
            alpha=0.72,
            edgecolors="#FFFFFF",
            linewidth=1.5,
        )
        # Uniform-size legend entry
        ax.scatter([], [], s=85, color=color, alpha=0.85, label=f"{row[cat_col]} (n={int(row['count']):,})")

    # Non-overlapping annotations with slight alternating vertical offsets
    y_span = float(grouped["y_mean"].max() - grouped["y_mean"].min()) or 1.0
    for idx, (_, row) in enumerate(grouped.iterrows()):
        offset = (0.032 * y_span) if idx % 2 == 0 else (-0.042 * y_span)
        ax.annotate(
            str(row[cat_col]),
            (row["x_mean"], row["y_mean"] + offset),
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    ax.set_xlabel(f"Mean {_format_label(x_col)}")
    ax.set_ylabel(f"Mean {_format_label(y_col)}")
    ax.legend(
        title=f"{_format_label(cat_col)} (bubble = {_format_label(size_col)})",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        fontsize=8.2,
        title_fontsize=8.8,
    )
    sns.despine(ax=ax, top=True, right=True)
    _finalize_title(
        ax,
        f"Group Profile: {_format_label(y_col)} vs. {_format_label(x_col)}",
        f"Bubble area scaled by mean {_format_label(size_col)} across top groups",
    )
    fig.tight_layout()
    return fig
