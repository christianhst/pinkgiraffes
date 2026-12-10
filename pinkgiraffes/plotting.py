"""Shared period markers, figure exports and analysis plots."""

import matplotlib.pyplot as plt
import numpy as np

from .config import NO_FANS, OUTPUTS, VAR_SEASON


def mark_periods(seasons, ax=None, tick_every=1, legend=True):
    ax = ax if ax is not None else plt.gca()
    seasons = list(seasons)
    if VAR_SEASON in seasons:
        ax.axvline(seasons.index(VAR_SEASON) - 0.5, color="grey", linestyle="--", label="VAR introduced")
    if NO_FANS in seasons:
        index = seasons.index(NO_FANS)
        ax.axvspan(index - 0.5, index + 0.5, color="grey", alpha=0.2, label="No fans (COVID)")
    ax.set_xticks(range(len(seasons)))
    ax.set_xticklabels([s if i % tick_every == 0 else "" for i, s in enumerate(seasons)], rotation=90)
    if legend:
        ax.legend()
    return ax


def save_figure(name, fig=None):
    fig = fig if fig is not None else plt.gcf()
    folder = OUTPUTS / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{extension}", bbox_inches="tight", dpi=180)


def save_table(table, name, index=True):
    folder = OUTPUTS / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{name}.csv", index=index)


def pca_plot(ax, profiles, model, points, title):
    ax.scatter(points[:, 0], points[:, 1], color="steelblue")
    for name, x, y in zip(profiles.index, points[:, 0], points[:, 1]):
        ax.annotate(name, (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
    for feature, (x, y) in zip(profiles.columns, model.components_.T):
        ax.arrow(0, 0, x * 2.5, y * 2.5, color="red", width=0.012, head_width=0.07)
        ax.text(x * 2.7, y * 2.7, feature, color="red", fontsize=9)
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set(title=title, xlabel=f"PC1 ({model.explained_variance_ratio_[0]:.0%})",
           ylabel=f"PC2 ({model.explained_variance_ratio_[1]:.0%})")


def timeline_plot(summary):
    panels = [
        ("(a) Cards per foul", ["Home cards per foul", "Away cards per foul"]),
        ("(b) Card gap (away - home, per match)", ["Card gap (away - home, per match)"]),
        ("(c) Foul gap (away - home, per match)", ["Foul gap (away - home, per match)"]),
        ("(d) Matches with a red card (%)", ["Matches with a red (%)"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    for ax, (title, cols) in zip(axes.flat, panels):
        for col in cols:
            ax.plot(range(len(summary)), summary[col], marker="o", markersize=3, label=col.replace(" cards per foul", ""))
        ax.set_title(title, fontsize=11)
        mark_periods(summary.index, ax, tick_every=3, legend=False)
        if "gap" in cols[0]:
            ax.axhline(0, color="black", linewidth=0.5)
        if len(cols) > 1:
            ax.legend(handles=ax.get_lines()[:len(cols)], fontsize=8)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    keep = [i for i, label in enumerate(labels) if label in ("VAR introduced", "No fans (COVID)")]
    fig.legend([handles[i] for i in keep], [labels[i] for i in keep], loc="outside lower center", ncol=2)
    return fig


def plot_rowdiness(changes, columns, title, ylabel):
    """Reuse the same home/away scatter and trend layout for all outcomes."""
    fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
    for venue, column, color, marker, offset in [
        ("Home", columns[0], "#3274A1", "o", -0.035),
        ("Away", columns[1], "#E1812C", "^", 0.035),
    ]:
        x, y = changes["Agreed label"] + offset, changes[column]
        ax.scatter(x, y, color=color, marker=marker, edgecolor="white", label=venue)
        valid = x.notna() & y.notna()
        if x[valid].nunique() > 1:
            slope, intercept = np.polyfit(x[valid], y[valid], 1)
            line = np.linspace(x[valid].min(), x[valid].max(), 100)
            ax.plot(line, slope * line + intercept, color=color, linestyle="-" if venue == "Home" else "--")
        for team, xpos, ypos in zip(changes["Team"], x, y):
            ax.annotate(team, (xpos, ypos), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set(title=title, xlabel="Fan rowdiness", ylabel=ylabel)
    ax.set_xticks(range(4), ["0 Calm", "1 Moderate", "2 Engaging", "3 Rowdy"])
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    return fig
