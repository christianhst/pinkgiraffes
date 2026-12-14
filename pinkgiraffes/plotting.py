"""Shared period markers, figure exports and analysis plots."""

import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

from .config import NO_FANS, OUTPUTS, REPORT_FIGURES, ROOT, VAR_SEASON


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
    target = OUTPUTS / "figures" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(target.with_suffix(f".{extension}"), bbox_inches="tight", dpi=180)


def export_report_figures(source=None, destination=None, backup_root=None):
    """Copy the report's nine generated plots, backing up replaced files first."""
    source = Path(source) if source is not None else OUTPUTS / "figures"
    destination = Path(destination) if destination is not None else ROOT / "figures"
    backup_root = Path(backup_root) if backup_root is not None else OUTPUTS / "figure_backups"
    names = [f"{name}.{extension}" for name in REPORT_FIGURES for extension in ("png", "pdf")]
    missing = [name for name in names if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Run the analysis notebooks first; missing figure exports: {missing}")
    changed = [name for name in names if not (destination / name).exists()
               or (source / name).read_bytes() != (destination / name).read_bytes()]
    backup = None
    existing = [name for name in changed if (destination / name).exists()]
    if existing:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = backup_root / stamp
        for name in existing:
            target = backup / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destination / name, target)
    for name in changed:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
    return backup


def save_table(table, name, index=True):
    folder = OUTPUTS / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{name}.csv", index=index)


def pca_plot(ax, profiles, model, points, title, labels=None, offsets=None, club=False):
    ax.scatter(points[:, 0], points[:, 1], color="steelblue")
    labels = set(profiles.index) if labels is None else set(labels)
    offsets = offsets or {}
    for name, x, y in zip(profiles.index, points[:, 0], points[:, 1]):
        if name in labels:
            dx, dy = offsets.get(name, (3, 3))
            ax.annotate(name, (x, y), fontsize=8 if club else 10, xytext=(dx, dy),
                        textcoords="offset points", ha="right" if dx < 0 else "left",
                        va="top" if dy < 0 else "bottom")
    for feature, (x, y) in zip(profiles.columns, model.components_.T):
        ax.arrow(0, 0, x * 2.5, y * 2.5, color="red", width=0.015, head_width=0.08)
        style = dict(color="red", fontsize=10, fontweight="bold",
                     bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1))
        if club:
            above = feature in ("Cards", "Card gap")
            ax.annotate(feature, (x * 2.5, y * 2.5),
                        xytext=(4 * np.sign(x), 4 * np.sign(y)), textcoords="offset points",
                        ha="center" if above else ("left" if x > 0 else "right"),
                        va=("bottom" if y > 0 else "top") if above else "center", **style)
        else:
            ax.text(x * 2.8, y * 2.8, feature, **style)
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set(title=title, xlabel=f"PC1 ({model.explained_variance_ratio_[0]:.0%} of variance)",
           ylabel=f"PC2 ({model.explained_variance_ratio_[1]:.0%} of variance)")


def embedding_labels(names, pca_points, tsne_points, k=12):
    """Name only points among the k farthest from the centre in both embeddings."""
    pca_radius = np.linalg.norm(pca_points, axis=1)
    tsne_radius = np.linalg.norm(tsne_points - tsne_points.mean(axis=0), axis=1)
    pca_far = np.argsort(-pca_radius, kind="stable")[:k]
    tsne_far = np.argsort(-tsne_radius, kind="stable")[:k]
    return {names[i] for i in set(pca_far) & set(tsne_far)}


def referee_embedding_figure(profiles, model, pca_points, tsne_points):
    labels = embedding_labels(profiles.index, pca_points, tsne_points)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    pca_plot(ax1, profiles, model, pca_points, "Referees: PCA", labels=labels)
    scatter = ax2.scatter(tsne_points[:, 0], tsne_points[:, 1], c=profiles["Card gap"],
                          cmap="viridis", edgecolor="black", linewidth=0.5)
    for name, x, y in zip(profiles.index, tsne_points[:, 0], tsne_points[:, 1]):
        if name in labels:
            offset = (3, -12) if name == "J Gillett" else (3, 3)
            ax2.annotate(name, (x, y), fontsize=10, xytext=offset, textcoords="offset points")
    ax2.set(title="Referees: t-SNE", xlabel="Dimension 1", ylabel="Dimension 2")
    fig.colorbar(scatter, ax=ax2, label="Card gap")
    return fig


def club_pca_figure(profiles, model, points):
    far = np.argsort(-np.linalg.norm(points, axis=1), kind="stable")[:15]
    offsets = {"Chelsea": (-3, 3), "Arsenal": (3, -3), "Watford": (3, -3), "Tottenham": (3, -3)}
    fig, ax = plt.subplots(figsize=(6, 5))
    pca_plot(ax, profiles, model, points, "Clubs: PCA", labels=profiles.index[far], offsets=offsets, club=True)
    fig.tight_layout()
    return fig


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


def collapse_overlapping_labels(fig, labels, padding=3):
    """Keep one label per connected group of overlapping boxes and append its count."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    groups = []
    for label in labels:
        box = label.get_window_extent(renderer=renderer)
        box = Bbox.from_extents(box.x0 - padding, box.y0 - padding, box.x1 + padding, box.y1 + padding)
        overlapping = [g for g in groups if any(box.overlaps(b) for b in g["boxes"])]
        if not overlapping:
            groups.append({"labels": [label], "boxes": [box]})
            continue
        group = overlapping[0]
        group["labels"].append(label)
        group["boxes"].append(box)
        for other in overlapping[1:]:
            group["labels"].extend(other["labels"])
            group["boxes"].extend(other["boxes"])
            groups.remove(other)
    for group in groups:
        representative, *hidden = group["labels"]
        if hidden:
            representative.set_text(f"{representative.get_text()} ({len(group['labels'])})")
        for label in hidden:
            label.remove()
    return [group["labels"] for group in groups]


def plot_rowdiness(changes, columns, title, ylabel, category_ticks=False):
    """Report layout with home/away trends and counts for overlapping team labels."""
    style = {
        "font.family": "DejaVu Sans", "font.size": 14,
        "axes.titlesize": 17, "axes.titleweight": "bold", "axes.labelsize": 30,
        "axes.labelcolor": "#333333", "xtick.labelsize": 22, "ytick.labelsize": 22,
        "legend.fontsize": 20, "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#D5DCE5", "axes.linewidth": 0.9,
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(17, 10))
        labels, legend = [], []
        for venue, column, color, marker, offset in [
            ("Home", columns[0], "#3274A1", "o", -0.035),
            ("Away", columns[1], "#E1812C", "^", 0.035),
        ]:
            x, y = changes["Agreed label"] + offset, changes[column]
            ax.scatter(x, y, color=color, marker=marker, edgecolor="white", s=115,
                       alpha=0.88, linewidths=1.1, zorder=3)
            valid = np.isfinite(x) & np.isfinite(y)
            linestyle = "-" if venue == "Home" else "--"
            if x[valid].nunique() > 1:
                slope, intercept = np.polyfit(x[valid], y[valid], 1)
                line = np.linspace(x[valid].min(), x[valid].max(), 100)
                ax.plot(line, slope * line + intercept, color=color, linestyle=linestyle,
                        linewidth=2.5, alpha=0.9, zorder=2)
            for team, xpos, ypos in zip(changes["Team"], x, y):
                if not np.isfinite(xpos) or not np.isfinite(ypos):
                    continue
                labels.append(ax.annotate(
                    team, (xpos, ypos), fontsize=19, xytext=(-9 if venue == "Home" else 9, 0),
                    textcoords="offset points", ha="right" if venue == "Home" else "left",
                    va="center", color="#303846", fontweight="medium", zorder=4,
                ))
            legend.append(Line2D([0], [0], color=color, marker=marker, markeredgecolor="white",
                                 markersize=9, linewidth=2.5, linestyle=linestyle, label=f"{venue} + regression"))
        ax.axhline(0, color="#596579", linestyle=(0, (5, 4)), linewidth=1.3, alpha=0.85, zorder=1)
        if title:
            ax.set_title(title)
        ax.set_xlabel("Fanbase rowdiness agreement score", labelpad=12)
        ax.set_ylabel(ylabel, labelpad=12)
        if category_ticks:
            ax.set_xticks(range(4), ["Calm", "Moderate", "Engaging", "Rowdy"])
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
        ax.grid(axis="y", color="#DCE2EA", linewidth=0.8, alpha=0.75, zorder=0)
        ax.grid(axis="x", color="#E8ECF2", linestyle=":", linewidth=0.7, alpha=0.7, zorder=0)
        ax.tick_params(axis="both", colors="#596579", length=4, width=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(handles=legend, loc="upper right", frameon=True, fancybox=True,
                  framealpha=0.95, edgecolor="#DCE2EA", borderpad=0.8, handletextpad=0.7)
        ax.margins(x=0.13, y=0.14)
        fig.tight_layout()
        # Home labels are encountered first and represent any cross-venue overlap.
        collapse_overlapping_labels(fig, labels)
    return fig
