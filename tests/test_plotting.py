"""Checks for report captions, label handling and figure export safety."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import Bbox

from pinkgiraffes.config import REPORT_FIGURES
from pinkgiraffes.plotting import (
    collapse_overlapping_labels, embedding_labels, export_report_figures, plot_rowdiness,
)


class LabelTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_referee_labels_require_extreme_positions_in_both_embeddings(self):
        names = ["A", "B", "C", "D"]
        pca = np.array([[5, 0], [4, 0], [0, 3], [0, 2]], dtype=float)
        tsne = np.array([[0, 0], [9, 0], [-10, 0], [1, 0]], dtype=float)
        self.assertEqual(embedding_labels(names, pca, tsne, k=2), {"B"})
        self.assertEqual(embedding_labels(names, pca, tsne + 1000, k=2), {"B"})

    def test_overlap_counts_merge_groups_connected_by_a_third_label(self):
        fig = plt.figure()
        labels = []
        for name, extents in [("Arsenal", (0, 0, 10, 10)),
                              ("Chelsea", (20, 0, 30, 10)),
                              ("Liverpool", (8, 0, 22, 10))]:
            label = Mock()
            label.get_text.return_value = name
            label.get_window_extent.return_value = Bbox.from_extents(*extents)
            labels.append(label)
        groups = collapse_overlapping_labels(fig, labels, padding=0)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 3)
        labels[0].set_text.assert_called_once_with("Arsenal (3)")
        labels[1].remove.assert_called_once()
        labels[2].remove.assert_called_once()

    def test_grouping_keeps_every_data_point_and_restores_plot_style(self):
        data = pd.DataFrame({
            "Team": ["Arsenal", "Chelsea", "Liverpool"], "Agreed label": [1, 1, 3],
            "home": [0, 0, 2], "away": [10, 10, 12],
        })
        fontsize = plt.rcParams["font.size"]
        fig = plot_rowdiness(data, ["home", "away"], None, "Change")
        ax = fig.axes[0]
        self.assertEqual([len(c.get_offsets()) for c in ax.collections], [3, 3])
        self.assertEqual([t.get_text() for t in ax.texts].count("Arsenal (2)"), 2)
        self.assertNotIn("Chelsea", [t.get_text() for t in ax.texts])
        self.assertEqual(len([line for line in ax.lines if len(line.get_xdata()) == 100]), 2)
        self.assertEqual(plt.rcParams["font.size"], fontsize)


class ExportTests(unittest.TestCase):
    def test_report_exports_back_up_existing_plots_and_preserve_static_flowchart(self):
        with tempfile.TemporaryDirectory() as temp:
            source, destination, backups = [Path(temp) / name for name in ("generated", "report", "backups")]
            for name in REPORT_FIGURES:
                for extension in ("png", "pdf"):
                    path = source / f"{name}.{extension}"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(f"generated {name}.{extension}".encode())
            destination.mkdir()
            old = destination / "home_win_rate.png"
            old.write_bytes(b"previous plot")
            flowchart = destination / "data_sources_flowchart.png"
            flowchart.write_bytes(b"manual flowchart")
            backup = export_report_figures(source, destination, backups)
            self.assertEqual((backup / old.name).read_bytes(), b"previous plot")
            for path in source.rglob("*.*"):
                self.assertEqual(path.read_bytes(), (destination / path.relative_to(source)).read_bytes())
            self.assertEqual(flowchart.read_bytes(), b"manual flowchart")
            self.assertIsNone(export_report_figures(source, destination, backups))

    def test_missing_exports_fail_before_replacing_any_report_files(self):
        with tempfile.TemporaryDirectory() as temp:
            source, destination = Path(temp) / "generated", Path(temp) / "report"
            source.mkdir()
            destination.mkdir()
            (destination / "home_win_rate.png").write_bytes(b"previous plot")
            with self.assertRaises(FileNotFoundError):
                export_report_figures(source, destination, Path(temp) / "backups")
            self.assertEqual((destination / "home_win_rate.png").read_bytes(), b"previous plot")
            self.assertFalse((Path(temp) / "backups").exists())


if __name__ == "__main__":
    unittest.main()
