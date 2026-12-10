"""Regression checks for the shared transformations and statistical definitions."""

import unittest

import numpy as np
import pandas as pd

from pinkgiraffes.data import add_features, clean_matches, clean_referee, load_annotations
from pinkgiraffes.config import ANNOTATION_WORKBOOK, TEAM_NAMES
from pinkgiraffes.embeddings import referee_profiles
from pinkgiraffes.metrics import bootstrap_periods, holm, metrics, permutation_comparisons, to_arrays
from pinkgiraffes.rowdiness import discipline_changes
from pinkgiraffes.travel import haversine


def sample_matches():
    # Unequal foul totals distinguish a ratio of sums from a mean of ratios.
    rows = []
    for season in ["2014/15", "2019/20", "2020/21", "2021/22"]:
        for home, away, hf, af, hy, ay in [
            ("Arsenal", "Chelsea", 2, 20, 1, 2),
            ("Chelsea", "Arsenal", 18, 10, 3, 1),
        ]:
            rows.append({
                "Date": f"01/09/{season[:4]}", "Season": season, "HomeTeam": home, "AwayTeam": away,
                "League": "Premier League", "Referee": "Mike Dean", "FT Result": "H",
                "H Fouls": hf, "A Fouls": af, "H Yellow": hy, "A Yellow": ay, "H Red": 0, "A Red": 0,
            })
    return pd.DataFrame(rows)


class PreparationTests(unittest.TestCase):
    def test_referee_variants(self):
        for name in [" M Dean", "Mike Dean", "Dean, M. L"]:
            self.assertEqual(clean_referee(name), "M Dean")
        self.assertEqual(clean_referee("D Ellaray"), "D Elleray")

    def test_filter_names_features_and_periods(self):
        raw = sample_matches()
        old = raw.iloc[[0]].assign(Season="1999/00", Referee=None)
        raw.loc[0, "HomeTeam"] = "Ipswich Town"
        result = clean_matches(pd.concat([old, raw], ignore_index=True))
        self.assertEqual(len(result), 8)
        self.assertEqual(result.iloc[0]["HomeTeam"], "Ipswich")
        self.assertEqual(result["Period"].tolist(), ["A", "A", "B", "B", "C", "C", "D", "D"])
        np.testing.assert_array_equal(result["H Cards"], result["H Yellow"] + result["H Red"])

    def test_invalid_inputs_fail_instead_of_silently_changing_sample(self):
        raw = sample_matches()
        raw.loc[0, "H Fouls"] = np.nan
        with self.assertRaisesRegex(ValueError, "Missing required"):
            clean_matches(raw)
        raw = sample_matches().assign(League="Championship")
        with self.assertRaisesRegex(ValueError, "Premier League"):
            clean_matches(raw)

    def test_committed_annotation_medians(self):
        labels = load_annotations()
        self.assertEqual(len(labels), 46)
        self.assertTrue(labels["team"].is_unique)

    def test_workbook_ratings_and_labels_match_machine_readable_csv(self):
        workbook = pd.read_excel(ANNOTATION_WORKBOOK, sheet_name="Team List")
        workbook = workbook[pd.to_numeric(workbook["Agreed label"], errors="coerce").notna()].copy()
        workbook["Team"] = workbook["Team"].replace(TEAM_NAMES)
        workbook = workbook.set_index("Team").sort_index()
        labels = load_annotations().set_index("team").sort_index()
        columns = [("agreed_label", "Agreed label")]
        columns += [(f"a{i}", col) for i, col in enumerate(
            [c for c in workbook.columns if c.startswith("Annotator ")], start=1
        )]
        self.assertEqual(len(columns), 6)
        for csv_column, workbook_column in columns:
            pd.testing.assert_series_equal(
                labels[csv_column], pd.to_numeric(workbook[workbook_column]),
                check_dtype=False, check_names=False,
            )


class AnalysisTests(unittest.TestCase):
    def test_cards_per_foul_uses_ratio_of_totals(self):
        data = clean_matches(sample_matches()).iloc[:2]
        values = metrics(to_arrays(data))
        self.assertAlmostEqual(values[4], 4 / 20)
        self.assertAlmostEqual(values[5], 3 / 30)
        self.assertAlmostEqual(values[6], -0.1)

    def test_holm_preserves_input_order_and_is_monotone(self):
        np.testing.assert_allclose(holm([0.04, 0.001, 0.03]), [0.06, 0.003, 0.06])

    def test_season_adjustment_removes_season_levels(self):
        data = clean_matches(sample_matches())
        profiles = referee_profiles(data, min_matches=1)
        np.testing.assert_allclose(profiles.to_numpy(), 0, atol=1e-14)

    def test_changes_subtract_league_venue_mean_before_differencing(self):
        data = clean_matches(sample_matches())
        # All 2020/21 home teams get two extra yellows. The common increase must cancel.
        data.loc[data["Season"] == "2020/21", "H Yellow"] += 2
        data = add_features(data)
        result = discipline_changes(data)
        self.assertEqual(len(result), 2)
        for column in ["Difference_Home_Yellow", "Difference_Away_Yellow"]:
            np.testing.assert_allclose(result[column], 0)

    def test_resampling_is_reproducible_and_rngs_are_independent(self):
        data = clean_matches(sample_matches())
        before = permutation_comparisons(data, n_perm=12)
        first = bootstrap_periods(data, n_boot=12)
        after = permutation_comparisons(data, n_perm=12)
        pd.testing.assert_frame_equal(before, after)
        for a, b in zip(first, bootstrap_periods(data, n_boot=12)):
            pd.testing.assert_frame_equal(a, b)

    def test_haversine_zero_symmetry_and_quarter_circumference(self):
        self.assertEqual(haversine(51, 0, 51, 0), 0)
        self.assertAlmostEqual(haversine(0, 0, 0, 90), 6371 * np.pi / 2)
        self.assertAlmostEqual(haversine(51, 0, 54, -2), haversine(54, -2, 51, 0))


if __name__ == "__main__":
    unittest.main()
