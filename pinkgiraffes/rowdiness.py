"""Fan rowdiness analyses, with one shared team/venue comparison."""

import numpy as np
import pandas as pd

from .config import NO_FANS, VAR_SEASON
from .data import join_annotations
from .metrics import holm

CARD_OUTCOMES = [f"Difference_{venue}_{metric}" for metric in ("Yellow", "Red", "Total Cards") for venue in ("Home", "Away")]
SCORE_OUTCOMES = ["Difference_Home_Weighted Score", "Difference_Away_Weighted Score"]


def venue_matches(df):
    """One observation per team and venue for the two comparison seasons."""
    data = df[df["Season"].isin([VAR_SEASON, NO_FANS])]
    parts = []
    for venue, prefix, team in [("Home", "H", "HomeTeam"), ("Away", "A", "AwayTeam")]:
        columns = ["League", "Season", team, f"{prefix} Fouls", f"{prefix} Yellow", f"{prefix} Red"]
        part = data[columns].copy()
        part.columns = ["League", "Season", "Team", "Fouls", "Yellow", "Red"]
        part["Venue"] = venue
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    result["Total Cards"] = result["Yellow"] + result["Red"]
    result["Weighted Score"] = result["Fouls"] + 2 * result["Yellow"] + 3 * result["Red"]
    return result


def discipline_changes(df):
    """2020/21 minus 2019/20, after subtracting each league/season/venue mean."""
    matches = venue_matches(df)
    measures = ["Yellow", "Red", "Total Cards", "Weighted Score"]
    keys = ["League", "Season", "Venue"]
    team = matches.groupby([*keys, "Team"])[measures].mean().reset_index()
    league = matches.groupby(keys)[measures].mean().reset_index()
    relative = team.merge(league, on=keys, suffixes=("", "_League"), validate="many_to_one")
    relative[measures] = relative[measures].to_numpy() - relative[[m + "_League" for m in measures]].to_numpy()
    wide = relative.pivot(index=["League", "Season", "Team"], columns="Venue", values=measures)
    wide.columns = [f"{venue}_{metric}" for metric, venue in wide.columns]
    wide = wide.reset_index()
    first = wide[wide["Season"] == VAR_SEASON].drop(columns="Season")
    second = wide[wide["Season"] == NO_FANS].drop(columns="Season")
    changes = first.merge(second, on=["League", "Team"], suffixes=("_19", "_20"), validate="one_to_one")
    for column in [f"{venue}_{metric}" for metric in measures for venue in ("Home", "Away")]:
        changes[f"Difference_{column}"] = changes[f"{column}_20"] - changes[f"{column}_19"]
    return join_annotations(changes, "Team")


def home_win_changes(df):
    table = df[df["Season"].isin([VAR_SEASON, NO_FANS])].groupby(["HomeTeam", "Season"])["Home win"].mean().unstack() * 100
    table = table.dropna().reset_index().rename(columns={"HomeTeam": "Team"})
    table["Difference"] = table[NO_FANS] - table[VAR_SEASON]
    return join_annotations(table, "Team")


def regress_changes(changes, outcomes):
    """OLS with HC3 errors and Holm correction within the supplied outcome family."""
    import statsmodels.formula.api as smf

    data = changes.rename(columns={"Agreed label": "Rowdiness"})
    results = []
    for outcome in outcomes:
        subset = data[["League", "Team", "Rowdiness", outcome]].dropna()
        model = smf.ols(f'Q("{outcome}") ~ Rowdiness + C(League)', data=subset).fit(cov_type="HC3")
        interval = model.conf_int().loc["Rowdiness"]
        results.append({
            "Outcome": outcome, "Coefficient": model.params["Rowdiness"],
            "P-value": model.pvalues["Rowdiness"], "R-squared": model.rsquared,
            "Observations": int(model.nobs), "CI Lower": interval.iloc[0], "CI Upper": interval.iloc[1],
        })
    result = pd.DataFrame(results)
    result["Adjusted P-value"] = holm(result["P-value"])
    result["Significant"] = result["Adjusted P-value"] < 0.05
    return result


def home_card_tests(df, changes):
    """Categorical rowdiness tests with season effects and errors clustered by club."""
    import statsmodels.formula.api as smf

    data = df[df["Season"].isin([VAR_SEASON, NO_FANS])].copy()
    # Preserve the original restriction to clubs present in both comparison seasons.
    data = data[data["HomeTeam"].isin(changes["Team"])]
    data = join_annotations(data, "HomeTeam")
    results = []
    for outcome in ["H Yellow", "H Red", "H Cards"]:
        model = smf.ols(f'Q("{outcome}") ~ C(Q("Agreed label")) + C(Season)', data=data).fit(
            cov_type="cluster", cov_kwds={"groups": data["HomeTeam"]}
        )
        indices = [i for i, term in enumerate(model.params.index) if "Agreed label" in term]
        restrictions = np.eye(len(model.params))[indices]
        test = model.f_test(restrictions)
        results.append({"Card Type": outcome, "Joint P-value": float(test.pvalue),
                        "Observations": int(model.nobs), "R-squared": model.rsquared})
    result = pd.DataFrame(results)
    result["Holm Adjusted P-value"] = holm(result["Joint P-value"])
    result["Significant"] = result["Holm Adjusted P-value"] < 0.05
    descriptive = data.groupby("Agreed label")[["H Yellow", "H Red", "H Cards"]].agg(["mean", "std", "count"])
    return descriptive, result
