"""Optional Wikidata stadium-distance exploration; never modifies annotations."""

import numpy as np
import pandas as pd
import requests
from scipy.stats import pearsonr, spearmanr

from .config import DATA, RAW
from .data import join_annotations
from .metrics import holm

STADIUMS = RAW / "stadiums.csv"
SNAPSHOT = DATA / "external" / "stadiums_wikidata.csv"
QUERY = """
SELECT DISTINCT ?clubLabel ?lat ?lon WHERE {
  ?season wdt:P3450 wd:Q9448; wdt:P1923 ?club.
  ?club wdt:P115 ?stadium.
  ?stadium p:P625/psv:P625 [wikibase:geoLatitude ?lat; wikibase:geoLongitude ?lon].
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""


def load_stadiums(refresh=False):
    """Use the original notebook snapshot unless an explicit refresh is requested."""
    if not refresh:
        return pd.read_csv(STADIUMS if STADIUMS.exists() else SNAPSHOT)
    response = requests.get(
        "https://query.wikidata.org/sparql", params={"query": QUERY, "format": "json"},
        headers={"User-Agent": "DataInTheWildProject/1.0 (ITU student project)"}, timeout=90,
    )
    response.raise_for_status()
    rows = response.json()["results"]["bindings"]
    result = pd.DataFrame([{k: v["value"] for k, v in row.items()} for row in rows])
    result[["lat", "lon"]] = result[["lat", "lon"]].astype(float)
    RAW.mkdir(parents=True, exist_ok=True)
    result.to_csv(STADIUMS, index=False)
    return result


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def travel_distances(df, stadiums):
    aliases = {"Man United": "Manchester United", "Man City": "Manchester City", "Wolves": "Wolverhampton",
               "Nott'm Forest": "Nottingham Forest", "QPR": "Queens Park Rangers"}
    coords = {}
    for team in sorted(set(df["HomeTeam"]) | set(df["AwayTeam"])):
        candidates = stadiums[stadiums["clubLabel"].str.contains(aliases.get(team, team), regex=False)]
        if candidates.empty:
            raise ValueError(f"No stadium for {team}; inspect data/raw/stadiums.csv")
        # Preserve the original notebook's first matching stadium convention.
        coords[team] = candidates.iloc[0]
    result = df.copy()
    result["Travel km"] = haversine(
        result["HomeTeam"].map(lambda t: float(coords[t]["lat"])),
        result["HomeTeam"].map(lambda t: float(coords[t]["lon"])),
        result["AwayTeam"].map(lambda t: float(coords[t]["lat"])),
        result["AwayTeam"].map(lambda t: float(coords[t]["lon"])),
    )
    return result


def team_distances(df):
    result = df.groupby("AwayTeam")["Travel km"].agg(
        away_matches="size", average_away_distance_km="mean", median_away_distance_km="median"
    ).reset_index().rename(columns={"AwayTeam": "Team"})
    return join_annotations(result, "Team")


def distance_correlations(teams):
    rows = []
    for column in ("average_away_distance_km", "median_away_distance_km"):
        spearman = spearmanr(teams["Agreed label"], teams[column])
        pearson = pearsonr(teams["Agreed label"], teams[column])
        rows.append({"Distance measure": column, "Spearman rho": spearman.statistic,
                     "Spearman p": spearman.pvalue, "Pearson r": pearson.statistic, "Pearson p": pearson.pvalue})
    result = pd.DataFrame(rows)
    result["Spearman p (Holm)"] = holm(result["Spearman p"])
    result["Significant at 5%?"] = result["Spearman p (Holm)"] < 0.05
    return result
