"""Download once, validate inputs, and prepare the common match table."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    ANNOTATIONS, DATASET, MATCHES, MIN_SEASON, NO_FANS, PRE_START,
    PROCESSED, RAW, TEAM_NAMES, VAR_SEASON,
)

COUNTS = [f"{side} {metric}" for side in ("H", "A") for metric in ("Fouls", "Yellow", "Red")]
REQUIRED = ["Date", "Season", "HomeTeam", "AwayTeam", "FT Result", "Referee", "League", *COUNTS]


def clean_referee(name):
    """Normalize the name variants used in the original notebooks."""
    name = name.strip().replace("Ellaray", "Elleray")
    if "," in name:
        surname, first = name.split(",", 1)
        name = first + " " + surname
    parts = name.split()
    if not parts:
        raise ValueError("Empty referee name")
    return parts[0][0].upper() + " " + parts[-1]


def add_features(df, pre_start=PRE_START):
    """Create discipline totals, win indicators and the four season periods."""
    df = df.copy()
    for side in ("H", "A"):
        df[f"{side} Cards"] = df[f"{side} Yellow"] + df[f"{side} Red"]
    for metric in ("Yellow", "Red", "Fouls"):
        df[metric] = df[f"H {metric}"] + df[f"A {metric}"]
    df["Card gap"] = df["A Cards"] - df["H Cards"]
    df["Home win"] = (df["FT Result"] == "H").astype(int)
    df["Away win"] = (df["FT Result"] == "A").astype(int)
    df["Weighted Referee Score"] = (
        df["H Fouls"] + 2 * df["H Yellow"] + 3 * df["H Red"]
        - df["A Fouls"] - 2 * df["A Yellow"] - 3 * df["A Red"]
    )
    df["Period"] = np.select(
        [(df["Season"] >= pre_start) & (df["Season"] < VAR_SEASON),
         df["Season"] == VAR_SEASON, df["Season"] == NO_FANS, df["Season"] > NO_FANS],
        ["A", "B", "C", "D"], default="",
    )
    return df


def clean_matches(raw):
    missing = sorted(set(REQUIRED) - set(raw.columns))
    if missing:
        raise ValueError(f"Match CSV is missing columns: {missing}")
    df = raw.loc[raw["Season"].astype(str) >= MIN_SEASON].copy()
    if df.empty:
        raise ValueError(f"No matches from {MIN_SEASON} onwards")
    if set(df["League"].dropna()) != {"Premier League"} or df["League"].isna().any():
        raise ValueError("Expected Premier League matches only; check the input dataset")
    if df[REQUIRED].isna().any().any():
        raise ValueError("Missing required match values; inspect the input before analysis")
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="raise")
    df[COUNTS] = df[COUNTS].apply(pd.to_numeric, errors="raise")
    if (df[COUNTS] < 0).any().any():
        raise ValueError("Foul and card counts cannot be negative")
    if not df["FT Result"].isin(["H", "D", "A"]).all():
        raise ValueError("Unknown full-time result")
    for col in ("HomeTeam", "AwayTeam"):
        df[col] = df[col].str.strip().replace(TEAM_NAMES)
    df["Referee"] = df["Referee"].apply(clean_referee)
    return add_features(df)


def load_annotations(path=ANNOTATIONS):
    """Use the committed CSV as the machine-readable source of rowdiness labels."""
    labels = pd.read_csv(path, keep_default_na=False)
    labels["team"] = labels["team"].str.strip().replace(TEAM_NAMES)
    ratings = ["a1", "a2", "a3", "a4", "a5"]
    for col in [*ratings, "agreed_label"]:
        labels[col] = pd.to_numeric(labels[col], errors="raise")
        if not labels[col].isin(range(4)).all():
            raise ValueError(f"Invalid annotation score in {col}")
    if labels["team"].duplicated().any():
        raise ValueError("Duplicate teams in annotation CSV")
    if not labels[ratings].median(axis=1).eq(labels["agreed_label"]).all():
        raise ValueError("Agreed labels must equal the median of the five ratings")
    return labels


def join_annotations(frame, team_column):
    labels = load_annotations()[["team", "agreed_label"]].rename(
        columns={"team": team_column, "agreed_label": "Agreed label"}
    )
    joined = frame.merge(labels, on=team_column, how="left", validate="many_to_one")
    if joined["Agreed label"].isna().any():
        missing = joined.loc[joined["Agreed label"].isna(), team_column].unique().tolist()
        raise ValueError(f"Teams missing rowdiness annotations: {missing}")
    return joined


def prepare(match_csv=None):
    """Cache a pinned Kaggle release (or a supplied CSV) and record input hashes."""
    target = RAW / "england_matches.csv"
    if match_csv is not None:
        source = Path(match_csv).resolve(strict=True)
        origin = str(source)
    elif target.exists():
        source, origin = target, "existing data/raw/england_matches.csv"
    else:
        import kagglehub
        folder = Path(kagglehub.dataset_download(DATASET))
        candidates = [p for p in folder.rglob("*.csv") if p.stem.replace("_", " ").lower() == "england csv"]
        if len(candidates) != 1:
            raise FileNotFoundError(f"Expected one England CSV in {folder}, found {len(candidates)}")
        source, origin = candidates[0], DATASET
    df = clean_matches(pd.read_csv(source))
    join_annotations(pd.DataFrame({"team": pd.unique(df[["HomeTeam", "AwayTeam"]].values.ravel())}), "team")
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
    df.to_csv(MATCHES, index=False)
    manifest = {
        "source": origin, "default_dataset": DATASET,
        "raw_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "annotations_sha256": hashlib.sha256(ANNOTATIONS.read_bytes()).hexdigest(),
        "rows": len(df), "first_date": str(df["Date"].min().date()),
        "last_date": str(df["Date"].max().date()), "seasons": sorted(df["Season"].unique()),
    }
    (PROCESSED / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return df


def load_matches():
    if not MATCHES.exists():
        raise FileNotFoundError("Prepare data first: python -m pinkgiraffes prepare")
    return pd.read_csv(MATCHES, parse_dates=["Date"], keep_default_na=False)
