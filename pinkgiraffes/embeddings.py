"""Season-adjusted referee and club profiles."""

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

REFEREE_FEATURES = ["Fouls", "Yellow", "Red", "Card gap", "Home win"]


def season_adjust(df, columns):
    return df[columns] - df.groupby("Season")[columns].transform("mean")


def referee_profiles(df, min_matches=50):
    adjusted = season_adjust(df, REFEREE_FEATURES)
    adjusted["Referee"] = df["Referee"]
    counts = df["Referee"].value_counts()
    return adjusted[adjusted["Referee"].isin(counts[counts >= min_matches].index)].groupby("Referee").mean()


def club_profiles(df, min_seasons=3):
    cols = ["H Fouls", "A Fouls", "H Cards", "A Cards", "Home win", "Away win"]
    adjusted = season_adjust(df, cols)
    home, away = adjusted.groupby(df["HomeTeam"]), adjusted.groupby(df["AwayTeam"])
    clubs = pd.DataFrame({
        "Fouls": (home["H Fouls"].mean() + away["A Fouls"].mean()) / 2,
        "Cards": (home["H Cards"].mean() + away["A Cards"].mean()) / 2,
        "Card gap": away["A Cards"].mean() - home["H Cards"].mean(),
        "Home win": home["Home win"].mean(), "Away win": away["Away win"].mean(),
    })
    return clubs.loc[df.groupby("HomeTeam")["Season"].nunique() >= min_seasons]


def fit_pca(profiles):
    scaled = StandardScaler().fit_transform(profiles)
    model = PCA(n_components=2, svd_solver="full")
    points = model.fit_transform(scaled)
    return model, points, scaled
