"""Project paths and analysis choices shared by every notebook."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"
ANNOTATIONS = DATA / "annotations" / "fan_rowdiness.csv"
ANNOTATION_WORKBOOK = DATA / "annotations" / "fan_rowdiness_codebook.xlsx"
MATCHES = PROCESSED / "matches.csv"
DATASET = "panaaaaa/english-premier-league-and-championship-full-dataset/versions/1"
MIN_SEASON = "2000/01"
PRE_START = "2014/15"
VAR_SEASON = "2019/20"
NO_FANS = "2020/21"
SEED = 42
N_BOOT = 2000
N_PERM = 2000
# Generated plots referenced by the report. The data-source flowchart is static.
REPORT_FIGURES = (
    "home_win_rate", "RefereeDecisions", "card_foul_stats",
    "referees_embeddings", "clubs_embedding",
    "result_figures/upd_yellowcards", "result_figures/upd_redcards",
    "result_figures/upd_combinedcards", "result_figures/upd_combinedscoreoutput",
)
TEAM_NAMES = {"Ipswich Town": "Ipswich", "Brighton & Hove Albion": "Brighton"}
PERIOD_NAMES = {
    "A": "Pre-VAR", "B": "VAR, fans", "C": "VAR, no fans",
    "D": "VAR, fans back", "B+D": "VAR + fans (B+D)",
}
