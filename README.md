# Do Fans Make Referees Biased? Home Bias, Empty Stadiums and VAR in the Premier League

Group project for **Data in the Wild: Wrangling and Visualising Data** (IT University of Copenhagen, MSc Data Science, autumn 2026).
Group: **pinkgiraffes**

> Draft README. Sections marked TODO will be filled in before hand-in.

## What this project does

We study whether Premier League referees favour the home team, using 25 seasons of match data (2000/01 to January 2025). We ask whether the home team's advantage in fouls and cards:

1. shrinks when matches are played behind closed doors (COVID-19, 2020/21),
2. changes after the introduction of VAR (2019/20), and
3. depends on how rowdy the home fans are, using a fan rowdiness label that the group annotated by hand.

The main bias metric is the away-minus-home gap in cards per foul. The report (PDF) describes the data, methods and results in full.

## Data

| Source | What | How we get it |
|---|---|---|
| English Premier League & Championship Full Dataset (Kaggle) | Match records: results, fouls, yellow and red cards, referees | Downloaded with the `kagglehub` Python package |
| Wikidata (SPARQL) | Stadium coordinates, used for a candidate travel-distance feature that was tested but not used in the final analysis | Single query, see the report (Data Collection) |
| Group annotation | Fan rowdiness label (0 Calm, 1 Moderate, 2 Engaging, 3 Rowdy) for the 46 clubs in the data | Five annotators, independent ratings, agreed label = median |

The Kaggle data are not stored in this repository (TODO: confirm). Running the data step downloads them.

## Repository structure

TODO: fill in with the final file names, for example:

```
.
├── README.md
├── team_annotation_list_agreement.xlsx   # full annotation sheet: codebook, individual ratings, agreement scores
├── annotations.csv                       # ratings and agreed label per team, in machine-readable form
├── code/ (TODO)                          # data cleaning, features, analysis, figures
├── figures/ (TODO)                       # figures used in the report
└── report/ (TODO)                        # LaTeX source and PDF
```

## Annotation files

- `team_annotation_list_agreement.xlsx` has three sheets: *Instructions* (the codebook), *Team List* (the five independent ratings, agreed label and flags) and *Agreement* (Krippendorff's alpha and other agreement measures).
- `annotations.csv` (TODO: confirm it is in the repository) holds `team, a1..a5, agreed_label, flag`. The agreed label is the median of the five ratings. `flag` is `no_majority` (fewer than three of five equal the median), `outlier` (a majority exists but one rating is two or more steps away), or empty.
- The same ratings are shown in the report appendix.

## Reproducing the results

TODO: add the exact order of scripts or notebooks. The intended flow is:

1. Install the requirements (below).
2. Download and clean the match data (`kagglehub`).
3. Build the features (VAR and COVID indicators, cards per foul, season-adjusted measures).
4. Join the annotated rowdiness labels.
5. Run the analyses (home win rate, period comparisons with Holm correction, rowdiness regression) and create the figures.

Random seeds are fixed where randomness is used (TODO: confirm for t-SNE, bootstrap and permutation tests).

## Requirements

Python 3 (TODO: version) with, at least: `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, `krippendorff`, `kagglehub`, `openpyxl`.
TODO: replace with a pinned `requirements.txt`.

Kaggle access may need a Kaggle account and API token for `kagglehub` (TODO: confirm).

## Authors

TODO: add names.

## AI usage

Parts of the report text and code were created with the help of Claude (Anthropic) and reviewed by the group. See the *Note on AI Usage* in the report.
