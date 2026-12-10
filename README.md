# Do Fans Make Referees Biased?

Home bias, empty stadiums and VAR in the Premier League. A group project for **Data in the Wild: Wrangling and Visualising Data**, MSc Data Science, IT University of Copenhagen (autumn 2026). Group: **pinkgiraffes**.

We study home/away differences in fouls and cards, how those differences change around VAR and the no-fans season, and whether fan rowdiness is associated with changes in discipline. The main bias metric is **away cards per foul minus home cards per foul**, using yellow plus red cards. A positive gap means the away side receives more cards per foul. These observational comparisons describe associations, not causal referee bias.

## Quick start

Use **Python 3.13**. Run commands from the repository root. Create an isolated environment and install the pinned direct dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pinkgiraffes prepare
.\.venv\Scripts\python.exe -m pinkgiraffes run
```

On macOS/Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

`prepare` downloads **version 1** of the Kaggle dataset once, validates it, cleans names, filters seasons and builds the shared features. `run` executes notebooks 01–04 in fresh kernels using the same Python interpreter. It writes executed notebooks, figures and tables to `outputs/`. A full run includes 2,000 bootstrap samples and 2,000 permutations and can take several minutes.

To use an existing dataset file, including for offline reproduction:

```powershell
.\.venv\Scripts\python.exe -m pinkgiraffes prepare --match-csv "C:\path\to\England CSV.csv"
```

The original filename may also be `England_CSV.csv`; the supplied path can have either name. Once cached as `data/raw/england_matches.csv`, subsequent preparation runs use that local file. The default download needs internet access and may require Kaggle credentials if access is restricted; the explicit CSV option avoids that dependency. Raw match data are not committed.

## Repository layout

```text
pinkgiraffes/
  config.py                         Paths, period definitions, seeds, sample counts
  data.py                           Input validation, cleaning, features, annotations
  embeddings.py                     Season-adjusted referee and club profiles
  metrics.py                        Summary metrics, bootstrap, permutation, Holm
  rowdiness.py                      Team changes and regression models
  plotting.py                       Shared plotting and result exports
  travel.py                         Optional stadium-distance exploration
  __main__.py                       Preparation and notebook execution commands
notebooks/
  01_data_overview.ipynb             Coverage, EDA, home wins and discipline gaps
  02_referee_and_club_profiles.ipynb PCA and referee t-SNE
  03_var_and_crowd_comparisons.ipynb Period estimates, confidence intervals, tests
  04_fan_rowdiness.ipynb             Card, home-win and weighted-score analyses
  05_travel_distance_exploration.ipynb  Optional distance and rowdiness analysis
data/
  annotations/
    fan_rowdiness.csv               Five ratings, agreed median and flags
    fan_rowdiness_codebook.xlsx     Original instructions, ratings and agreement
  external/
    stadiums_wikidata.csv           Original notebook's 51 coordinate results
tests/
  test_analysis.py                  Data and statistical regression checks
requirements.txt                   Pinned direct dependencies
```

Generated directories are ignored by Git:

| Directory | Contents |
|---|---|
| `data/raw/` | Cached match CSV and any explicitly refreshed stadium coordinates |
| `data/processed/` | Shared `matches.csv` and an input manifest with SHA-256 hashes |
| `outputs/notebooks/` | Executed copies, including saved output if a notebook fails |
| `outputs/figures/` | PDF and PNG exports with descriptive names |
| `outputs/tables/` | Estimates, confidence limits, model results and plotting data as CSV |
| `outputs/run_manifest.json` | Python and principal package versions, seed and travel setting |

Each notebook loads the prepared match table and runs independently. Open the source notebooks in VS Code or another Jupyter client, select the `.venv` interpreter, and run all cells. Kernels may start in the repository root or `notebooks/`. Preparation is the only required prior step; notebook 04 does not depend on executing PCA or the period tests. Source notebooks have cleared outputs for readable diffs.

## Data and preparation

| Input | Source and scope |
|---|---|
| Match records | [English Premier League & Championship Full Dataset](https://www.kaggle.com/datasets/panaaaaa/english-premier-league-and-championship-full-dataset), version 1. Its England CSV contains Premier League matches. |
| Rowdiness labels | Five independent group annotations for the 46 clubs appearing from 2000/01 onwards. |
| Stadium coordinates | Wikidata SPARQL results preserved from the original travel notebook's output. Used only in notebook 05. |

The original match input has **12,153 rows**. Filtering to seasons from **2000/01** retains **9,329 matches**, ending **16 January 2025**; 2024/25 is incomplete. Earlier seasons lack the referee and discipline fields used in the analysis. Preparation rejects missing required values or unexpected leagues rather than silently dropping matches.

Team-name variants are merged (`Ipswich Town` → `Ipswich`, `Brighton & Hove Albion` → `Brighton`). Referee names use first initial plus surname, including comma-form names and the Ellaray/Elleray spelling correction. This follows the original analysis convention; it is not an external identity lookup.

The annotation CSV is the machine-readable source. Columns are `team`, `a1`–`a5`, `agreed_label`, and `flag`. Scores are 0 Calm, 1 Moderate, 2 Engaging, 3 Rowdy. The agreed label is the median of five scores. `no_majority` indicates fewer than three ratings equal the median; `outlier` indicates a majority with a rating at least two steps away. The workbook preserves the *Instructions*, *Team List* and *Agreement* sheets. Analysis runs leave both annotation inputs unchanged.

## Analysis choices

Shared defaults live in `pinkgiraffes/config.py`. Change a preparation choice, such as `PRE_START`, then rerun `prepare` and `run`.

| Period | Seasons | Interpretation |
|---|---|---|
| A | 2014/15–2018/19 | Before VAR |
| B | 2019/20 | VAR, season with fans |
| C | 2020/21 | VAR, no-fans season |
| D | 2021/22 onwards | VAR, fans back |

The VAR comparison is `(B+D) − A`; the crowd comparison is `C − (B+D)`. The last 92 matches of 2019/20 were behind closed doors, but the original season-based classification keeps them in B. Period comparisons cannot separate every concurrent change in football or officiating. Season timelines cover the full retained sample, while period A starts in 2014/15.

- **Cards per foul:** ratio of summed cards to summed fouls within each group, rather than an average of per-match ratios.
- **PCA:** subtract each season's feature mean, average by referee/club, then standardize features. Keep referees with 50+ matches and clubs with 3+ seasons.
- **t-SNE:** perplexity 5, PCA initialization and seed 42. Neighborhoods are exploratory; axes do not measure bias.
- **Period uncertainty:** 2,000 match-level bootstrap draws for percentile 95% intervals; 2,000 two-sided permutations with the plus-one p-value correction. Match-level resampling assumes exchangeability and does not model within-team or referee dependence.
- **Multiple tests:** Holm correction across the three key metrics within each period comparison. Rowdiness card regressions, weighted-score regressions, categorical home-card tests and distance correlations use their own documented families.
- **Rowdiness:** compare clubs present in both 2019/20 and 2020/21. Discipline changes subtract the league/season/venue mean first. Linear models use HC3 errors; categorical home-card tests control for season and cluster errors by club.
- **Weighted score:** fouls + 2 × yellows + 3 × reds, retained as an exploratory measure with project-chosen weights.

Every stochastic step starts from seed 42. Bootstrap and permutation generators are independent, so executing one step again does not change the other. This intentionally changes the old permutation random stream, which previously depended on how many bootstrap draws ran first. Exact permutation p-values and plot layouts can therefore differ from saved historical notebook outputs. Direct dependencies are pinned; transitive dependencies are not fully locked.

## Optional travel exploration

```powershell
.\.venv\Scripts\python.exe -m pinkgiraffes run --include-travel
```

This also runs notebook 05 using the committed Wikidata coordinate snapshot; it needs no live Wikidata access. The snapshot was extracted from the original notebook's recorded response, whose request date was not recorded. The query follows Premier League seasons → participating clubs → home venue → coordinates. It retains the original convention of choosing the first club-name match.

Distances use the haversine formula between stadiums. Stadium moves are not reconstructed, and these are straight-line distances, not travel routes. Team averages, medians and rowdiness correlations are exported as tables instead of being written into the source annotation workbook. Spearman correlation is primary; Pearson is a sensitivity check.

To explicitly refresh coordinates from Wikidata:

```powershell
.\.venv\Scripts\python.exe -m pinkgiraffes fetch-stadiums
```

The refreshed cache goes to `data/raw/stadiums.csv` and takes precedence over the committed snapshot. Remove that one generated file to return to the original snapshot. A refresh may change results; the coordinates actually used are exported to `outputs/tables/stadium_coordinates_used.csv`.

## Validation and maintenance

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Checks cover cleaning, annotation medians, period assignment, the ratio-of-totals metric, season adjustment, league-relative changes, Holm adjustment, independent seeded resampling, and distance calculations. `python -m pinkgiraffes run --include-travel` additionally checks that all five notebooks execute from fresh kernels on the real prepared data.

The former author-named notebooks were consolidated by subject: common EDA into 01, referee/club profiles into 02, `zeree.ipynb` period tests into 03, `jspe.ipynb` rowdiness models into 04, and the distinct distance work from `data_wild_project.ipynb` into 05. `chhoe.ipynb` contributed shared EDA and profile work. Repeated downloads, feature reconstruction, plotting helpers, empty cells and embedded output copies were removed. The approximate draft date-based crowd split was superseded by the documented period design. Earlier versions remain in Git history.

## Contributors and AI usage

The annotation workbook identifies the five group contributors as **chfl, faho, chhoe, jspe and zere**. Parts of the original report text and code were created with help from Claude (Anthropic) and reviewed by the group. Codex assisted with the repository restructuring, shared code and reproduction checks.
