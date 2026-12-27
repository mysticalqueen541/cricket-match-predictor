# The Cricket Decoded | Men's T20I match predictor

Portfolio project by **Madhuvanthi Krishnamoorthy** — India vs Sri Lanka, 3rd T20I, 27 December 2026, Maharashtra Cricket Association Stadium, Pune.

Official fixture: https://www.bcci.tv/series/international/65d2b784-4a75-41ca-8415-a345042030d6/sri-lanka-in-india

## Forecast and dataset

**All three ML models were trained and evaluated on 2,541 real decisive men's T20I matches.** XGBoost had the best validation log loss and is included as the fitted prediction model; the other two candidates are reproducible through the training script and their evaluation results are included. The final forecast for 27 December 2026 is India 81.65%, Sri Lanka 18.35% (conditional on a decisive result). No simulated match data were used for production.

ESPNcricinfo was not accessible. Instead, the official Cricsheet men's T20I JSON ZIP was successfully downloaded from https://cricsheet.org/downloads/t20s_male_json.zip on 26 December 2026. The archive contained 3,697 files; 1,180 were before the requested period and 59 in-period matches lacked a decisive winner, leaving 2,458. The latest archive match was 21 December 2026. Two missing India–Sri Lanka results (22 and 24 December) were verified against BCCI scorecards and added using supplement_latest.py. Cricsheet withholds Afghanistan men's matches; 81 decisive Afghanistan T20Is were manually checked using Cricbuzz public series/result and scorecard pages and reconciled using supplement_afghanistan.py, bringing the total to 2,541. Provenance is kept per row. This is **Cricsheet + BCCI + Cricbuzz**, not ESPN data. Other archive gaps may remain, and results after 21 December were not exhaustively collected. Dataset coverage is therefore not guaranteed complete through 26 December.

### Afghanistan supplemental data

| Year | Decisive results added | Afghanistan wins | Afghanistan losses (including Super Over losses) |
|---|---:|---:|---:|
| 2022 | 18 | 8 | 10 |
| 2023 | 12 | 7 | 5 |
| 2024 | 21 | 11 | 10 |
| 2025 | 15 | 8 | 7 |
| 2026 | 15 | 8 | 7 |
| Total | 81 | 42 | 39 |

The source ledger is `data/raw/afghanistan_cricbuzz_supplement.csv`. Each row includes a Cricbuzz scorecard or series URL. IDs prefixed `Cricbuzz-local-` are local series/date keys, not Cricbuzz scorecard numbers. Matches without a decisive winner are excluded. India (17 Jan 2024) and South Africa (11 Feb 2026) won tied matches in Super Overs; their actual winning sides are retained. Source dates were normalized to local match dates (especially for the 2024 World Cup). Sources were reviewed manually, not fetched by an automated Cricbuzz scraper; this ledger is match-level only, not ball-by-ball. Cross-check annual counts at https://crickrida.com/teams/afghanistan-c69153/.

- Cricsheet: https://cricsheet.org/downloads/ — Open Data Commons Attribution License 1.0, credit Cricsheet. License: https://opendatacommons.org/licenses/by/1-0/.
- BCCI 22 December: https://www.bcci.tv/matches/18d813c0-a7e3-42dd-a3a2-382251cc41ee/india-vs-sri-lanka/scorecard
- BCCI 24 December: https://www.bcci.tv/matches/0a730b9a-7b9e-4b07-a4d8-8a1986606856/india-vs-sri-lanka/scorecard

Quick start: clone this repository (or download its ZIP), open it in VS Code, install the requirements and run the dashboard. You do NOT need to recollect or retrain data to view this result.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

All three candidates ran successfully; 334 validation matches and 260 test matches. Selected XGBoost had 75.38% test accuracy, test log loss 0.514237 and Brier score 0.172154. Logistic Regression had slightly better held-out log loss (0.510888), but we preserve the predeclared validation-driven selection. The final refitted model is not itself the frozen test model. Six offline tests pass. The redesigned Streamlit application passed Streamlit AppTest for the default fixture and an Afghanistan scenario, with no application exceptions. Browser pixel-level rendering was not verified because Chromium could not launch in the runtime.

For data recreation, run the Cricsheet importer with the official archive and then `python supplement_latest.py` exactly once; it refuses duplicate same-day fixtures. Do not re-run supplement_latest.py on the supplied finished matches.csv. Then run `python supplement_afghanistan.py` to merge the Cricbuzz ledger; it checks overlapping date/team fixtures and refuses conflicting winners. It is idempotent. Run `python train_model.py` after changing data. Review the coverage warnings before publishing.

## 1. Get started (Windows + VS Code, Python 3.11 or 3.12 recommended)

1. Extract the ZIP; open its `cricket_prediction` folder in VS Code.
2. Select your Python interpreter (Ctrl+Shift+P → Python: Select Interpreter).
3. Open Terminal → New Terminal. Use the same interpreter for each command. No virtual environment is required.

```powershell
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests -v
```

## 2. Collect real data — ESPNcricinfo first

Scope: official men's T20Is across all teams, 1 Jan 2022–26 Dec 2026 inclusive, not IPL or bilateral ODIs. 2022 warms up the model. Review source terms and use only permitted downloads, requests, and exports; do not circumvent access controls.

### Option A — annual table collector

```powershell
python collect_data.py espn
```

The script uses the annual men's T20I records URL pattern for 2022 through 2026, parses the visible results table, and saves raw HTML and a cleaned match CSV. It does not use private APIs. A modern URL pattern and an alternate legacy pattern are provided, but neither could be verified in the build environment. If your browser confirms the legacy pages are available and access permits it:

```powershell
python collect_data.py espn --legacy
```

Example URLs (verify they show the correct format, year and all rows):
- https://www.espncricinfo.com/records/year/team-match-results/2022-2022/twenty20-internationals-3
- https://www.espncricinfo.com/records/year/team-match-results/2026-2026/twenty20-internationals-3
- https://stats.espncricinfo.com/ci/engine/records/team/match_results.html?class=3;id=2026;type=year

A failed year normally stops the creation of a new cleaned dataset; do not train using an older file left from an earlier run. For 401/403/429, stop automated collection and use permitted manual exports.

### Option B — ESPN offline HTML (recommended if scraping fails)

Open the annual records pages in your own browser. Confirm men's T20Is and correct year. If site access/terms permit saving the table, save the complete page (or a local HTML table) using names `2022.html` through `2026.html` in `data/raw/espn_html/`. Check all pages/rows are included if the site paginates. Then:

```powershell
python collect_data.py espn --html-dir data/raw/espn_html
```

The HTML parser expects headers: Team 1, Team 2, Winner, Ground, Match Date, optionally Scorecard. If a site update changes these, use Option C. If using legacy HTML, add --legacy so the source URLs are retained correctly.

### Option C — ESPN manual CSV

Copy permitted results into a CSV with the exact columns in `data/matches_template.csv`. Do not put tomorrow's outcome in the file. Use ISO dates (YYYY-MM-DD), full team names, winner exactly matching one of the teams, ground/city label consistent across all years, the ESPN result or scorecard URL in source, and unique T20I scorecard number/ID in match_id. A blank winner or "no result"/"tie" is removed. Where a scorecard confirms a decisive Super Over winner, use that actual winner; do not invent a winner. Source must not be blank. Ensure the file is a men's T20I dataset, not mixed formats or genders. Do not combine sources without a deliberate match-ID reconciliation process.

```powershell
python collect_data.py csv data/raw/espn_matches.csv
```

### Option D — Cricsheet (explicit fallback only)

The official [Cricsheet downloads page](https://cricsheet.org/downloads/) lists men's T20 internationals JSON ZIP downloads under By Match Type → T20 internationals → Men → JSON. Download that ZIP manually. The [JSON specification](https://cricsheet.org/format/json/) documents the gender, IT20 match type, dates, teams and outcome fields.

```powershell
python collect_data.py cricsheet "C:\Users\YOUR_NAME\Downloads\mens_t20is_json.zip"
```

The importer filters male IT20, uses the winner or confirmed eliminator winner, and derives venue from city where available. Cricsheet may withhold matches or lack recent fixtures. If the 22 and 24 December India–Sri Lanka matches are missing, verify and use a complete dataset instead of pretending the series is covered. Do not mix ESPN and Cricsheet without reconciling independently verified match IDs and venue naming.

### Review data quality BEFORE training

Open `data/processed/data_quality.json` and `data/processed/matches.csv`. Check annual counts against source pages, all dates and formats, duplicate scorecard IDs, unresolved results, and India/Sri Lanka's last fixtures (22 and 24 Dec 2026). Inspect venue aliases, e.g. Pune vs Maharashtra Cricket Association Stadium. Additional aliases may be added in collect_data.py. Same-day doubleheaders need unique scorecard IDs. Invalid date or winner rows stop the import; no results and unresolved ties are excluded. The prediction is conditional on a decisive result.

The collector checks rows, dates and annual source completeness at a basic level, not against a certified registry of every match. Data availability is not proof of completeness. The optional flags `--allow-partial` for import and `--acknowledge-incomplete` for training are for intentionally limited research only; the dashboard records coverage warnings. Do not use incomplete data for a publishable forecast without disclosure.

## 3. Train and evaluate

```powershell
python train_model.py
python predict.py
```

- The models (Logistic Regression, Random Forest, XGBoost) train using 2023–2025 rows. 2022 is warm-up history only.
- Validation: January–June 2026. Select ML candidate by minimum log loss, without looking at test metrics.
- Test: July–26 December 2026. Frozen training-period estimators predict each game using strictly earlier match outcomes. Test estimates report accuracy, Brier score, log loss, ROC AUC, and sample sizes. Elo is a benchmark, not included in ML selection; if Elo beats the selected ML model, acknowledge this in your report.
- After evaluation, the selected model is refit using all eligible 2023–26 dates. Tomorrow's prediction uses that final model and state as of 26 December. Test metrics pertain to the frozen models, not the refit.
- Actual evaluation numbers and the final real-data prediction are bundled in artifacts/.

## 4. Launch the dashboard

### Streamlit Community Cloud

Deploy the main branch with main file path `app.py` and Python 3.12. The hosted dashboard uses the smaller `requirements.txt` and does not train on startup. It loads the verified pre-match forecast in `artifacts/prediction.json`, and only imports native XGBoost (`artifacts/model.ubj`) for changed team/venue scenarios. The dashboard renders a single prediction-only page. The dataset hash, forecast metadata, model hash and original fixture are verified before serving predictions. The selected model and probabilities are unchanged.

If Community Cloud remains on “Your app is in the oven”, inspect Manage app → logs for package installation or launch errors. Reboot the app after the new GitHub commit is pulled; do not repeatedly redeploy while dependencies are installing.

For scraping, retraining or running the full offline tests, first install `python -m pip install -r requirements-training.txt`. Training exports a fresh prediction report and native XGBoost artifact when XGBoost is selected. The original joblib remains available for offline code. A future non-XGBoost selection requires training dependencies for interactive inference.

The prediction dashboard uses dark navy panels with cyan and gold accents and no historical statistics tables. `assets/prediction.css` controls the presentation. Select teams and venue, optionally name the batting-first team and enter a target, then select **Predict match**. The default India–Sri Lanka pre-match forecast and alternative first-innings score scenarios appear immediately. No model training or scraping occurs at startup.

### Additional predictive models

Run `python forecast_extras.py` with the training dependencies installed to rebuild `artifacts/extra_forecasts.json`. The score model is ridge regression; the chase model is logistic regression. They use 2,275 verified standard-20-over scorecards, including the two December series supplements. Features are chronological and date-batched: recent batting-first totals, totals conceded in first innings, venue totals, overall recent scoring, pre-match rating difference and recent form. The chase model additionally uses the known target. The three splits are 1,350 training matches (2023–25), 306 validation matches (Jan–Jun 2026), and 229 test matches (Jul–Dec 2026); 2022 is warm-up only. Score test MAE is 28.23 runs, versus 40.91 for the historical-mean baseline. An approximate 80% range is based on the validation absolute errors and covered 87.8% of the test totals. Chase test accuracy is 82.97% and log loss 0.3744, versus 0.6914 for the training win-share baseline. These results are retrospective, not guarantees. The model predicts at the start of a full chase, not a live in-progress chase. For a target outside the training range, or insufficient team innings history, no extra prediction is shown. The pre-match winner model is unchanged; batting order and target do not modify that forecast. All inputs end before 27 December 2026.

Historical datasets are retained in the repository for reproducibility, but descriptive statistics, match records, ratings, player leaderboards and tables are not displayed in the app. The two source scorecards are stored in `data/raw/december_series_scorecards.json`, reconciled against innings totals, balls and wickets before use. No unavailable player, pitch or weather information is inferred.

### Ball-by-ball statistics

The supplemental CSVs were generated from the [official Cricsheet men's T20I JSON archive](https://cricsheet.org/downloads/t20s_male_json.zip) by matching the 2,458 Cricsheet match IDs already in the training dataset, checking date, teams and winner. The player tables cover 577 recorded 2026 matches; venue and innings-order tables cover 2,274 standard 20-over matches (excluding DLS, revised targets and ties). Afghanistan and manually supplemented BCCI results lack ball-by-ball coverage. All records are strictly before 27 December 2026. To rebuild, download the archive and run `python build_cricket_insights.py /path/to/t20s_male_json.zip`. No downloads or scraping are performed at app startup.

## 5. Modeling details

All features are computed before each match date. Results from matches on the same calendar date are batched so they cannot leak into each other's features. Elo starts at 1500, K=32; updates use match result and prior ratings only. Within a date, rolling window ordering is deterministic by teams and scorecard ID, not exact match time. Rest is capped at 90 days; no previous match uses 30 days.

Features (team A minus B where signed):
- Elo rating difference
- Smoothed recent win rates (last 5 / last 10 decisive matches)
- Head-to-head edge (last 10)
- Venue performance edge (last 10 matches at that label)
- Team and venue experience (log counts)
- Rest days difference
- Shared sample counts / minimum experience

Win rates shrink toward 50% with two prior observations. Training samples are mirrored only within training, with signed features negated and targets inverted. Validation and test use one observation per match; probabilities are averaged over orientations to enforce complementarity. No match winner, score, toss, or future information appears as a prediction feature. Same-day feature construction is conservative. Date cutoff is fixed so the predicted match cannot be included.

Explanations: global test permutation importance measures loss increase when a feature is shuffled, with variation across 12 repeats. Local feature sensitivity compares the prediction to one signed feature set to zero, not SHAP, not causal and not additive. Calibration plot shows observed vs predicted probability using five bins; no post-hoc calibration is applied. Probabilities are estimates, not guarantees or betting advice. The model does not estimate tie/no-result probability, innings score, toss, lineups, injuries, pitch, weather, individual player form, or country-level home advantage. Historical changes in team composition and opposition strengths remain limitations.

## 6. Project files

```
cricket_prediction/
  app.py                 Redesigned Streamlit interface
  assets/prediction.css  Prediction-only dashboard styles
  .streamlit/config.toml Dashboard theme
  config.py              Paths, date bounds and fixture
  collect_data.py        ESPN importer + offline and Cricsheet paths
  build_cricket_insights.py  Rebuild descriptive player/venue/innings CSVs
  forecast_extras.py     Offline training and prediction for score and target chase
  features.py            Chronological state and Elo engine
  train_model.py         Training, model selection, evaluation
  predict.py             Final match forecast and local explanation
  requirements.txt       Lean hosted dashboard dependencies
  requirements-training.txt  Full training, scraping and test dependencies
  dashboard_data.py      Verified read-only artifacts and lazy native model
  supplement_latest.py   Verified BCCI match supplement
  supplement_afghanistan.py  Verified Cricbuzz Afghanistan ledger merge
  tests/test_pipeline.py Offline tests; synthetic fixtures only
  data/matches_template.csv   Header-only schema
  data/raw/              Imported match metadata, BCCI and Cricbuzz supplements (included)
  data/processed/        matches.csv, features.csv, data_quality.json (included)
  artifacts/             model.joblib, metrics.csv, importance.csv,
                         test_predictions.csv, report.json, prediction.json (included)
```

Model files use joblib/pickle: load only artifacts generated locally by this project. For publication, verify source permissions before distributing scraped records. Cite ESPNcricinfo or Cricsheet as actually used, publish data cutoff and backtest metrics, and do not report placeholder numbers.

### Career evidence (pre-match snapshot)

The dashboard uses a separate historical evidence dataset built with
`python build_career_evidence.py /path/to/t20s_male_json.zip` from the published
[Cricsheet men's T20I JSON archive](https://cricsheet.org/downloads/t20s_male_json.zip).
The existing prediction model and its 2022-onward training inputs are unchanged.

The 27 December 2026 snapshot includes all 3,697 published official matches in
that archive, from 17 February 2005 to 21 December 2026. Player encounters use
regulation deliveries, stable registry IDs and the existing balls-faced convention.
Only players with observed 2026 activity are eligible, and matches from their
earlier careers are included. Verified India/Sri Lanka squad names are applied
when available. Other pairings are not confirmed playing squads. The dashboard
shows the best-supported four encounters in each direction; fewer than 24 balls
does not receive a directional matchup classification.

The career evidence tables include 3,692 decisive results (including 83 verified
scorecard-only supplements), 3,339 standard 20-over innings/chase contexts,
and 50,781 recorded active-player encounters, of which 7,255 have at least 12
balls and 1,452 have at least 24 balls. Career/recent player totals also include
the two verified December India/Sri Lanka aggregate scorecards where possible.
Those scorecards cannot supply direct player encounters. Cricsheet withholds
Afghanistan men's matches, and some early/latest matches may be unavailable.
Matchup labels are descriptive, not trained individual predictions.

The dataset provenance and date/coverage counts are recorded in
`data/processed/career_evidence.json`. Run the independent regression tests with
`python -m unittest discover -s tests -p 'test_career_evidence.py'`.

### Pre-match powerplay and sixes predictions

The dashboard replaces its model-sensitivity explanations with first-innings
powerplay runs (first six complete overs) and total innings sixes. Both models
use rolling team batting, opposing bowling, venue and overall historical
statistics. They were trained on pre-2025 records, selected on 2025 validation
and tested on 2026 before the prediction cutoff. The powerplay run model's
held-out MAE is 10.72 runs versus 12.09 for the rolling global baseline; the
sixes model's MAE is 3.09 versus 3.60. The full historical phase dataset has
3,332 eligible first innings. Prediction ranges use validation residuals.
Wickets were investigated but did not outperform the baseline on validation;
a misleading matchup-specific wicket forecast is not shown. The original
winner, first-innings total, and chase models remain unmodified.

Rebuild with the downloaded Cricsheet ZIP:

```bash
python phase_forecasts.py /path/to/t20s_male_json.zip
```

### Authorized Cricbuzz ball-by-ball supplement

Cricbuzz's public commentary pages do not offer a permitted bulk delivery export.
The current dataset therefore has **zero Cricbuzz delivery-level fixtures**;
81 Afghanistan and two India–Sri Lanka match-level/scorecard supplements remain
as previously verified. No ball-by-ball events were inferred from totals.

If an authorized export is obtained (with permission to publish derived data in
this project), normalize it to a JSON object with `format: "cricbuzz-normalized-v1"`
and a `matches` array. Each item must contain:

- `ledger_match_id`: a unique existing non-Cricsheet ID in `data/processed/matches.csv`
- `source_url`: the actual HTTPS Cricbuzz match commentary/scorecard URL
- `match`: normalized Cricsheet-style match object, including men's official T20I
  metadata, date, teams, ground, outcome, match number, two regulation innings,
  zero-indexed overs, and all deliveries with batter, non-striker, bowler, runs,
  extras and dismissal events. Registry IDs must be stable; known players must use
  their existing Cricsheet registry ID (map provider IDs explicitly), and new
  players should have a stable namespaced Cricbuzz ID.
- `scorecards`: two independently supplied innings totals, each containing
  `team`, `runs`, `wickets`, and `legal_balls`.

The offline importer checks match identity, overlap, cutoff, roster IDs, complete
overs and reconciliation of every innings with scorecard totals. Previously
verified December series scorecards are cross-checked. It does not request any
Cricbuzz URL or use an undocumented API. The two rebuild commands are:

```bash
python build_career_evidence.py /path/to/t20s_male_json.zip --cricbuzz-export /path/to/authorized.json
python phase_forecasts.py /path/to/t20s_male_json.zip --cricbuzz-export /path/to/authorized.json
```

The imported data affect career/recent records, direct matchups, historical
venue/chase summaries and the phase forecasts. The frozen initial winner,
score and chase models require a separate verified data/retraining cycle to
incorporate new delivery records. Missing fixtures not already in the ledger
must first be independently reconciled into the match-level data. Never
publish a licensed raw export unless its license permits redistribution.

## Full-career pre-toss models (2026-12-27)

Run `python career_forecasts.py` with the training requirements installed. The
dashboard uses the resulting `artifacts/career_forecasts.json` instead of the
legacy 2022+ model artifacts (which remain available for comparison). The data
inputs are the checked-in career results, innings context and phase history
(3,692 decisive results, 3,339 eligible first innings, 3,332 eligible phase
records). The latest aggregate/ball-by-ball dates differ. No live fields or
future results are features. Each metric uses separate availability checks.

The history starts in 2005; model fitting includes all eligible fixtures through
2024, with at least five prior observations per relevant team. Candidate ridge
and logistic models (including recency-weighted variants) and simple baselines
are selected on 2025 only; 2026 is held out. Same-day matches are never used
for one another's features. First-innings predictions before the toss use
symmetric team features; distinct batting-first scenarios and target-conditioned
chase scenarios are displayed separately. The card thresholds use the 35th
percentile of 2025 signed prediction residuals, rounded down to a practical
integer threshold. They are estimates, not outcome guarantees. Central error
bands use the 80th percentile of absolute validation residuals. The report
includes 2026 MAE/log loss, interval coverage and threshold hit rates.

`artifacts/career_prediction.json` is the frozen default fixture's forecast.
The three Instagram calls for this fixture are derived from its winner and
pre-toss score/sixes thresholds. No additional player-level forecasts are
claimed, and unavailable Afghanistan delivery-level data is not imputed.

## Live match mode (2026-12-27)

The existing pre-match forecasts and card thresholds are unchanged. Select
"Live match" on the same page to enable live match-state prediction for a
standard 20-over T20I. For the verified IND–SL Pune fixture (Cricbuzz 151668),
the app reads the public scorecard and refreshes every 30 seconds while the
page is open. The source can lag or be unavailable; the app identifies the
checked and source-score times, offers manual entry, and never fabricates live
scores. Automatic updating is only enabled for that verified fixture. The
manual mode can be used for other teams with sufficient historical results.
Revised-target matches, shortened innings and super overs are unsupported.
If official final status is returned, the prediction panel becomes the result.
The three immutable Instagram calls are tracked against the reported score.

Train offline with the same public Cricsheet archive:
`python train_live.py /path/to/t20s_male_json.zip`.
The checked-in lightweight JSON artifact enables inference without sklearn at
runtime. It is trained on 3,322 eligible full-innings T20Is (769,174 deliveries
read; correlated states subsampled during fitting), with pre-fixture rating
and historical scoring context reconstructed chronologically. Model fitting
uses matches before 2025, validation selects hyperparameters in 2025, and 2026
is held out. The score projection predicts remaining runs. The first-innings
winner and chase winner models use only the current score, wickets, legal
balls, pre-fixture context and (in the chase only) the known target.

Held-out 2026 evaluation: 532 matches, 76.3% first-innings score-state winner
accuracy, 87.1% chase score-state winner accuracy, 18.3-run mean absolute error
for projected first innings. These state-level metrics are not independent
match-level accuracy and do not guarantee today's result.


### Licensed historical delivery rebuild (staged during the 27 Dec 2026 fixture)

The live trainer now consumes the same validated Cricbuzz export as career and phase training. It rejects an omitted or different source archive/export, duplicated fixture IDs, and eligible fixtures missing from training input. Rebuilt live artifacts bind to the hashes of the career results, innings contexts and phases. The current released artifact remains usable until the new data is obtained. No additional historical deliveries were acquired in this patch.

After the match, with a legal, verified delivery export and the matching published archive, run in a separate checkout:

```bash
python build_career_evidence.py /path/to/t20s_male_json.zip --cricbuzz-export /path/to/authorized.json
python merge_scorecard_supplement.py
python phase_forecasts.py --from-processed
python career_forecasts.py
python train_live.py /path/to/t20s_male_json.zip --cricbuzz-export /path/to/authorized.json
python -m unittest discover -s tests -p 'test_live_training_inputs.py' -v
```

Review held-out performance, dataset and fixture-level reconciliation before deploying any retrained artifact. Today's published pre-match cards should remain immutable. The training cutoff must be updated deliberately for future fixtures, but never to include a fixture being predicted.


## Multi-source pre-match update (staged 27 December 2026)

The source-of-truth inputs are the three compressed career CSVs and their
provenance manifest. In addition to the Cricsheet archive, the supplementary
Afghanistan T20I result/innings ledger uses public scorecard and result pages,
including CricScore/Crickrida, TheSportsDB, Cricbuzz, ICC and BCCI. See the
per-row source and cross-check URLs in `data/raw/afghanistan_scorecard_context.csv`.
Some pages mirror the same underlying data; agreement is not proof of an
independent delivery feed. The ledger contains 170 completed decisive results
and includes three Super Over winners for the match-result model only.
One no-result match, shortened innings, Super Overs and unresolved conflicting
innings totals are excluded from the applicable training targets.
`data/raw/verified_scorecard_phases.csv` adds 24 individually checked Cricbuzz
first-innings phase aggregates, using the listed scorecards' powerplay runs,
fall of wickets, and batting sixes. No delivery events were reconstructed.

After deduplication the expanded candidate contains 3,781 decisive results,
3,497 eligible first-innings contexts, and 3,356 first-innings phase records.
The archive-based player encounter datasets are unchanged. Afghanistan now has
scorecard-based outcome, score, chase and phase forecasts, but delivery-based
player encounters remain unavailable. The phase dataset is not complete for
all Afghanistan matches or all newly added scorecards. The live model is not
retrained in this update; it still uses the previously verified delivery archive.
The cutoff remains strictly before 27 December 2026.

To repeat the training on the checked-in historical tables:

```bash
python merge_scorecard_supplement.py
python phase_forecasts.py --from-processed
python career_forecasts.py
python -m unittest discover -s tests -p 'test_scorecard_supplement.py' -v
```

For an archive rebuild, first run build_career_evidence.py with the matching
archive and any authorized delivery export; rebuild/merge phase history using
the documented commands before training. Run the merge after the original raw
data builders; it is idempotent. The candidate held-out 2026 match-winner
accuracy is 70.2% (581 matches); the pre-toss first-innings forecast MAE is
35.32 runs. The 27 December published prediction is preserved exactly in
`artifacts/published_2026_12_27.json`; the candidate forecast artifact is
separate, not an alteration of that published prediction. The production
branch is intentionally left unchanged during the live match.
