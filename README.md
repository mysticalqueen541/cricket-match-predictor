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

Deploy the main branch with main file path `app.py` and Python 3.12. The hosted dashboard uses the smaller `requirements.txt` and does not train on startup. It loads the verified pre-match forecast in `artifacts/prediction.json`, and only imports native XGBoost (`artifacts/model.ubj`) for changed team/venue scenarios. The three dashboard pages render individually on demand. The dataset hash, forecast metadata, model hash and original fixture are verified before serving predictions. The selected model and probabilities are unchanged.

If Community Cloud remains on “Your app is in the oven”, inspect Manage app → logs for package installation or launch errors. Reboot the app after the new GitHub commit is pulled; do not repeatedly redeploy while dependencies are installing.

For scraping, retraining or running the full offline tests, first install `python -m pip install -r requirements-training.txt`. Training exports a fresh prediction report and native XGBoost artifact when XGBoost is selected. The original joblib remains available for offline code. A future non-XGBoost selection requires training dependencies for interactive inference.

The new match centre uses dark navy panels, cyan and amber team accents, side-by-side team profile cards, venue statistics, head-to-head results and a prominent forecast. `assets/dashboard.css` controls the presentation and `.streamlit/config.toml` defines the theme. The model and source data are unchanged.

```powershell
python -m streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501). Match Predictor shows side-by-side team records, last-5 and last-10 form, 2026 wins/losses, venue records and the head-to-head score and recent meetings. Choose two distinct teams and a venue, then use Predict match winner when changing the scenario. The default India–Sri Lanka forecast appears immediately from the verified artifact; no training or scraping occurs at startup. Other match-ups are hypothetical. The app has a single page; comparison, match history and methodology are integrated into the predictor. Methodology, model evaluation and source downloads are available in an expandable section. The Match Predictor also shows actual 2026 batting and bowling leaders, batting-first and chasing win rates, and historical venue scoring. These are descriptive statistics, not model inputs or confirmed playing XIs. No toss forecast, pitch conditions or live scores are inferred. All training artifacts and model data are unchanged.

### Single-page match predictor

Select both teams and venue at the top, then predict. The same page shows the winner forecast, team profiles, venue, head-to-head, historical toss and target/chase explorer, and direct player battles. Use the optional scenario inputs to inspect actual historical outcomes rather than changing the pre-match model. A target band of ±10 runs is used, across venues. Direct player battles include recorded 2026 players with at least 12 balls against each other since 2022. No pitch or confirmed XI is assumed. For India–Sri Lanka, player leaderboards and battles are filtered to the series squads sourced from the 24 December Cricbuzz match information. The two 22/24 December scorecards are separately transcribed into data/raw/december_series_scorecards.json, reconciled against innings totals, legal balls and wickets, and merged by series_supplement.py into descriptive player, venue, innings and chase records. No ball-by-ball matchups are inferred from scorecards. Model/training files are unchanged. The match context tables are compressed CSVs to keep deployment lightweight; rebuild with `python build_match_context.py /path/to/t20s_male_json.zip` after rebuilding cricket insights.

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
  assets/dashboard.css   Dashboard styles
  .streamlit/config.toml Dashboard theme
  config.py              Paths, date bounds and fixture
  collect_data.py        ESPN importer + offline and Cricsheet paths
  build_cricket_insights.py  Rebuild descriptive player/venue/innings CSVs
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
