# StreamGuard

Music-streaming abuse detection pipeline. Given a stream of play events, it identifies users exhibiting one of four fraud patterns (skip-spam bots, loop bots, geo-hopping accounts, coordinated farms) using three independent strategies — hard rules, statistical outliers, and an unsupervised ML model — then compares them against held-out ground truth.

The project models the question a fraud analyst on a streaming platform actually faces: most accounts are legitimate, but a small fraction game the stream-counting mechanism in ways that move money to the wrong artists. The detectors are designed to be layered: rules give high-precision baseline coverage of known patterns, Isolation Forest generalises to variants of those patterns without labels, and the statistical pass provides per-feature explainability for analysts working through individual cases.

## Architecture

```
                   +----------------------+
                   | data/streams.parquet |
                   +----------+-----------+
                              |
              +---------------+---------------+
              |               |               |
              v               v               v
       +------------+  +-------------+  +-------------+
       |  Rules     |  | Statistical |  | Isolation   |
       | (thresh.)  |  | (IQR + z)   |  | Forest (ML) |
       +-----+------+  +------+------+  +------+------+
             |                |                |
             +---------+------+---------+------+
                       v                v
              +-----------------+   +-------------------+
              | flagged_users   |   | DuckDB SQL        |
              |     .csv        |   | investigations.py |
              +--------+--------+   +-------------------+
                       |
                       v
              +-----------------+
              | Streamlit       |
              | dashboard       |
              +-----------------+
```

## Fraud patterns modeled

| Pattern              | Signature                                                                       | Detector it's designed for         |
| -------------------- | ------------------------------------------------------------------------------- | ---------------------------------- |
| **Skip-spam bots**   | 500+ plays/day, almost all <30 seconds (just past the stream-counting cutoff)   | Rule + Statistical + ML            |
| **Loop bots**        | A single track played 100+ times by one user                                    | Rule + Statistical + ML            |
| **Geo-hopping**      | Same user_id appearing in 5+ countries within a 1-hour window                   | Rule + Statistical + ML            |
| **Coordinated farms**| 50+ accounts streaming the same artist within a 5-min window, same /24 subnet  | Rule (only — needs the cross-join) |

## Detection methods

- `RuleBasedDetector` — hardcoded thresholds per pattern. High precision, brittle to drift.
- `StatisticalDetector` — per-user feature engineering, flag IQR + z-score outliers. Fast, explainable, blind to coordinated patterns.
- `MLDetector` — Isolation Forest on the same engineered features, unsupervised. Generalises beyond known thresholds.

The shared features (in `src/detectors.build_user_features`): `total_streams, streams_per_day, unique_tracks, unique_artists, country_count, ip_count, avg_play_pct, short_play_ratio, max_same_track_plays, max_streams_in_hour, max_countries_in_hour`.

## Results

Evaluated against ground truth on 5,000 users (250 fraud, 4,750 legitimate):

| Detector              | Flagged | TP  | FP | FN  | Precision | Recall | F1    |
| --------------------- | ------- | --- | -- | --- | --------- | ------ | ----- |
| `rule`                |     250 | 250 |  0 |   0 | **1.000** | 1.000  | 1.000 |
| `statistical`         |     206 | 150 | 56 | 100 |     0.728 | 0.600  | 0.658 |
| `ml_isolation_forest` |     250 | 238 | 12 |  12 | **0.952** | 0.952  | 0.952 |
| Union of all three    |     309 | 250 | 59 |   0 |     0.809 | 1.000  | 0.894 |

**Recall by fraud type:**

| Pattern             | rule | statistical | ML   |
| ------------------- | ---- | ----------- | ---- |
| `skip_spam`         | 1.00 | 1.00        | 1.00 |
| `loop_bot`          | 1.00 | 1.00        | 1.00 |
| `geo_hopper`        | 1.00 | 1.00        | 1.00 |
| `coordinated_farm`  | 1.00 | **0.00**    | 0.88 |

The headline result: **Isolation Forest hits 0.95 precision / 0.95 recall** on the same population without ever seeing a label. The statistical detector misses coordinated farms entirely — individual farm accounts look like normal users; the signal only appears in the (artist, subnet, time-window) join that the rule explicitly computes. This is the textbook argument for layering detectors instead of picking one.

## How to run

```powershell
# Setup
python -m pip install -r requirements.txt

# Generate ~220k synthetic events with 4 injected fraud cohorts
python -m data.generate_data

# Run all three detectors end-to-end
python -m src.pipeline
# -> output/flagged_users.csv
# -> output/flagged_users_summary.csv

# Tests
python -m pytest tests/ -v

# Notebook walkthrough (already pre-executed)
jupyter notebook notebooks/investigation.ipynb

# Streamlit dashboard
streamlit run dashboard/app.py
```

## Sample output

```
[pipeline] loading data\streams.parquet
[pipeline] 218,939 events, 5,000 users
[pipeline] rule-based flagged   :   250 users
[pipeline] statistical flagged  :   206 users
[pipeline] ML flagged           :   250 users
[pipeline] wrote 706 detection rows (309 unique users) -> output\flagged_users.csv
```

`output/flagged_users.csv` head:

```
user_id,detection_method,reason,confidence_score
user_00012,ml_isolation_forest,anomaly_score_outlier,1.000
user_00012,rule,coordinated_farm,1.000
user_00012,statistical,country_count_outlier;max_streams_in_hour_outlier,0.87
user_00037,ml_isolation_forest,anomaly_score_outlier,0.978
user_00037,rule,skip_spam,1.000
...
```

## Layout

```
streamguard/
├── README.md
├── requirements.txt
├── data/
│   ├── generate_data.py        # synthetic generator (4 fraud cohorts)
│   └── streams.parquet         # generated dataset
├── src/
│   ├── detectors.py            # RuleBased / Statistical / ML detectors
│   ├── investigate.py          # DuckDB SQL queries
│   └── pipeline.py             # `python -m src.pipeline`
├── notebooks/
│   └── investigation.ipynb     # EDA + SQL + evaluation walkthrough
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── tests/
│   └── test_detectors.py
└── output/
    ├── flagged_users.csv
    └── flagged_users_summary.csv
```

## Tech stack

Python 3.11+ · pandas · numpy · duckdb · scikit-learn (Isolation Forest) · streamlit · matplotlib · seaborn
