# Data

`processed/` is committed: you can load it directly (e.g. `pd.read_parquet("data/processed/exposures.parquet")`).
The same tables are also in `processed/csv/` for reading in a spreadsheet; code should use the parquet files
(smaller, faster, keeps column types).
`raw/` is not (195 MB, public on Zenodo); download it only to rebuild `processed/`.

**If you change the data code**, rebuild and commit `processed/` in the same pull request, so the files always
match the code.

## Rebuild it

From the repo root:

```bash
pip install -e ".[dev]"
./scripts/download_data.sh       # data/raw/: KuaiRand-Pure (47 MB download, 195 MB unpacked) + category labels
python scripts/prepare_data.py   # data/processed/ (12 MB) and results/tables/data_coverage.csv, ~6 s
```

## What ends up here

**`raw/`** (from the scripts, unchanged)

| File | Records | Used for |
|---|---|---|
| `KuaiRand-Pure/data/log_random_4_22_to_5_08_pure.csv` | 1,186,059 random exposures | rows of the dataset and outcomes |
| `KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv` | 1,141,112 standard views | user history features (ends before the random window) |
| `KuaiRand-Pure/data/user_features_pure.csv` | 27,285 users | static user features |
| `kuairand_video_categories_pure.csv` | 7,583 videos | first-level category of each video |
| other `KuaiRand-Pure/data/*.csv` | | not used |

**`processed/`** (written by `scripts/prepare_data.py`)

| File | One row per | Contents |
|---|---|---|
| `exposures.parquet` | random exposure (1,176,006) | `user_id`, `video_id`, `time_ms`, `date`, `group`, `y_engage`, `y_watch`, `y_hate`, `split`, `time_test` |
| `users.parquet` | user (27,285) | features X (static + `hist_*` history, `has_history`), `split` |
| `videos.parquet` | video (7,583) | `category`, `group` |
| `propensity.csv` | group (11) | share of training exposures in that group |
| `csv/exposures_{train,val,test}.csv` | exposure, one file per split | same as `exposures.parquet` (42 + 14 + 14 MB) |
| `csv/users.csv`, `csv/videos.csv` | user, video | same as the parquet files (6 MB, 0.2 MB) |

27,000 of the 27,285 users have exposures after filtering (tab 1, categorized videos). Splits: train 701,456
exposures / 16,185 users, val 235,308 / 5,400, test 239,242 / 5,415.

Why these choices: decisions 0002-0005 in `decisions/`.

## Source and license

KuaiRand (Gao et al., CIKM 2022), https://github.com/chongminggao/KuaiRand, CC BY-SA 4.0.
Category labels: supplementary file at https://zenodo.org/records/18159199.
