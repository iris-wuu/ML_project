# 0001. Repository layout

- **Status:** accepted
- **Date:** 2026-11-25
- **Owner:** Iris Wu

## Context

The project has four stages (data prep, reward estimation, policy optimization, held-out evaluation) shared by
two people, and the deliverable is held-out policy performance, so train/validation/test separation must be
easy to keep.

## Decision

One installable package `src/kuairand_policy/` with one subpackage per stage (`data`, `estimation`, `policy`,
`evaluation`); `scripts/` holds one entry point per stage; `configs/` holds experiment settings; notebooks are for
exploration only. Raw data is gitignored (re-downloaded by `scripts/download_data.sh`); the processed data in
`data/processed/` (12 MB parquet, plus 76 MB of CSV copies in `data/processed/csv/` for spreadsheets,
exposures split by train/val/test to stay under GitHub's 50 MB warning) is committed so teammates can use it
without rebuilding. The reward predictions in `data/scores/` (17 MB) are committed for the same reason.

## Alternatives compared

- **Notebooks only:** fast to start, but hard to share code, review, and rerun the full sweep over delta/tau.
- **Flat `src/` scripts:** simpler, but estimation and evaluation code would be duplicated across scripts.
- **Processed data gitignored too:** keeps generated files out of git, but everyone must rebuild (about a
  minute) before seeing any data.
- **Raw data committed:** 195 MB, one file about 87 MB (GitHub limit 100 MB), and already public on Zenodo.

## Evidence

None needed beyond the pipeline structure in the proposal (Sections 2 and 5).

## Consequences

Each stage writes files the next reads, so stages can be rerun independently (e.g. new delta/tau without
refitting nuisance models). Whenever the data code changes, rerun `scripts/prepare_data.py` and commit
`data/processed/` in the same pull request, so the files always match the code.
