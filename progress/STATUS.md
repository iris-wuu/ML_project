# Status

Current state of the project. Rewrite to the current state; change only the lines your work touches.

_Last updated: 2026-11-30_

## Done

- Agent guide (`CLAUDE.md`), status file, ADR template.
- Repo layout (ADR 0001) and proposed revisions after instructor feedback (`reports/proposal/revisions.md`).
- Use the full random-exposure data, no video subsample (ADR 0002).
- Data construction: `scripts/download_data.sh`, `scripts/prepare_data.py`, `src/kuairand_policy/data/build.py`, tests, `data/README.md`. Processed data committed in `data/processed/` (parquet for code, CSV copies in `csv/`). 1,176,006 exposures, 27,000 users, 7,525 videos, 11 groups, 60/20/20 user split (ADRs 0003-0005).

- Reward estimation: `scripts/estimate_rewards.py`, `src/kuairand_policy/estimation/rewards.py`, tests. Cross-fitted LightGBM outcome models, DM / IPW / DR scores, user-bootstrap weights; predictions in `data/scores/` (ADR 0006).

- Policy optimization: `scripts/optimize_policies.py`, `src/kuairand_policy/policy/`, tests. Depth-2 trees over 24 splits, LP leaf shares, nominal / robust / DM variants and benchmarks; 46 policies in `results/policies/`, values in `results/tables/policy_values.csv` (ADR 0007). Robust meets the watch constraint on val in 6/10 settings vs 2/16 nominal; hate constraint fails on val for all.

## In progress

- _(none)_

## Next

- Agree on the revisions (robust constraints over bootstrap / cross-fit reward tables; held-out trade-off curves and constraint-satisfaction rates as the deliverable).
- Validation selection: choose rho, B, depth and a tau definition (absolute vs relative to baseline) on val; then test evaluation (trade-off curves, constraint-satisfaction rates, benchmark table, tree plot, time-split check).

## Blockers / open questions

- Robust constraints use bootstrap tables (ADR 0007); folds remain an option.
- rho = 0.5 is provisional and binds in almost every leaf: choose on val.
- Hate: val has more hate than train, so absolute tau fails out of sample; use tau relative to baseline or report as exploratory?
- Widen engagement (add profile visits) to double events? Add a quick-skip negative signal?
