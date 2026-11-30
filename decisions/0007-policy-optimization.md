# 0007. Policy optimization

- **Status:** accepted (rho, B and tau grid provisional: to be chosen on validation)
- **Date:** 2026-11-30
- **Owner:** Iris Wu

## Context

Proposal eq. 9: a shallow tree whose leaves hold category probabilities, maximizing engagement subject to
watch time >= (1 - delta) x the watch-time-maximizing policy pi^W, hate <= tau, and a per-category share cap
rho. The instructor asked for constraints that hold robustly, not just on the training estimate. Two questions
were open: which robust variant, and rho.

## Decision

- **Trees:** depth <= 2 (1-4 leaves) built from 24 readable yes/no splits (`policy/splits.py`): activity
  level, follows, fans, account age, streamer, author, past engagement, history volume and watch rate
  (terciles of training users), and per group "share above median" or "watched before". Every tree with at
  least 1,000 training users per leaf is tried (13,825 trees).
- **Leaf probabilities:** for a fixed tree all values are linear in p, so an LP (scipy HiGHS) finds them.
  Tables: table 0 = full training sample; tables 1-30 = user-bootstrap resamples (decision 0006).
  **Nominal** constrains table 0 only; **robust** constrains every table (31 watch rows + 31 hate rows).
  pi^W is the best watch-time tree in the same class; its value on each table is the watch reference.
- **Search objective:** engagement on table 0, among feasible trees.
- **Defaults (provisional):** rho = 0.5, B = 30, delta in {0.02, 0.05, 0.1, 0.2}, tau in {none, 0.10%,
  0.09%, 0.08%} (benchmark hate rates on train are 0.089%-0.121%).
- **Variants:** nominal DR, robust DR, nominal DM (scores and pi^W from DM), plus benchmarks: uniform, best
  fixed group, pi^W, unconstrained engagement tree. All policies are evaluated with DR.

## Alternatives compared

- **Robust over the 5 cross-fit folds:** cheaper (5 rows per constraint) but only 5 resamples; bootstrap
  tables also give the train-side satisfaction rate. Kept possible (fold ids are stored).
- **Lower confidence bound (mean - z x SE):** smoother, but not linear in p for a fixed tree (SE depends on p).
- **Joint mixed-integer search (optimal trees):** exhaustive search over a fixed candidate set gives the same
  optimum within that set and is simple; with the pairwise-sum shortcut one LP takes ~2-4 ms.
- **Greedy tree:** faster but can miss trees; not needed at 13,825 trees.

## Evidence

`results/tables/policy_values.csv`, `results/policies/*.json` (seed 0; the full grid takes 17 min).

| | Nominal DR | Robust DR | Nominal DM |
|---|---|---|---|
| Settings feasible | 16/16 | 10/16 (infeasible: delta <= 0.05 with any tau) | 16/16 |
| Constraints met on train bootstrap tables (mean) | 43% | 100% (by construction) | 2% |
| Watch constraint met on val | 2/16 | 6/10 | 0/16 |
| Hate constraint met on val (tau set) | 2/12 | 1/6 | 0/12 |
| Mean val engagement | 0.567% | 0.581% | 0.560% |

Benchmarks on val (DR): uniform 0.515% engagement / 8.59% long view / 0.141% hate; best fixed group (lifestyle)
0.610% / 8.37% / 0.126%; pi^W 0.555% / 12.99% / 0.104%; unconstrained engagement tree 0.604% / 9.32% / 0.118%
(0.750% on train: the tree search overfits without constraints).

## Consequences

- Robustness works for watch time: robust trees keep the watch constraint out of sample far more often.
- It does not fix hate: val has more hate than train (uniform 0.141% vs 0.121%), a difference between user
  groups that resampling training users cannot cover. tau should be set relative to each split's baseline, or
  the hate constraint reported as exploratory (decision 0004).
- Engagement gains over the best fixed group are within noise on val (SE about 0.06 pp).
- rho = 0.5 binds in almost every leaf, so leaves are 50/50 pairs of groups; rho shapes the policies more than
  delta. rho, B and the tau grid are chosen on validation in the next step; test is still untouched.
