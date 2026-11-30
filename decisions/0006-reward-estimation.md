# 0006. Reward estimation

- **Status:** accepted
- **Date:** 2026-11-30
- **Owner:** Iris Wu

## Context

The policy step needs, for every exposure and each of the 11 groups, an estimate of the outcome had that group
been shown (proposal eqs. 1-5), for engagement, long view and hate. Only the shown group is observed.

## Decision

- **Outcome models m_a(x):** one LightGBM classifier per outcome on user features X plus `group`
  (7 leaves, >= 500 rows per leaf, 200 trees, learning rate 0.03, row/column subsampling 0.8, seed 0).
- **Cross-fitting on train:** 5 folds by user; each train row is predicted by the model fit on the other folds.
  Val and test rows are predicted by one model fit on all of train, so no evaluation row is ever seen in fitting.
- **Scores:** DM = m_a(x); IPW = 1{A=a} Y / e_a; DR = m_a(x) + 1{A=a}(Y - m_a(x)) / e_a, with e_a from
  `propensity.csv` (decision 0005). DR is the main input to the policy step; DM is kept for the DM-vs-DR
  comparison. Only m_a(x) is stored (`data/scores/predictions_*.parquet`); scores are rebuilt with
  `rewards.scores()`.
- **Uncertainty / robust tables:** user-level bootstrap weights (`rewards.bootstrap_user_weights`, B = 30,
  seed 0): resample b counts each row as often as its user was drawn. The fold id is stored too, so the policy
  step can also use per-fold tables. Which one the robust constraints use is still open.

## Alternatives compared

Validation log loss improvement over a constant prediction (`y_engage` / `y_watch` / `y_hate`):

| Model | Improvement | Fit time |
|---|---|---|
| Group only | 0.1% / 1.0% / 0.5% | - |
| **Small: 7 leaves, min 500, 200 trees (chosen)** | **13.5% / 6.5% / 3.5%** | 3 s |
| Medium: 15 leaves, min 200, 300 trees | 13.9% / 6.7% / 0.6% | 5 s |
| Large: 31 leaves, min 50, 500 trees | 12.8% / 6.8% / -11.6% | 9 s |

Medium is marginally better on engagement and watch, but overfits hate. One setting for all three outcomes is
simpler to explain. Logistic regression was not tried: it would need hand-made group x feature interactions to
let the best group differ between users.

## Evidence

From `results/tables/reward_model_quality.csv` and `reward_values.csv` (seed 0; reruns are identical):

- Validation AUC: engagement 0.80, long view 0.69, hate 0.73. Mean prediction vs. observed: 0.49% vs 0.51%,
  8.6% vs 8.7%, 0.09% vs 0.12% (val has more hate than train: 0.125% vs 0.107%).
- Personalization signal: the best group for engagement differs from the overall best for 20% of val rows;
  for hate 10%; for long view 0% (comedy is best for every row).
- DR vs. IPW: standard errors of "always show group a" are almost the same (ratio 0.98-1.00), because outcomes
  are rare and the model explains little per-row noise. DR is still unbiased if the model is wrong (tested).
- DM vs. DR: DM differs from DR by up to 4.5 standard errors (long view, train), so DM is biased for some
  groups; this motivates the DM-vs-DR policy comparison.
- "Always show group a", DR on val: engagement 0.35% (games) to 0.61% (music), SE about 0.06 pp; long view 4.9%
  (dance) to 13.6% (comedy), SE about 0.25 pp; hate 0.07% (food) to 0.35% (dance), SE about 0.03 pp.
  The best engagement group differs between train (lifestyle, 0.68%) and val (music, 0.61%).

## Consequences

Engagement differences between groups are only a few standard errors, and the best group is not stable across
splits, so the robust constraints and held-out evaluation matter. A watch-time-maximizing policy without a share
cap would show only comedy. The whole step takes about 100 s.
