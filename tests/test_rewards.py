import numpy as np

from kuairand_policy.estimation.rewards import assign_folds, bootstrap_user_weights, policy_value, scores


def test_scores_formulas():
    m = np.array([[0.2, 0.5], [0.1, 0.3]])
    shown = np.array([0, 1])
    y = np.array([1.0, 0.0])
    e = np.array([0.25, 0.75])
    assert np.allclose(scores(m, shown, y, e, "dm"), m)
    assert np.allclose(scores(m, shown, y, e, "ipw"), [[4, 0], [0, 0]])
    # DR = DM + correction on the shown group only.
    assert np.allclose(scores(m, shown, y, e, "dr"), [[0.2 + 0.8 / 0.25, 0.5], [0.1, 0.3 - 0.3 / 0.75]])


def test_dr_is_unbiased_with_a_wrong_model():
    # Random assignment with known propensities: DR recovers the true value even if m is wrong.
    rng = np.random.default_rng(0)
    n, e = 400_000, np.array([0.2, 0.8])
    shown = rng.choice(2, size=n, p=e)
    true_rate = np.array([0.30, 0.10])
    y = (rng.random(n) < true_rate[shown]).astype(float)
    wrong_m = np.full((n, 2), 0.5)
    gamma = scores(wrong_m, shown, y, e, "dr")
    assert np.allclose(gamma.mean(axis=0), true_rate, atol=0.01)


def test_folds_keep_users_together():
    users = np.repeat(np.arange(100), 3)
    folds = assign_folds(users, n_folds=5)
    assert all(len(set(folds[users == u])) == 1 for u in range(100))
    assert set(folds) == set(range(5))


def test_bootstrap_weights_are_per_user():
    users = np.repeat(np.arange(50), 4)
    w = bootstrap_user_weights(users, n_boot=10)
    assert w.shape == (200, 10)
    assert all((w[users == u] == w[users == u][0]).all() for u in range(50))
    assert np.allclose(w[::4].sum(axis=0), 50)  # each resample draws 50 users


def test_policy_value():
    gamma = np.array([[1.0, 3.0], [2.0, 4.0]])
    assert policy_value(gamma, np.array([1.0, 0.0])) == 1.5
    assert policy_value(gamma, np.array([[0.5, 0.5], [0.0, 1.0]])) == (2.0 + 4.0) / 2
    assert policy_value(gamma, np.array([0.0, 1.0]), weights=np.array([3.0, 1.0])) == (9 + 4) / 4
