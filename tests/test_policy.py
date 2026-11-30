import numpy as np
import pandas as pd

from kuairand_policy.policy import optimize as opt
from kuairand_policy.policy.splits import Split, split_matrix

SPLITS = [Split("a", "a", "==", 1), Split("b", "b", "==", 1)]
USERS = pd.DataFrame({"a": [1, 1, 0, 0, 1], "b": [1, 0, 1, 0, 0]})


def test_leaf_sums_match_direct_sums():
    rng = np.random.default_rng(0)
    U = rng.random((5, 3))                          # users x K score sums
    n_rows = np.ones(5)
    W = np.ones((5, 1))
    Z = split_matrix(SPLITS, USERS)
    ps = opt.pair_sums(U, n_rows, W, Z)
    tree = opt.Tree(root=0, left=1, right=1)
    pol = opt.Policy(SPLITS, tree, np.zeros((4, 3)), ["x", "y", "z"])
    leaf = pol.leaf_of(USERS)
    direct = np.stack([U[leaf == l].sum(axis=0) / 5 for l in range(4)])
    assert np.allclose(opt.leaf_values(tree, ps)[:, 0, :], direct)
    assert opt.leaf_counts(tree, opt.count_sums(Z)).tolist() == [np.sum(leaf == l) for l in range(4)]


def test_leaf_order_matches_description():
    pol = opt.Policy(SPLITS, opt.Tree(root=0, left=1, right=None), np.zeros((3, 2)), ["x", "y"])
    assert pol.describe() == ["NOT a AND b", "NOT a AND NOT b", "a"]
    assert pol.leaf_of(USERS).tolist() == [2, 2, 0, 1, 2]


def test_lp_respects_cap_and_constraint():
    # One leaf, three groups. Objective prefers group 0; watch prefers group 2.
    obj = np.array([[[3.0, 2.0, 1.0]]])
    watch = np.array([[[0.0, 0.0, 1.0]]])
    p, value = opt.solve_leaves(obj, rho=1.0)
    assert np.allclose(p, [[1, 0, 0]])
    p, _ = opt.solve_leaves(obj, rho=0.5)
    assert np.allclose(p, [[0.5, 0.5, 0]])
    p, _ = opt.solve_leaves(obj, rho=1.0, watch=watch, watch_min=np.array([0.3]))
    assert np.allclose(p, [[0.7, 0, 0.3]])
    assert opt.solve_leaves(obj, rho=1.0, watch=watch, watch_min=np.array([2.0])) is None


def test_json_round_trip(tmp_path):
    pol = opt.Policy(SPLITS, opt.Tree(root=1), np.array([[0.25, 0.75], [1.0, 0.0]]), ["x", "y"])
    pol.to_json(tmp_path / "p.json")
    back = opt.Policy.from_json(tmp_path / "p.json")
    assert np.allclose(back.probs_for(USERS), pol.probs_for(USERS))
