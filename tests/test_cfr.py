"""Basic unit tests: regret update and strategy normalisation."""

from __future__ import annotations

import numpy as np
import pytest

from pokergto.cfr import InfoSetNode, normalize_strategy, regret_matching
from pokergto.cfr_plus import InfoSetNodePlus


def test_regret_matching_uniform_when_all_zero() -> None:
    r = np.zeros(4, dtype=np.float64)
    sigma = regret_matching(r)
    assert np.allclose(sigma, 0.25)
    assert np.isclose(sigma.sum(), 1.0)


def test_regret_matching_proportional_to_positive() -> None:
    r = np.array([2.0, 1.0, -5.0, 0.0])
    sigma = regret_matching(r)
    expected = np.array([2 / 3, 1 / 3, 0.0, 0.0])
    assert np.allclose(sigma, expected)
    assert np.isclose(sigma.sum(), 1.0)


def test_regret_matching_ignores_all_negative() -> None:
    r = np.array([-1.0, -2.0, -3.0])
    sigma = regret_matching(r)
    # All <=0 means uniform fallback
    assert np.allclose(sigma, 1.0 / 3)


def test_normalize_strategy_zero_vector() -> None:
    s = np.zeros(3)
    out = normalize_strategy(s)
    assert np.allclose(out, 1.0 / 3)


def test_normalize_strategy_nonzero() -> None:
    s = np.array([1.0, 3.0])
    out = normalize_strategy(s)
    assert np.allclose(out, [0.25, 0.75])


def test_info_set_node_regret_update() -> None:
    node = InfoSetNode(3)
    # u(a) - u_node = [0.5, 0, -0.5], cf reach = 2.0
    action_utils = np.array([1.0, 0.5, 0.0])
    node_util = 0.5
    cf_reach = 2.0
    node.update_regret(action_utils, node_util, cf_reach)
    expected = cf_reach * (action_utils - node_util)
    assert np.allclose(node.cumulative_regret, expected)


def test_info_set_node_strategy_accumulates() -> None:
    node = InfoSetNode(2)
    s = np.array([0.3, 0.7])
    node.update_strategy(s, own_reach=2.0)
    node.update_strategy(s, own_reach=0.5)
    assert np.allclose(node.cumulative_strategy, 2.5 * s)
    avg = node.average_strategy()
    assert np.isclose(avg.sum(), 1.0)
    assert np.allclose(avg, s)


def test_info_set_node_current_strategy_is_probability() -> None:
    rng = np.random.default_rng(42)
    node = InfoSetNode(4)
    node.cumulative_regret = rng.standard_normal(4) * 3.0
    sigma = node.current_strategy()
    assert sigma.shape == (4,)
    assert np.all(sigma >= 0.0 - 1e-12)
    assert np.isclose(sigma.sum(), 1.0)


def test_info_set_node_plus_regret_is_nonnegative() -> None:
    node = InfoSetNodePlus(3)
    # Induce a negative value: utilities below node's
    action_utils = np.array([0.0, -1.0, -2.0])
    node_util = -0.5
    node.update_regret(action_utils, node_util, 1.0)
    assert np.all(node.cumulative_regret >= 0.0)


def test_info_set_node_plus_linear_averaging() -> None:
    node = InfoSetNodePlus(2)
    s = np.array([0.2, 0.8])
    node.update_strategy(s, own_reach=1.0, iteration=1)
    node.update_strategy(s, own_reach=1.0, iteration=10)
    assert np.allclose(node.cumulative_strategy, 11 * s)
    avg = node.average_strategy()
    assert np.isclose(avg.sum(), 1.0)
    assert np.allclose(avg, s)
