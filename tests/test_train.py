import numpy as np
import pytest

from lab08_core import (ShopParams, greedy_policy, legal_mask, run_q_learning,
                        score_policy)
from shoplearn.checkpoint import load, save
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.trainer import GAMMA, new_checkpoint, train


def assert_same(a, b):
    assert a.q.tobytes() == b.q.tobytes()
    assert a.visits.tobytes() == b.visits.tobytes()
    assert a.agent_rng == b.agent_rng
    assert a.env == b.env
    assert a.days_trained == b.days_trained


@pytest.mark.parametrize("fee,seed,days,alpha,hl,eps", [
    (0, 0, 1500, 0.5, 50.0, 0.2),
    (200, 3, 2500, 0.5, 50.0, 0.2),
    (100, 1, 1000, 0.3, float("inf"), 0.1),
])
def test_train_matches_run_q_learning(fee, seed, days, alpha, hl, eps):
    ck = train(new_checkpoint(fee, seed, alpha, hl, eps), days)
    params = ShopParams(order_fixed_cost=fee)
    ref = run_q_learning(params, GAMMA, days, seed, epsilon_greedy, q_update, alpha, hl, eps)
    policy = greedy_policy(ck.q, legal_mask(params))
    assert np.array_equal(policy.probs, ref.policy.probs)
    assert score_policy(params, policy, GAMMA) == ref.score


@pytest.mark.parametrize("a,b", [(1, 1), (1, 99), (99, 1), (100, 100), (137, 262), (250, 333)])
def test_resume_equals_single_run(a, b, tmp_path):
    fresh = new_checkpoint(200, 7, 0.5, 50.0, 0.2)
    whole = train(fresh, a + b)
    first = train(fresh, a)
    path = tmp_path / "x.ckpt"
    save(first, path)
    assert_same(whole, train(load(path), b))


def test_three_sessions_equal_one(tmp_path):
    fresh = new_checkpoint(100, 2, 0.4, float("inf"), 0.15)
    ck = fresh
    path = tmp_path / "s.ckpt"
    for days in (37, 163, 300):
        save(ck, path)
        ck = train(load(path), days)
    assert_same(ck, train(fresh, 500))


def test_save_load_roundtrip_keeps_inf_and_bits(tmp_path):
    ck = train(new_checkpoint(200, 5, 0.5, 50.0, 0.2), 321)
    path = tmp_path / "r.ckpt"
    save(ck, path)
    assert_same(ck, load(path))


def test_train_does_not_change_its_input():
    fresh = new_checkpoint(200, 1, 0.5, 50.0, 0.2)
    before = fresh.q.tobytes(), dict(fresh.env)
    train(fresh, 200)
    assert (fresh.q.tobytes(), fresh.env) == before
    assert fresh.days_trained == 0
