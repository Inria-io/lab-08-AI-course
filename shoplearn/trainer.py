"""Training loop (the loop of ``run_q_learning``, cut into resumable sessions) and evaluation."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Any

import numpy as np

from lab08_core import (InventoryEnv, ShopParams, greedy_policy, legal_mask,
                        run_value_iteration, score_policy)

from .checkpoint import Checkpoint
from .learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95


def make_params(fee: int) -> ShopParams:
    """The lecture shop with a delivery fee."""
    return ShopParams(order_fixed_cost=fee)


def new_checkpoint(fee: int, seed: int, alpha: float, half_life: float,
                   epsilon: float) -> Checkpoint:
    """Day-0 state, seeded exactly as ``run_q_learning`` seeds itself."""
    params = make_params(fee)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    return Checkpoint(fee, seed, alpha, half_life, epsilon, 0, q, np.zeros(mask.shape),
                      agent_rng.bit_generator.state, env.get_state())


def train(ck: Checkpoint, days: int) -> Checkpoint:
    """Continue ``ck`` for ``days`` more days. Does not change ``ck``; replays nothing."""
    params = make_params(ck.fee)
    mask = legal_mask(params)
    q = ck.q.copy()
    visits = ck.visits.copy()
    env = InventoryEnv(params)
    env.set_state(ck.env)
    rng = np.random.default_rng(0)
    rng.bit_generator.state = ck.agent_rng
    state = env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(q, state, ck.epsilon, mask, rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = ck.alpha / (1.0 + visits[state, action] / ck.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # seed=None keeps the demand stream going
    return replace(ck, days_trained=ck.days_trained + days, q=q, visits=visits,
                   agent_rng=rng.bit_generator.state, env=env.get_state())


def evaluate(ck: Checkpoint) -> dict[str, Any]:
    """Score the greedy policy of the saved table against the value-iteration optimum."""
    params = make_params(ck.fee)
    policy = greedy_policy(ck.q, legal_mask(params), "Q-learning")
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    q_bytes = np.ascontiguousarray(ck.q, dtype="<f8").tobytes()
    return {
        "days_trained": ck.days_trained,
        "fee": ck.fee,
        "seed": ck.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": hashlib.sha256(q_bytes).hexdigest(),
    }
