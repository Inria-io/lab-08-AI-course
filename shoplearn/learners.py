"""The three functions from Lab 07, unchanged (same signatures)."""
from __future__ import annotations

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * V[s2]."""
    expected_next = np.einsum("ast,t->sa", p_next, v)
    return reward + gamma * expected_next


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon a uniformly random legal order, otherwise the best legal one."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(np.argmax(q[state]))  # q holds -inf for orders that do not fit


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """One Q-learning step on q[state, action], in place. No termination: the shop never ends."""
    best_next = np.max(q[next_state][mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
