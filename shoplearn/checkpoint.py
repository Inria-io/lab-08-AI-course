"""Checkpoint file: everything the training loop needs to continue as if it had never stopped."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

FORMAT_VERSION = 1


class CheckpointError(Exception):
    """A checkpoint cannot be read, written or trusted."""


@dataclass(frozen=True, eq=False)
class Checkpoint:
    """State of a training run after ``days_trained`` days."""

    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    agent_rng: dict[str, Any]
    env: dict[str, Any]


def _encode(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f8").tobytes()).decode("ascii")


def _decode(text: Any, shape: tuple[int, int]) -> np.ndarray:
    raw = base64.b64decode(text.encode("ascii"), validate=True)
    if len(raw) != shape[0] * shape[1] * 8:
        raise ValueError("array has the wrong size")
    return np.frombuffer(raw, dtype="<f8").astype(np.float64).reshape(shape)


def _checksum(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _int(value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"bad integer {value!r}")
    return value


def save(ck: Checkpoint, path: str | os.PathLike[str]) -> None:
    """Write the checkpoint atomically (temporary file, then rename)."""
    payload = {
        "fee": ck.fee, "seed": ck.seed, "alpha": ck.alpha,
        "half_life": repr(float(ck.half_life)), "epsilon": ck.epsilon,
        "days_trained": ck.days_trained,
        "q": _encode(ck.q), "visits": _encode(ck.visits),
        "agent_rng": ck.agent_rng, "env": ck.env,
    }
    doc = {"format_version": FORMAT_VERSION, "payload": payload, "checksum": _checksum(payload)}
    directory = os.path.dirname(os.path.abspath(path))
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".ckpt-", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
        raise CheckpointError(f"cannot write {path}: {exc.strerror or exc}") from exc


def load(path: str | os.PathLike[str]) -> Checkpoint:
    """Read and fully validate a checkpoint. Raises CheckpointError with a short message."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc.strerror or exc}") from None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise CheckpointError(f"checkpoint {path} is damaged (not valid JSON, truncated?)") from None
    if not isinstance(doc, dict) or "format_version" not in doc:
        raise CheckpointError(f"checkpoint {path} is damaged (no format version)")
    if doc["format_version"] != FORMAT_VERSION:
        raise CheckpointError(
            f"checkpoint {path} has format version {doc['format_version']!r}; "
            f"this program reads version {FORMAT_VERSION}")
    payload = doc.get("payload")
    try:
        intact = isinstance(payload, dict) and doc.get("checksum") == _checksum(payload)
    except (ValueError, TypeError):
        intact = False
    if not intact:
        raise CheckpointError(f"checkpoint {path} is damaged (checksum does not match)")
    try:
        return _parse(payload)
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        raise CheckpointError(f"checkpoint {path} is inconsistent: {exc}") from None


def _parse(payload: dict[str, Any]) -> Checkpoint:
    fee = _int(payload["fee"], 0)
    seed = _int(payload["seed"], 0)
    days = _int(payload["days_trained"], 0)
    alpha = float(payload["alpha"])
    half_life = float(payload["half_life"])
    epsilon = float(payload["epsilon"])
    if not (0.0 < alpha <= 1.0 and half_life > 0.0 and 0.0 <= epsilon <= 1.0):
        raise ValueError("settings outside their allowed range")
    params = ShopParams(order_fixed_cost=fee)
    shape = (params.n_states, params.n_actions)
    mask = legal_mask(params)
    q = _decode(payload["q"], shape)
    visits = _decode(payload["visits"], shape)
    if not np.isfinite(q[mask]).all() or not (q[~mask] == -np.inf).all():
        raise ValueError("q table has wrong values")
    if not np.isfinite(visits).all() or (visits < 0).any() or visits[~mask].any():
        raise ValueError("visit counts are wrong")
    if int(visits.sum()) != days:
        raise ValueError("visit counts do not add up to the days trained")
    env = payload["env"]
    if not isinstance(env, dict) or env.get("stock") is None or env.get("rng") is None:
        raise ValueError("shop state is incomplete")
    InventoryEnv(params).set_state(env)  # raises ValueError if it is not a valid state
    if env["day"] != days % params.horizon:
        raise ValueError("shop day does not match the days trained")
    agent_rng = payload["agent_rng"]
    np.random.default_rng(0).bit_generator.state = agent_rng  # raises if invalid
    return Checkpoint(fee, seed, alpha, half_life, epsilon, days, q, visits, agent_rng, env)
