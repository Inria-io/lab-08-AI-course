"""Command line: train, evaluate, compare. Errors give a short message and a non-zero exit code."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Callable, Sequence

from lab08_core import compare_strategies

from .checkpoint import Checkpoint, CheckpointError, load, save
from .learners import bellman_backup, epsilon_greedy, q_update
from .trainer import GAMMA, evaluate, make_params, new_checkpoint, train

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


class UserError(Exception):
    """The command line is fine syntactically but cannot be carried out."""


def _int_at_least(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}, got {value}")
        return value
    return parse


def _float_in(name: str, low: float, high: float, low_open: bool) -> Callable[[str], float]:
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
        too_low = value <= low if low_open else value < low
        if math.isnan(value) or too_low or value > high:
            bracket = "(" if low_open else "["
            raise argparse.ArgumentTypeError(f"{name} must be in {bracket}{low}, {high}], got {text}")
        return value
    return parse


def _half_life(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if math.isnan(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"half-life must be > 0 (inf allowed), got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shoplearn", allow_abbrev=False,
                                     description="Q-learning for the Lab 07 shop.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", allow_abbrev=False, help="train and save a checkpoint")
    p.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    p.add_argument("--days", type=_int_at_least(1), required=True, help="days to train, >= 1")
    p.add_argument("--seed", type=_int_at_least(0), required=True, help="seed, integer >= 0")
    p.add_argument("--out", required=True, help="checkpoint file to write")
    p.add_argument("--resume", help="checkpoint file to continue from")
    p.add_argument("--alpha", type=_float_in("alpha", 0.0, 1.0, True), default=None)
    p.add_argument("--half-life", type=_half_life, default=None)
    p.add_argument("--epsilon", type=_float_in("epsilon", 0.0, 1.0, False), default=None)
    p.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", allow_abbrev=False, help="score a checkpoint")
    e.add_argument("file", help="checkpoint file")
    e.set_defaults(func=cmd_evaluate)

    c = sub.add_parser("compare", allow_abbrev=False, help="run the three routes of Lab 07")
    c.add_argument("--fee", type=_int_at_least(0), required=True)
    c.add_argument("--days", type=_int_at_least(1), required=True)
    c.add_argument("--n-seeds", type=_int_at_least(2), required=True)
    c.set_defaults(func=cmd_compare)
    return parser


def _check_match(ck: Checkpoint, args: argparse.Namespace) -> None:
    problems = []
    if args.fee != ck.fee:
        problems.append(f"--fee {args.fee} but the checkpoint has {ck.fee}")
    if args.seed != ck.seed:
        problems.append(f"--seed {args.seed} but the checkpoint has {ck.seed}")
    for flag, given, saved in (("--alpha", args.alpha, ck.alpha),
                               ("--half-life", args.half_life, ck.half_life),
                               ("--epsilon", args.epsilon, ck.epsilon)):
        if given is not None and given != saved:
            problems.append(f"{flag} {given} but the checkpoint has {saved}")
    if problems:
        raise UserError("resume settings do not match the checkpoint: " + "; ".join(problems))


def cmd_train(args: argparse.Namespace) -> int:
    if os.path.isdir(args.out):
        raise UserError(f"--out is a directory: {args.out}")
    if not os.path.isdir(os.path.dirname(os.path.abspath(args.out))):
        raise UserError(f"directory of --out does not exist: {args.out}")
    if args.resume is not None:
        ck = load(args.resume)
        _check_match(ck, args)
    else:
        ck = new_checkpoint(
            args.fee, args.seed,
            DEFAULT_ALPHA if args.alpha is None else args.alpha,
            DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            DEFAULT_EPSILON if args.epsilon is None else args.epsilon)
    ck = train(ck, args.days)
    save(ck, args.out)
    print(f"trained {args.days} days (total {ck.days_trained}); saved to {args.out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    print(json.dumps(evaluate(load(args.file))))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    cmp = compare_strategies(make_params(args.fee), GAMMA, backup=bellman_backup,
                             choose_action=epsilon_greedy, update=q_update,
                             q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    routes = [{"route": r["route"], "runs": r["runs"], "regret_mean": r["regret_mean"],
               "score_sd": r["score_sd"]} for r in cmp.rows()]
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": cmp.optimum, "routes": routes}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (UserError, CheckpointError, OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
