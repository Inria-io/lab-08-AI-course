import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)


def train(out, days=200, fee=200, seed=1, *extra):
    return run("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra)


@pytest.fixture
def good(tmp_path):
    path = tmp_path / "good.ckpt"
    assert train(path).returncode == 0
    return path


def assert_clean_failure(result, out=None):
    assert result.returncode != 0
    assert result.stderr.strip()
    assert "Traceback" not in result.stderr
    if out is not None:
        assert not Path(out).exists()


def test_evaluate_output_shape(good):
    result = run("evaluate", good)
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
            "q_sha256"} <= set(data)
    assert data["days_trained"] == 200 and data["fee"] == 200 and data["seed"] == 1
    assert len(data["policy"]) == 11
    assert data["regret"] == pytest.approx(data["optimum"] - data["score"])


def test_resume_equals_single_run(tmp_path):
    one, two = tmp_path / "one.ckpt", tmp_path / "two.ckpt"
    assert train(one, 300).returncode == 0
    assert train(two, 120).returncode == 0
    assert train(two, 180, 200, 1, "--resume", two).returncode == 0
    assert json.loads(run("evaluate", one).stdout) == json.loads(run("evaluate", two).stdout)


def test_same_command_same_table(tmp_path):
    a, b = tmp_path / "a.ckpt", tmp_path / "b.ckpt"
    train(a)
    train(b)
    assert json.loads(run("evaluate", a).stdout)["q_sha256"] == \
        json.loads(run("evaluate", b).stdout)["q_sha256"]


def test_compare(tmp_path):
    result = run("compare", "--fee", 200, "--days", 500, "--n-seeds", 2)
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert data["fee"] == 200 and data["days"] == 500 and data["n_seeds"] == 2
    assert len(data["routes"]) == 3
    assert {"route", "runs", "regret_mean", "score_sd"} <= set(data["routes"][0])


def test_missing_checkpoint(tmp_path):
    out = tmp_path / "o.ckpt"
    assert_clean_failure(train(out, 50, 200, 1, "--resume", tmp_path / "nope.ckpt"), out)
    assert_clean_failure(run("evaluate", tmp_path / "nope.ckpt"))


def test_truncated_checkpoint(good, tmp_path):
    text = good.read_text()
    bad = tmp_path / "bad.ckpt"
    bad.write_text(text[: len(text) // 2])
    out = tmp_path / "o.ckpt"
    assert_clean_failure(train(out, 50, 200, 1, "--resume", bad), out)
    assert_clean_failure(run("evaluate", bad))


def test_garbage_checkpoint(tmp_path):
    bad = tmp_path / "bad.ckpt"
    bad.write_bytes(b"\x00\xff not a checkpoint")
    assert_clean_failure(run("evaluate", bad))


def test_unknown_format_version(good, tmp_path):
    doc = json.loads(good.read_text())
    doc["format_version"] = 99
    bad = tmp_path / "bad.ckpt"
    bad.write_text(json.dumps(doc))
    out = tmp_path / "o.ckpt"
    assert_clean_failure(train(out, 50, 200, 1, "--resume", bad), out)


def test_tampered_checkpoint(good, tmp_path):
    doc = json.loads(good.read_text())
    doc["payload"]["fee"] = 100
    bad = tmp_path / "bad.ckpt"
    bad.write_text(json.dumps(doc))
    assert_clean_failure(run("evaluate", bad))


BAD_ARGS = [("--days", "0"), ("--days", "-5"), ("--days", "abc"), ("--fee", "-1"),
            ("--fee", "1.5"), ("--seed", "-1"), ("--alpha", "0"), ("--alpha", "1.5"),
            ("--half-life", "0"), ("--epsilon", "2"), ("--epsilon", "nan")]


@pytest.mark.parametrize("flag,value", BAD_ARGS)
def test_argument_out_of_range(flag, value, tmp_path):
    out = tmp_path / "o.ckpt"
    base = {"--fee": "200", "--days": "50", "--seed": "1", "--out": str(out), flag: value}
    result = run("train", *[x for item in base.items() for x in item])
    assert_clean_failure(result, out)


@pytest.mark.parametrize("missing", ["--fee", "--days", "--seed", "--out"])
def test_missing_argument(missing, tmp_path):
    out = tmp_path / "o.ckpt"
    base = {"--fee": "200", "--days": "50", "--seed": "1", "--out": str(out)}
    del base[missing]
    assert_clean_failure(run("train", *[x for item in base.items() for x in item]), out)


def test_compare_needs_two_seeds():
    assert_clean_failure(run("compare", "--fee", 0, "--days", 100, "--n-seeds", 1))


@pytest.mark.parametrize("extra", [("--seed", 2), ("--fee", 100), ("--epsilon", 0.1),
                                   ("--alpha", 0.3), ("--half-life", 10)])
def test_resume_mismatch(extra, good, tmp_path):
    out = tmp_path / "o.ckpt"
    args = {"--fee": 200, "--seed": 1}
    args[extra[0]] = extra[1]
    cmd = ["train", "--days", 50, "--out", out, "--resume", good]
    for flag, value in args.items():
        cmd += [flag, value]
    if extra[0] not in args or extra[0] in ("--alpha", "--half-life", "--epsilon"):
        cmd += [extra[0], extra[1]]
    result = run(*cmd)
    assert_clean_failure(result, out)
