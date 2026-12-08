# lab-08-AI-course: a Q-learner that remembers

`shoplearn` trains tabular Q-learning (gamma = 0.95) on the Lab 07 inventory shop,
saves a checkpoint, and resumes from it. Training A days and then B days gives
exactly the same table as training A + B days in one go.

## Install (Python 3.12)

```
git clone https://github.com/Inria-io/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
```

## Run the tests

```
python -m pytest
```

## Train, resume, evaluate

```
python -m shoplearn train --fee 200 --days 3000 --seed 0 --out run.ckpt
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume run.ckpt --out run.ckpt
python -m shoplearn evaluate run.ckpt
```

`evaluate` prints one JSON object (days_trained, fee, seed, score, optimum, regret,
policy, q_sha256). Optional training flags: `--alpha` (default 0.5), `--half-life`
(default 50, `inf` allowed), `--epsilon` (default 0.2). On resume, `--fee` and `--seed`
are required and must match the file; the optional flags must match if given.

## Compare the three routes

```
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Errors

A missing, damaged or unsupported checkpoint, a bad argument, or a resume whose settings
do not match the file gives exit code 1 (2 for command-line syntax), a short message on
standard error, no traceback, and `--out` is not written.

## Layout

- `lab08_core.py`: the supplied shop and harness (unchanged)
- `shoplearn/learners.py`: `bellman_backup`, `epsilon_greedy`, `q_update` from Lab 07
- `shoplearn/trainer.py`: resumable training loop and evaluation
- `shoplearn/checkpoint.py`: checkpoint file (JSON, version 1, SHA-256 checksum)
- `shoplearn/cli.py`: command line
- `tests/`: unit and command-line tests; CI in `.github/workflows/tests.yml`
- `DESIGN.md`: design decisions and AI-use declaration
