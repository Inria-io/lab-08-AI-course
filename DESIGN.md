# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table, shape (11, 11), `-inf` on orders that do not fit | Saved | It is the result of training; it cannot be rebuilt without replaying every day. |
| Visit counts per (state, order) | Saved | The step size is `alpha / (1 + n / half_life)`, so the next update depends on how often each pair was visited. Without them a resumed run uses the wrong step sizes and the table differs. |
| State of the agent's random generator (exploration) | Saved | The next epsilon-greedy draw must continue the same stream. |
| State of the shop: stock, day inside the 100-day episode, state of the demand generator | Saved (`InventoryEnv.get_state`) | The next demand and the moment of the next reset must be the same as in an unbroken run. |
| Days trained, fee, seed, alpha, half-life, epsilon | Saved | `evaluate` reports them; on `--resume` they are compared with the command line. |
| Format version and SHA-256 checksum of the payload | Saved | To refuse files of an unknown format and files that are damaged. |
| Legal-order mask, shop parameters | Recomputed from the fee | Fully determined by the fee, so saving them would only create a way for the file to disagree with itself. |
| Greedy policy, score, optimum, regret, `q_sha256` | Recomputed by `evaluate` | They are functions of the saved table; the optimum comes from value iteration with my `bellman_backup`. |
| gamma = 0.95 | Constant in the code | The assignment fixes it. |

The program is deterministic, so I could save only the fee, the seed and the number of days and replay them. I do not, for three reasons. The assignment forbids it ("resuming must not replay the earlier days"). Replaying would make every session cost the days of all earlier sessions, so a run of many short sessions costs quadratic time. And a replay only reproduces the old table if the code, the numpy random stream and the settings are exactly the same as when the days were first played; a checkpoint that stores the state itself does not depend on that.

On loading, the program also checks that the visit counts add up to the days trained and that the shop's day equals days modulo 100, so a file that disagrees with itself is refused.

## 2. Tools and storage

- **Checkpoint format: JSON with the arrays as base64 of little-endian float64 bytes, plus a format version and a SHA-256 checksum.** Alternatives considered: `pickle` and `numpy.savez`. I rejected pickle because loading a pickle can run arbitrary code, which is wrong for a file a stranger may hand to `--resume`. I preferred JSON to `.npz` because the random-generator states and the shop state are already plain dictionaries that JSON stores directly, the file is readable, and base64 of the raw bytes keeps `-inf` and every bit of the table exactly (JSON text for floats cannot hold `-inf`). The checksum catches truncated or edited files; it detects accidents, it is not protection against someone who recomputes it.
- **Writing:** to a temporary file in the same directory, then `os.replace`. A crash or a full disk cannot leave a half-written `--out`, and all validation happens before anything is written.
- **Command line library: `argparse`** (standard library). Alternative: `click` or `typer`. They give nicer help, but they are extra pinned dependencies for a command line with three subcommands. The range checks are small `type=` functions, so a bad value is stopped by argparse before any work starts.
- **Test tool: `pytest`.** Alternative: `unittest` from the standard library. pytest's `parametrize` and `tmp_path` let me test many (A, B) splits and many bad arguments in a few lines. The command-line tests run the program in a subprocess, so exit codes and standard error are tested as a user sees them.
- **Dependency pinning: `requirements.txt` with exact `==` versions of `numpy` and `pytest`**, taken from the virtual environment that ran the tests (Python 3.12.16). Alternative: `uv sync` with a committed `uv.lock`, which also pins the indirect dependencies. I chose `requirements.txt` because it installs with plain `pip` on any machine, which is the route CI uses. Weakness: only the two direct dependencies are pinned, not what pytest pulls in.
- **CI: GitHub Actions**, one job on `ubuntu-latest` with Python 3.12, on every push and pull request: `pip install -r requirements.txt`, then `python -m pytest -q`. Alternative: a local pre-push hook. A hook only runs on my machine, while Actions runs on a clean machine and shows that the pinned requirements really install (the first run failed because `requirements.txt` was empty, and the fix was caught that way).

## 3. Failure behaviour

All of these exit with a non-zero code, print a short message on standard error, show no traceback, and leave `--out` unwritten. Errors found by `argparse` exit with code 2 and a usage line; errors found afterwards exit with code 1 and `error: ...`.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing (`--resume` or `evaluate`) | `error: checkpoint not found: ...`, exit 1 | `test_missing_checkpoint` |
| Checkpoint truncated | Not valid JSON, reported as damaged, exit 1 | `test_truncated_checkpoint` |
| Checkpoint is garbage bytes | Reported as damaged, exit 1 | `test_garbage_checkpoint` |
| Format version not 1 | Message names the version found and the one read, exit 1 | `test_unknown_format_version` |
| Content changed (checksum differs) | Reported as damaged, exit 1 | `test_tampered_checkpoint` |
| Argument outside its range or not a number (`--days 0`, `--fee -1`, `--alpha 0`, `--epsilon nan`, ...) | argparse error, exit 2 | `test_argument_out_of_range` |
| Required argument missing | argparse error, exit 2 | `test_missing_argument` |
| `compare` with fewer than 2 seeds | argparse error, exit 2 | `test_compare_needs_two_seeds` |
| Resume with a different `--fee`, `--seed`, `--alpha`, `--half-life` or `--epsilon` | Message lists every mismatch, exit 1 | `test_resume_mismatch` |
| Resume must equal one long run | Not an error, but the core promise | `test_resume_equals_single_run` (unit and command line), `test_three_sessions_equal_one`, `test_save_load_roundtrip_keeps_inf_and_bits` |

**A failure I do not handle:** the checkpoint does not record which version of `bellman_backup`, `epsilon_greedy` or `q_update` produced it. If I change the code of `q_update` and then resume an old file, the program continues without complaint and the table mixes two different learners, so it is no longer equal to any single run. Handling it would take a learner-version identifier (or a hash of the source of those functions) stored in the checkpoint and compared on load. A second gap of the same kind: the checksum is not a signature, so a file that was forged and given a correct checksum and consistent contents would be accepted.

## 4. AI-use declaration

I used Claude (Anthropic's chat assistant) in this assignment.

- **What it produced:** the three Lab 07 functions in `shoplearn/learners.py` (written with its help in Lab 07); `shoplearn/checkpoint.py`, `shoplearn/trainer.py`, `shoplearn/cli.py` and `shoplearn/__main__.py`; the tests in `tests/`; `pytest.ini`; the CI workflow `.github/workflows/tests.yml`; the first draft of `README.md`; and the first draft of this file. It also helped me set up Python 3.12 with `uv` and find why the first CI run failed (an empty `requirements.txt`).
- **What I did:** created the repository from the template, ran every command myself, installed the environment, and committed in steps. I ran the tests locally (44 passed) and in a fresh clone of my repository (44 passed again), and watched the CI run turn green. I checked the central promise by hand: training 3,000 days and then resuming for 2,000 gave the same `q_sha256` (`d827a1713ca127f0c628249c3efdc8b34938f55c81320946032bae322dd596a2`) as training 5,000 days in one go, with fee 200 and seed 0; both runs printed regret 58.9 against the optimum 6,065.5. `lab08_core.py` is the supplied file, unchanged.
- **Limits:** the numbers above are the ones my own program printed. I read `checkpoint.py` and `trainer.py` and can explain why the visit counts, the random-generator states and the shop state must all be saved.
