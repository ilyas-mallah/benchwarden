# Reference

Details behind the [README](../README.md).

## How a verdict is made

Each round gives one paired ratio, head time over base time, measured seconds apart on the same GPU. The report gives the
median ratio and a 95% interval (the wider of a bootstrap and a sign test interval). A change counts only when the whole
interval lies outside the noise band: the gap the A/A process shows in that container, or a floor you set with
`--noise-floor`, whichever is larger. Otherwise it is "within noise". There is no verdict from fewer than 8 rounds.

Each implementation or git ref runs in its own process with its own import path, so two versions of the same module never
meet. Only one runs at a time, and the order changes every round (ABBA for two, a seeded shuffle for more).

## How the cap works

`--max-usd` becomes Modal's own function timeout (the cap divided by the container's hourly rate), so Modal stops the
container when the money is spent. The coordinator inside stops a little earlier and sends back every finished shape. Apps
are ephemeral and live only as long as the command. Before a paid run it refuses without `--go`, `--max-usd`,
`--budget-confirmed`, `--workspace` naming the active Modal profile, or when the card guard stops it.

The ledger (`<results>/ledger.jsonl`) books the full cap before the run starts, under a file lock, so two callers starting at
once cannot both pass a per caller, per day or total limit (`--per-caller-usd`, `--per-day-usd`, `--total-usd`). After the
run it settles with the estimate (runtime times the all in rate) and keeps Modal's meter change beside it, so the gap between
the two is visible. A start that got no container is settled at zero.

## The card guard

Three rules, checked against a live `modal billing summary` before every paid start and again once the cap is booked, so a
run another caller started a minute ago counts and nothing is cached:

| Refusal | Rule |
|---|---|
| `billed above baseline` | The month's billed cost may not rise above the figure you recorded in `card_baseline.json` |
| `cap not covered by credit` | The caps of other runs still open in the ledger plus this run's whole `--max-usd` may not pass the funds left |
| `cap dips into the credit reserve` | A run whose cap is `probe_cap_usd` or more must leave `reserve_usd` of the funds untouched |

The funds left are `total_credit_usd` plus `extra_credit_usd` from `card_credit.json`, minus the metered cost. A summary or a
file that cannot be read refuses too, and no flag overrides a rule. Nothing ships configured: the guard reads the two files
from the directory `BENCHWARDEN_CARD_DIR` names (default `~/.config/benchwarden`). Copy the templates and edit the figures to
your account:

```
mkdir -p ~/.config/benchwarden && cp examples/card-guard/*.json ~/.config/benchwarden/
```

## Which GPU you get

An `H100` request is sent to Modal as `H100!`, so Modal cannot run it on an H200. `--allow-upgrade` sends the plain name and
accepts any H100 class GPU. Every result records the name `nvidia-smi` reports inside the container and warns when it differs
from the request; the ledger row and `summary.json` keep it.

## A job runs once

Modal can run the same input a second time on its own: on a lost input or a preempted host the client re-submits it (up to 8
times, whatever `retries` says), and a job whose container hit its deadline was seen to start again from its first step.
Benchwarden's functions pin `retries` to none and take a marker first thing: `<job id>/<leg>` with a start time, put into the
`benchwarden-job-markers` `modal.Dict` with Modal's atomic put-if-absent. The first entry runs. Any later entry prints
`[benchwarden] JOB ALREADY STARTED, refusing a second run` and returns at once; a marker store that cannot be reached refuses
too. Only the client clears a marker: `--force-rerun JOBID` clears that job's markers and runs again under the same id, and
`benchwarden guard --force-rerun JOBID` or `--show JOBID` does it without a run. The client also watches the app: once it is
still alive 120 s past the planned deadline it prints a `WATCHDOG` warning and, unless `--no-auto-stop`, runs `modal app stop`
for it. A refused rerun means the first execution's output was lost; read `modal app logs` before forcing another.


## Bench files

A bench file is plain Python. Benchwarden reads its literals without importing it, so on a Modal run the machine that starts it
needs neither torch nor a GPU (`--local` does run the code here):

```python
SHAPES = [[4096, 1024], [4096, 32768]]
DTYPES = ["float32"]
BASELINE = "torch"
IMPLS = {"torch": "impls.py:torch_softmax", "stable": "impls.py:stable_softmax"}

def make_inputs(shape, dtype, seed, device): ...   # the same values for every implementation
def reference(*inputs): ...                         # computed in float64
def timed(fn, inputs): ...                          # optional: what is timed, for example forward plus backward
```


## Flags

Common to `plan`, `bakeoff` and `ab`:

| Flag | Meaning |
|---|---|
| `--gpu H100,H200` | One or more GPU types, comma separated; `H100:2` asks for two |
| `--max-usd N` | Hard cap for the whole job, shared by its containers |
| `--go` | Start it. Without it nothing is spent |
| `--local` | Run on this machine instead of Modal, free |
| `--budget-confirmed`, `--workspace NAME` | Required for a paid run, see the card guard and cap sections above |
| `--allow-upgrade` | Let Modal run an `H100` request on an H200 |
| `--caller NAME`, `--per-caller-usd`, `--per-day-usd`, `--total-usd` | Who the ledger books the run to, and its limits |
| `--results DIR`, `--ledger PATH` | Where runs and the ledger go (default `./benchwarden-results`) |
| `--image REF`, `--pip a,b` | A registry image with Python and torch, or extra pip packages (default: Debian slim plus torch and numpy) |
| `--cpu N`, `--memory-gib N` | Container size (default 4 cores, 32 GiB) |
| `--rounds N`, `--warmup-rounds N`, `--no-aa`, `--noise-floor F`, `--seed N` | The timing and the verdict |
| `--force-rerun JOBID`, `--auto-stop` / `--no-auto-stop` | The once-only guard |

`bakeoff` also takes `--src`, `--impl NAME[=path.py:fn]`, `--baseline`, `--dtypes`, `--shapes` and `--iters`; `ab` takes
`--repo`, `--base`, `--head`, `--cmd`, `--metric` (`wall`, `json:<key>` or a regex with one group) and `--subdir`.
