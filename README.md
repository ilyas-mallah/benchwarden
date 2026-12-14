# Benchwarden

Fair, capped GPU benchmarks on [Modal](https://modal.com).

- **Interleaved A/B**: two git refs (or two implementations) alternate inside one container, and a second copy of the base
  measures that container's own noise (A/A). The verdict is "faster", "slower" or "within noise".
- **Bake-off**: several implementations of one function, each checked against a float64 reference, then timed together.
- **A dollar cap Modal enforces**: `--max-usd` becomes the function timeout, so Modal stops the container when the money is spent.
- **A reserving spend ledger** that several people or scripts can share, and a **card guard** that refuses a paid start that
  would put dollars on your card.
- **The `H100!` pin**, so an `H100` request is never quietly served by an H200, and **retries pinned to none**, so Modal
  cannot rerun a paid job on its own.

No runtime dependencies, Python 3.12 or newer. The Modal client (`modal` extra) and an MCP server (`mcp` extra) are optional.

**Unofficial.** A personal tool, not affiliated with or supported by Modal Labs or White Circle. Everything it starts is billed
to your own Modal account. The caps reduce that risk; they are not a guarantee. Every paid command prints its plan first and
spends nothing without `--go`.

## Why

Two containers of the same GPU type are not the same machine. In our own measurements on 11 Modal H100 containers on one
evening, a kernel varied 0.15% from round to round inside one container but 0.67% between containers. Measured inside one
container with A and B interleaved, a 1% change is visible; measured in two containers it is not. Modal can also serve an
`H100` request on an H200, and nothing in its dashboard budget stops one job from spending all of it.

## Quick start

```
git clone https://github.com/ilyas-mallah/benchwarden && cd benchwarden
pip install -e ".[modal]"

benchwarden bakeoff examples/sums/bench.py --local     # free: runs on this machine, no Modal needed
benchwarden plan --gpu H100,H200 --max-usd 1           # what a dollar buys; spends nothing
```

For a paid run, log in (`modal setup`), set a budget in the Modal dashboard, and copy the card guard templates:

```
mkdir -p ~/.config/benchwarden && cp examples/card-guard/*.json ~/.config/benchwarden/   # then edit the figures
benchwarden bakeoff examples/softmax/bench.py --gpu H100 --max-usd 1 --go --budget-confirmed --workspace <your-workspace>
benchwarden ledger
```

Results go to `benchwarden-results/<time>-<kind>/` (`report.md`, `run.json`, the raw rounds).

## Commands

| Command | What happens |
|---|---|
| `benchwarden bakeoff bench.py --gpu H100,H200` | Checks every implementation against a float64 reference, times the correct ones in interleaved rounds |
| `benchwarden ab --base main --head HEAD --cmd "..."` | Two git refs in one container, run alternately (ABBA), with an A/A noise band |
| `benchwarden plan` | Container rates and what a cap buys. Spends nothing |
| `benchwarden ledger` / `report` | Dollars booked per caller or day / cost table of every run |
| `benchwarden clean NAME` | Stops the Modal app of one run |
| `benchwarden guard --show JOBID` | Reads the once-only markers of a job |
| `benchwarden halo <stage>` | Stages for the Halo Competition's benchmark kit ([docs](docs/halo-stages.md)) |
| `benchwarden mcp ...` | The optional MCP server ([docs](docs/mcp.md)) |

How a verdict is made, how the cap, ledger, card guard and once-only markers work, the bench file format and every flag are in
[docs/reference.md](docs/reference.md).

## Used for Halo

Benchwarden was written while preparing entries for the Halo Competition, where the benchmark rows need 8 Hopper or Blackwell
GPUs and several workstreams shared one limited Modal allowance. It ran layer tests, the kit's 8 GPU stages, kernel bake-offs
and A/B comparisons through the capped launcher and the shared ledger.

## Limits

- One GPU type per container, up to 8 GPUs of it. No multi node runs.
- The A/A band measures noise inside one container; it says nothing about how another container would do.
- Spend figures are estimates from runtime and rate. Modal's billing is the source of truth; the ledger stores the meter's
  change next to each estimate.
- The Modal client must be installed and logged in. On Windows it runs in WSL, which the tool calls itself;
  `BENCHWARDEN_MODAL_PYTHON` names the Python that has `modal` if needed.

## Tests

```
pip install -e ".[test]"        # add ,modal,mcp to also run the tests that import those packages
python -m pytest tests
```

The tests start no Modal job and need no Modal account, token or GPU.

## License

MIT
