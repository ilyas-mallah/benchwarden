# Halo stages

`benchwarden halo <stage>` runs the reference benchmark kit of the [Halo Competition](https://whitecircle.com/halo)
(`scripts/benchmarks/reference/compare.py`) or its layer tests inside Halo's own image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`
or `blackwell-1.3.0`). It packages a git ref of your Halo checkout, starts one capped job, brings the logs and result files back
and tears everything down. It uses the same launcher, ledger, GPU pin and Modal app as the bake-off. You need a Halo checkout:
set `HALO_REPO` (or pass `--repo`), and `HALO_MODAL_RESULTS` for where runs and the ledger go.

```
benchwarden halo plan                  # cost of every stage on H100, H200, B200, B300 at your account's rates
benchwarden halo layer                 # dry run: prints the plan and the cost, spends nothing
benchwarden halo layer --max-usd 3 --budget-confirmed --workspace <name> --go
benchwarden halo report                # cost table of every run so far
```

| Stage | What runs |
|---|---|
| `plan` | Cost of every stage on each GPU type, no Modal call except the rate lookup |
| `smoke` | 1x T4: the whole chain with the 8 GPU checks refusing as designed |
| `layer` | 1 GPU: layer tests by torchrun (`--tests` picks the scripts, `--also REF` runs them on a second ref in the same container) |
| `matrix` | 1 GPU per lead, all leads in parallel in one app, one table of results (`--lead label=ref[;tests=a.py,b.py][;cap=N]`, up to 12 leads, at most 6 at once) |
| `fit` | 8 GPUs: `compare.py measure` once at a few points |
| `measure` | 8 GPUs: the kit's measure command, repeated |
| `ab` | 8 GPUs: `compare.py run` base against head, then `compare.py report` |
| `full` | 8 GPUs: `compare.py run --points all`, once |
| `report` | No spend: cost table and a "Platforms used" paragraph from the ledger |
| `status` | Reads: workspace, billing, whether the persistent volume exists, apps running now |
| `clean` | Stops this tool's apps; deletes the persistent volume only with `--delete-volume` |

What the stages add on top of the engine:

- **Refusals before anything starts.** A stage plans every launch of the kit and refuses when its cap cannot cover the
  estimate, or when it would stop any launch before that launch's own load and steps finish (the refusal names the smallest
  cap that covers every launch). The base commit must hold every kit file the head's kit needs; the first missing file is
  named while planning, before a container exists. The estimates are guesses until you measure a launch: `LOAD_MIN` and
  `COLD_MIN` in `benchwarden/halo.py` are the numbers to change after your first `fit`, and `--estimate-min N` raises an
  estimate for one run. The cap bounds the spend whatever the estimate says.
- **The tree under test is the tree measured.** The first step of every job imports `halo`, prints `halo.__file__` and fails
  the job when that path is not inside the tree the step installed, so an image's own copy of Halo cannot be measured by
  mistake.
- **A weights volume.** `fit`, `measure`, `ab` and `full` keep the Hugging Face cache on a persistent Modal Volume named
  `halo-runs`. A small CPU container downloads the model into it first, so no GPU is billed for the download, and a warm
  volume turns that step into a check. The volume stays after the run until `halo clean --delete-volume`. Kernel caches live on
  the volume too; `--cold-cache` keeps them per container instead.
- **The port range.** A step before any launch moves `net.ipv4.ip_local_port_range` to the Linux default (`32768 60999`),
  because the kit's rendezvous port pool refuses to start when the kernel's ephemeral floor is at or below 20000, which is
  where a Modal container's range starts. It exits non-zero when the range did not move.
- **A cost table.** `halo report` prints one row per run (GPU, wall minutes, the tool's estimate, Modal's metered dollars,
  anything left behind) and a "Platforms used" paragraph built from the same rows. Runs that overlapped in time share one
  reading of Modal's month meter and are marked `*`.
- **`--mirror-log`** follows the kit's launch log into the step's output with a GPU memory line every 10 s, so a container
  killed at its cap still shows how far the launch got.

**No GPU, no account, no dollars.** `python rehearse.py fit --points 1024x1` (also `measure`, `ab`, `full`) builds a stage's
whole step list and job, runs the real `steps.py` over a real git tree, and stands in for the kit's launch boundary only. It
checks the step limits, the kit's timeout under them, the log follower, the result echo and the cap arithmetic, and prints what
only an 8 GPU run can show. `--repo PATH --base REF --head REF` adds a real checkout's trees. It makes no Modal call.
