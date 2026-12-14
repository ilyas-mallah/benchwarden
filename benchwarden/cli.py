"""benchwarden plan | bakeoff | ab | halo <stage> | ledger | report | clean | mcp"""
import argparse
import json
import sys

from . import abtest, bakeoff, cost_report, guard, halo, launcher, ledger, modal_client
from .paths import native


def add_run_flags(p):
    p.add_argument("--gpu", default="H100", help="one or more GPU types, comma separated (H100,A100-80GB,H100:2)")
    p.add_argument("--max-usd", type=float, help="hard cap for the whole job, shared by its containers")
    p.add_argument("--go", action="store_true", help="start it; without this nothing is spent")
    p.add_argument("--local", action="store_true", help="run on this machine instead of Modal, free")
    p.add_argument("--budget-confirmed", action="store_true",
                   help="the workspace budget in Modal's dashboard is at or below the credit you mean to spend")
    p.add_argument("--workspace", help="the Modal workspace to bill; must be the active profile")
    guard.add_flags(p)
    p.add_argument("--allow-upgrade", action="store_true",
                   help="let Modal run an H100 request on an H200 (off by default, since it changes the numbers)")
    p.add_argument("--caller", default="cli", help="name booked in the ledger")
    p.add_argument("--per-caller-usd", type=float)
    p.add_argument("--per-day-usd", type=float)
    p.add_argument("--total-usd", type=float)
    p.add_argument("--results", type=native, default="benchwarden-results")
    p.add_argument("--ledger", type=native, help="default: <results>/ledger.jsonl")
    p.add_argument("--image", help="a registry image with Python and torch; default debian slim plus pip torch")
    p.add_argument("--pip", help="comma separated packages to add to the image")
    p.add_argument("--cpu", type=float, default=4)
    p.add_argument("--memory-gib", type=int, default=32)
    p.add_argument("--rounds", type=int)
    p.add_argument("--warmup-rounds", type=int)
    p.add_argument("--no-aa", action="store_true", help="skip the A/A arm that measures this container's noise")
    p.add_argument("--noise-floor", type=float, default=0.0,
                   help="smallest relative change that counts, as a fraction (0.02 = 2%%), on top of the A/A band")
    p.add_argument("--seed", type=int)


def options_of(a):
    image = {"registry": a.image} if a.image else {"pip": ["torch", "numpy"]}
    if a.pip:
        image["pip"] = image.get("pip", []) + a.pip.split(",")
    return launcher.Options(
        gpus=[g.strip() for g in a.gpu.split(",") if g.strip()], max_usd=a.max_usd, go=a.go, local=a.local,
        budget_confirmed=a.budget_confirmed, workspace=a.workspace, caller=a.caller,
        ledger=a.ledger or a.results / "ledger.jsonl",
        limits={"per_caller": a.per_caller_usd, "per_day": a.per_day_usd, "total": a.total_usd}, image=image,
        cpu=a.cpu, memory_gib=a.memory_gib, results=a.results, allow_upgrade=a.allow_upgrade,
        auto_stop=guard.settings_of(a)[0], force_rerun=guard.settings_of(a)[1])


def impl_pairs(items):
    out = {}
    for item in items or []:
        name, _, spec = item.partition("=")
        out[name] = spec or name
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["halo"]:  # the Halo stages have their own flags (benchwarden halo --help)
        return refused(lambda: halo.main(argv[1:]))
    if argv[:1] == ["guard"]:  # clear or show the once-only markers of a job (benchwarden guard --help)
        return guard.main(argv[1:])
    return refused(lambda: engine(argv))


def refused(run):
    try:
        return run()
    except (launcher.Refusal, ledger.OverBudget) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2


def engine(argv):
    parser = argparse.ArgumentParser(prog="benchwarden", description=__doc__,
                                     epilog="`benchwarden halo --help` lists the Halo stages (layer, fit, ab, matrix ...).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="container rates and what a cap buys, spends nothing")
    add_run_flags(p)

    p = sub.add_parser("bakeoff", help="N implementations, float64 check, interleaved timing, one table")
    p.add_argument("bench", type=native)
    p.add_argument("--src", type=native, help="folder packed with the bench (default: the bench file's folder)")
    p.add_argument("--impl", action="append", help="NAME or NAME=path.py:fn, limits or overrides IMPLS")
    p.add_argument("--baseline")
    p.add_argument("--dtypes", help="comma separated, overrides DTYPES")
    p.add_argument("--shapes", help="JSON list, overrides SHAPES, for example '[[1, 1024]]'")
    p.add_argument("--iters", type=int)
    add_run_flags(p)

    p = sub.add_parser("ab", help="interleaved base against head with a noise aware verdict")
    p.add_argument("bench", nargs="?", type=native, help="a bench file for a kernel level A/B (with --base-impl)")
    p.add_argument("--repo", type=native, default=".")
    p.add_argument("--base", help="git ref (refs form) ")
    p.add_argument("--head", default="HEAD", help="git ref (refs form)")
    p.add_argument("--cmd", dest="command", help="command run in each tree once per round (refs form)")
    p.add_argument("--metric", default="wall", help="wall, json:<key> or a regex with one group")
    p.add_argument("--subdir", default=".", help="folder of the tree the command runs in")
    p.add_argument("--base-impl", help="bench form: path.py:fn or a name from IMPLS")
    p.add_argument("--head-impl", help="bench form")
    p.add_argument("--src", type=native)
    p.add_argument("--iters", type=int)
    add_run_flags(p)

    p = sub.add_parser("ledger", help="committed dollars per caller or per day")
    p.add_argument("--results", type=native, default="benchwarden-results")
    p.add_argument("--ledger", type=native)
    p.add_argument("--by", choices=("caller", "day"), default="caller")

    p = sub.add_parser("report", help="cost table of every run in the ledger, spends nothing")
    p.add_argument("--results", type=native, default="benchwarden-results")
    p.add_argument("--ledger", type=native)

    clean_p = sub.add_parser("clean", help="stop apps of this tool still running on Modal: NAME of one app, or --all-apps for every run")
    clean_p.add_argument("app", nargs="?", help="the full app name of YOUR run (stops that run alone)")
    clean_p.add_argument("--all-apps", action="store_true", help="stop EVERY benchwarden app of every caller (other callers' runs too)")

    p = sub.add_parser("mcp", help="serve the tools over MCP (stdio) for one caller")
    p.add_argument("--caller", required=True)
    p.add_argument("--per-caller-usd", type=float, required=True)
    p.add_argument("--per-day-usd", type=float)
    p.add_argument("--total-usd", type=float)
    p.add_argument("--max-job-usd", type=float, default=2.0)
    p.add_argument("--workspace", required=True)
    p.add_argument("--budget-confirmed", action="store_true")
    p.add_argument("--results", type=native, default="benchwarden-results")
    p.add_argument("--ledger", type=native)
    p.add_argument("--image")

    a = parser.parse_args(argv)
    if a.cmd == "plan":
        o = options_of(a)
        print(launcher.render_plan(launcher.plan(o), o))
        return 0
    if a.cmd == "bakeoff":
        done = bakeoff.run(a.bench, options_of(a), src=a.src, floor=a.noise_floor, impls=impl_pairs(a.impl),
                           baseline=a.baseline, dtypes=a.dtypes.split(",") if a.dtypes else None,
                           shapes=json.loads(a.shapes) if a.shapes else None,
                           aa=not a.no_aa, rounds=a.rounds, warmup_rounds=a.warmup_rounds, iters=a.iters,
                           seed=a.seed)
        return show(done)
    if a.cmd == "ab":
        o = options_of(a)
        if a.bench:
            if not (a.base_impl and a.head_impl):
                raise launcher.Refusal("the bench form needs --base-impl and --head-impl")
            done = abtest.run_bench(o, a.bench, a.base_impl, a.head_impl, a.noise_floor, src=a.src,
                                    aa=not a.no_aa, rounds=a.rounds, warmup_rounds=a.warmup_rounds,
                                    iters=a.iters, seed=a.seed)
        else:
            if not (a.base and a.command):
                raise launcher.Refusal("the refs form needs --base and --cmd")
            done = abtest.run_refs(o, a.repo, a.base, a.head, a.command, a.metric, a.noise_floor, subdir=a.subdir,
                                   aa=not a.no_aa, rounds=a.rounds, warmup_rounds=a.warmup_rounds, seed=a.seed)
        code = show(done)
        if done.get("analyses"):
            print(abtest.verdict_line(done))
        return code
    if a.cmd == "ledger":
        print(ledger.table(ledger.read(a.ledger or a.results / "ledger.jsonl"), a.by))
        return 0
    if a.cmd == "report":
        rows = cost_report.build_rows(ledger.runs(ledger.read(a.ledger or a.results / "ledger.jsonl")), a.results)
        print(cost_report.cost_table(rows, pool_known=cost_report.pool_since(a.results) is not None))
        return 0
    if a.cmd == "clean":
        if not a.app and not a.all_apps:
            print("clean needs the full app name of your run, or --all-apps to stop every caller's app (other callers' runs too)")
            return 2
        left = modal_client.stop_apps(a.app or launcher.APP_PREFIX)
        print("nothing left" if not left else "\n".join(left))
        return 1 if left else 0
    if a.cmd == "mcp":
        from . import mcp_server
        return mcp_server.serve(a)
    return 1


def show(done):
    if done.get("report"):
        print(done["report"])
    if done.get("run_dir"):
        print(f"\nResults: {done['run_dir']}, about ${done['spent']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
