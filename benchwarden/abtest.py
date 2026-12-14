"""Interleaved A/B: is the head faster than the base, beyond the noise of this container?

Two forms, one engine:
  refs   base and head are git refs of one repo; a command runs in each tree once per round and prints a metric
  bench  base and head are two implementations from a bench file (see bakeoff.py), checked against the reference

Rounds alternate the arms (ABBA), so slow drift cancels in the paired ratios. With the A/A arm (on by default) a
second process of the base runs in the same rounds, and the spread of base against itself sets the noise band. A
change counts only when its whole 95% interval lies outside the band; otherwise the verdict is "within noise".
"""
from . import bakeoff, launcher, report

REF_DEFAULTS = {"rounds": 10, "warmup_rounds": 1, "seed": 0}


def build_refs(repo, base, head, cmd, metric="wall", subdir=".", aa=True, rounds=None, warmup_rounds=None, seed=None):
    base_sha, head_sha = launcher.resolve(repo, base), launcher.resolve(repo, head)
    tail = "" if subdir in (".", "") else "/" + subdir.strip("/")
    arms = [{"name": "base", "root": f"trees/base{tail}", "cmd": cmd, "metric": metric, "sha": base_sha},
            {"name": "head", "root": f"trees/head{tail}", "cmd": cmd, "metric": metric, "sha": head_sha}]
    knobs = {"rounds": rounds, "warmup_rounds": warmup_rounds, "seed": seed}
    job = {"kind": "command", "arms": arms, "baseline": "base", "aa": aa, **REF_DEFAULTS,
           **{k: v for k, v in knobs.items() if v is not None}}
    payload = launcher.build_payload(git_trees={"trees/base": (repo, base_sha), "trees/head": (repo, head_sha)})
    return payload, job


def run_refs(options, repo, base, head, cmd, metric="wall", floor=0.0, log=print, **knobs):
    payload, job = build_refs(repo, base, head, cmd, metric, **knobs)
    log(f"A/B of {base} ({job['arms'][0]['sha'][:10]}) against {head} ({job['arms'][1]['sha'][:10]}): {cmd!r}, "
        f"metric {metric}, {job['rounds']} rounds" + (", with an A/A arm" if job["aa"] else ""))
    done = launcher.execute("ab", payload, job, options, log)
    return bakeoff.finish(done, floor)


def run_bench(options, bench, base_impl, head_impl, floor=0.0, log=print, **build_args):
    """Kernel level A/B: two implementations from a bench file."""
    build_args.setdefault("aa", True)
    return bakeoff.run(bench, options, impls={"base": base_impl, "head": head_impl}, baseline="base", floor=floor,
                       log=log, **build_args)


def verdict_line(done):
    """One line per GPU: the head's verdict, speedup and interval, for a commit message or a CI log."""
    lines = []
    for label, analysis in done.get("analyses", {}).items():
        for case in analysis["cases"]:
            head = case["arms"].get("head", {}).get("vs_base")
            if head and "speedup" in head:
                lines.append(f"{label} {report.case_title(case)}: head {head['speedup']:.3f}x "
                             f"(95% {head['speedup_lo']:.3f} to {head['speedup_hi']:.3f}), noise band "
                             f"+/-{head['band_pct']:.1f}%: {head['verdict']}")
            elif head:
                lines.append(f"{label} {report.case_title(case)}: {head['verdict']}")
    return "\n".join(lines)
