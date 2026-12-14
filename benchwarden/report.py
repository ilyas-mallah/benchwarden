"""Turns a coordinator result into verdicts and Markdown tables."""
from . import stats

AA_SUFFIX = "~aa"


def series(case, name):
    return [row.get(name) for row in case["rounds"]]


def arms_of(case):
    names = []
    for row in case["rounds"]:
        for name in row:
            if name not in names:
                names.append(name)
    return names


def analyze(result, floor=0.0, level=stats.LEVEL):
    """Per case: each arm's timing summary and its paired comparison with the baseline."""
    baseline = result["baseline"]
    cases = []
    for case in result["cases"]:
        out = {"shape": case.get("shape"), "dtype": case.get("dtype"), "check": case.get("check", {}),
               "error": case.get("error"), "arms": {}, "aa": None, "band_pct": None, "rounds": len(case["rounds"])}
        if case.get("error") or not case["rounds"]:
            cases.append(out)
            continue
        base = series(case, baseline)
        aa_name = baseline + AA_SUFFIX
        aa_ratios = stats.paired_log_ratios(series(case, aa_name), base) if aa_name in arms_of(case) else None
        band = stats.noise_band(aa_ratios, floor)
        out["band_pct"] = 100 * (2.718281828459045 ** band - 1)
        if aa_ratios is not None:
            out["aa"] = stats.compare(series(case, aa_name), base, 0.0, level)
        for name in arms_of(case):
            if name == aa_name:
                continue
            row = {"time": stats.summary(series(case, name)), "peak_mib": case.get("peak_mib", {}).get(name)}
            if name != baseline:
                row["vs_base"] = stats.compare(series(case, name), base, band, level)
            out["arms"][name] = row
        out["lead"] = lead(case, out, band, level)
        cases.append(out)
    return {"baseline": baseline, "env": result.get("env", {}), "cases": cases,
            "stopped_early": result.get("stopped_early"), "arm_errors": result.get("arm_errors", {})}


def lead(case, out, band, level):
    """The fastest correct arm against the next one, paired over the same rounds."""
    timed = [(arm["time"]["median"], name) for name, arm in out["arms"].items() if arm["time"]]
    if len(timed) < 2:
        return None
    (_, first), (_, second) = sorted(timed)[:2]
    return {"winner": first, "over": second, **stats.compare(series(case, first), series(case, second), band, level)}


def case_title(case):
    if case["shape"] is None:
        return "Run"
    return f"Shape {case['shape']}, {case['dtype']}"


def fmt(x, digits=3):
    return "n/a" if x is None else f"{x:.{digits}g}"


def case_table(case, baseline):
    lines = [f"**{case_title(case)}**, {case['rounds']} rounds, noise band +/-{fmt(case['band_pct'], 2)}%"]
    if case["aa"] and "speedup" in case["aa"]:
        aa = case["aa"]
        lines[0] += f" (A/A {aa['speedup']:.3f}x, 95% {aa['speedup_lo']:.3f} to {aa['speedup_hi']:.3f})"
    if case["error"]:
        lines.append(f"Not timed: {case['error']}")
    if case.get("lead") and "speedup" in case["lead"]:
        w = case["lead"]
        lines.append(f"Winner {w['winner']} over {w['over']}: {w['speedup']:.3f}x "
                     f"(95% {w['speedup_lo']:.3f} to {w['speedup_hi']:.3f}), {w['verdict']}")
    lines += ["", "| Arm | Check (rel err) | Median ms | p10 to p90 ms | Speedup vs base | 95% interval | Verdict |",
              "|---|---|---:|---:|---:|---:|---|"]
    names = list(case["arms"]) + [n for n in case["check"] if n not in case["arms"] and not n.endswith(AA_SUFFIX)]
    for name in names:
        check = case["check"].get(name, {})
        if "error" in check:
            ok = "error: " + check["error"].split("failed: ", 1)[-1][:70].replace("|", "/")
        elif check:
            ok = ("pass" if check.get("pass") else "FAIL") + f" ({fmt(check.get('rel'), 2)})"
        else:
            ok = "n/a"
        arm = case["arms"].get(name)
        if not arm or not arm["time"]:
            lines.append(f"| {name} | {ok} | | | | | not timed |")
            continue
        t = arm["time"]
        if name == baseline:
            lines.append(f"| {name} (base) | {ok} | {t['median']:.4g} | {t['p10']:.4g} to {t['p90']:.4g} | 1 | | |")
            continue
        v = arm["vs_base"]
        if "speedup" not in v:
            lines.append(f"| {name} | {ok} | {t['median']:.4g} | {t['p10']:.4g} to {t['p90']:.4g} | | | {v['verdict']} |")
            continue
        lines.append(f"| {name} | {ok} | {t['median']:.4g} | {t['p10']:.4g} to {t['p90']:.4g} | {v['speedup']:.3f}x | "
                     f"{v['speedup_lo']:.3f} to {v['speedup_hi']:.3f} | {v['verdict']} |")
    return "\n".join(lines)


def leaderboard(analysis):
    """Per arm over all cases: cases passed and timed, geometric mean speedup, verdict counts."""
    rows = {}
    for case in analysis["cases"]:
        for name, arm in case["arms"].items():
            r = rows.setdefault(name, {"timed": 0, "speedups": [], "faster": 0, "noise": 0, "slower": 0})
            r["timed"] += 1
            v = arm.get("vs_base") or {}
            if "speedup" in v:
                r["speedups"].append(v["speedup"])
                key = {"faster": "faster", "slower": "slower"}.get(v["verdict"], "noise")
                r[key] += 1
        for name, check in case["check"].items():
            if not name.endswith(AA_SUFFIX) and name not in case["arms"]:
                rows.setdefault(name, {"timed": 0, "speedups": [], "faster": 0, "noise": 0, "slower": 0})
    total = len(analysis["cases"])
    lines = ["| Arm | Cases timed | Geomean speedup | Faster | Within noise | Slower |", "|---|---:|---:|---:|---:|---:|"]
    ranked = sorted(rows.items(), key=lambda kv: -(stats.geomean(kv[1]["speedups"]) or (1.0 if kv[0] == analysis["baseline"] else 0)))
    for name, r in ranked:
        g = 1.0 if name == analysis["baseline"] else stats.geomean(r["speedups"])
        lines.append(f"| {name} | {r['timed']} of {total} | {'n/a' if g is None else f'{g:.4g}x'} | {r['faster']} | {r['noise']} | {r['slower']} |")
    return "\n".join(lines)


def env_line(analysis, label=None):
    env = analysis["env"]
    parts = [label] if label else []
    parts += [env.get("gpu") or env.get("device", "?"), f"torch {env['torch']}" if env.get("torch") else None]
    return ", ".join(p for p in parts if p)


def render(analysis, label=None):
    out = [f"### {env_line(analysis, label)}", "", leaderboard(analysis), ""]
    for case in analysis["cases"]:
        out += [case_table(case, analysis["baseline"]), ""]
    if analysis["arm_errors"]:
        out.append("Arms that did not load: " + "; ".join(f"{k}: {v[:200]}" for k, v in analysis["arm_errors"].items()))
    if analysis["stopped_early"]:
        out.append(f"Stopped early: {analysis['stopped_early']}")
    return "\n".join(out)


def across(analyses):
    """One row per arm, one column per GPU: geometric mean speedup over that GPU's cases."""
    labels = list(analyses)
    names = []
    for a in analyses.values():
        for case in a["cases"]:
            for n in case["arms"]:
                if n not in names:
                    names.append(n)
    lines = ["| Arm | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
    for n in names:
        cells = []
        for label in labels:
            a = analyses[label]
            if n == a["baseline"]:
                cells.append("1 (base)")
                continue
            sp = [c["arms"][n]["vs_base"].get("speedup") for c in a["cases"] if n in c["arms"]]
            g = stats.geomean(sp)
            cells.append("n/a" if g is None else f"{g:.3f}x")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
