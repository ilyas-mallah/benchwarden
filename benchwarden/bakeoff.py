"""Bake-off: several implementations of one function, checked against a float64 reference and timed in interleaved
rounds in one container, on one or several GPU types at once.

A bench file is plain Python, read here without importing it (the client needs no torch):

    SHAPES = [(4, 1024), (4, 8192)]          # anything JSON can hold, handed to make_inputs
    DTYPES = ["bfloat16"]                     # optional, default ["float32"]
    BASELINE = "eager"
    IMPLS = {"eager": "impls/eager.py:softmax",
             "fused": {"impl": "impls/fused.py:softmax", "paths": ["impls"]}}
    TOLERANCE = {"bfloat16": 2e-2}            # relative max error, optional
    def make_inputs(shape, dtype, seed, device): ...   # same values for every dtype, from one seed
    def reference(*inputs): ...                         # called on float64 inputs
    def timed(fn, inputs): ...                          # optional: the timed body, default fn(*inputs)

Paths in IMPLS are relative to the source folder (default: the bench file's folder), which is packed whole.
"""
import ast
from pathlib import Path

from . import launcher, report

DEFAULTS = {"rounds": 20, "warmup_rounds": 2, "iters": 10, "seed": 0}


def read_bench(path):
    """The literal top level names of a bench file, and which functions it defines."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    values, functions = {}, set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
        elif isinstance(node, ast.FunctionDef):
            functions.add(node.name)
    missing = [n for n in ("make_inputs", "reference") if n not in functions]
    if missing:
        raise launcher.Refusal(f"the bench file defines no {', '.join(missing)}")
    for name in ("SHAPES", "IMPLS"):
        if name not in values:
            raise launcher.Refusal(f"the bench file needs a literal {name}")
    return values


def arm_of(name, spec, src_prefix):
    if isinstance(spec, str):
        spec = {"impl": spec}
    if ":" not in spec["impl"]:
        raise launcher.Refusal(f"implementation {name}: write it as path/to/file.py:function")
    return {"name": name, "root": src_prefix, "impl": spec["impl"],
            "paths": [f"{src_prefix}/{p}" for p in spec.get("paths", [])]}


def build(bench, src=None, impls=None, shapes=None, dtypes=None, baseline=None, aa=True, **knobs):
    """(payload bytes, job dict) for a bench file. `impls` limits or overrides IMPLS."""
    bench = Path(bench).resolve()
    src = Path(src).resolve() if src else bench.parent
    try:
        rel = bench.relative_to(src).as_posix()
    except ValueError:
        raise launcher.Refusal(f"the bench file {bench} is not inside the source folder {src}")
    values = read_bench(bench)
    table = dict(values["IMPLS"])
    if impls:
        table = {n: (table[s] if s in table else s) for n, s in impls.items()}
    base = baseline or values.get("BASELINE") or next(iter(table))
    if base not in table:
        raise launcher.Refusal(f"the baseline {base} is not one of {sorted(table)}")
    arms = [arm_of(n, s, "src") for n, s in table.items()]
    job = {"kind": "callable", "bench": f"src/{rel}", "arms": arms, "baseline": base, "aa": aa,
           "shapes": shapes or values["SHAPES"], "dtypes": dtypes or values.get("DTYPES") or ["float32"],
           **DEFAULTS, **{k: v for k, v in knobs.items() if v is not None}}
    payload = launcher.build_payload(dirs={"src": src})
    return payload, job


def run(bench, options, src=None, floor=0.0, log=print, **build_args):
    payload, job = build(bench, src, **build_args)
    log(f"Bake-off of {len(job['arms'])} implementations, {len(job['shapes'])} shapes x {len(job['dtypes'])} dtypes, "
        f"{job['rounds']} rounds of {job['iters']} calls, baseline {job['baseline']}"
        + (", with an A/A arm" if job["aa"] else ""))
    done = launcher.execute("bakeoff", payload, job, options, log)
    return finish(done, floor)


def finish(done, floor=0.0):
    """Analyze each GPU's result, write report.md in the run folder, return the Markdown."""
    analyses = {}
    for entry in done["entries"]:
        if entry["result"]:
            label = entry["gpu"]
            if entry.get("gpu_matches") is False:
                label += f" (ran on {entry['seen']})"
            analyses[label] = report.analyze(entry["result"], floor)
    parts = []
    if len(analyses) > 1:
        parts += ["## Across GPU types (geometric mean speedup over the baseline)", "", report.across(analyses), ""]
    for label, analysis in analyses.items():
        parts += [report.render(analysis, label), ""]
    for entry in done["entries"]:
        if not entry["result"]:
            parts.append(f"{entry['gpu']}: no result ({(entry['answer'] or {}).get('error', 'see modal.log')})")
    text = "\n".join(parts)
    if done.get("run_dir"):
        (Path(done["run_dir"]) / "report.md").write_text(text + "\n", encoding="utf-8")
    done["report"] = text
    done["analyses"] = analyses
    return done
