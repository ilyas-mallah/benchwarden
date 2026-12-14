"""One arm of a benchmark, as a long lived process driven by the coordinator over JSON lines.

Standalone on purpose: it runs inside the container with the image's Python and only the arm's own tree on its path,
so two versions of the same module never share a process. Requests come on stdin, one JSON object per line, and each
gets one JSON line back. Anything the benchmarked code prints goes to stderr.
"""
import importlib.util
import json
import math
import os
import pickle
import sys
import time
import traceback

DEFAULT_TOL = {"float64": 1e-9, "float32": 1e-4, "float16": 2e-3, "bfloat16": 2e-2}
FLUSH_BYTES = 256 * 2**20  # larger than the L2 of any current GPU


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def torch_or_none():
    return sys.modules.get("torch")


def cuda(torch):
    return torch is not None and torch.cuda.is_available()


def leaves(value):
    """Tensors and numbers of an output, in a fixed order."""
    if isinstance(value, dict):
        for key in sorted(value):
            yield from leaves(value[key])
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from leaves(item)
    elif value is not None:
        yield value


def to_plain(value):
    """Detach tensors to float64 on the CPU so the reference can be saved and compared anywhere."""
    torch = torch_or_none()
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().to("cpu", torch.float64)
    return float(value) if isinstance(value, (int, float)) else value


def error_of(out, ref):
    """(max absolute error, max |reference|) over all leaves, comparing as float64."""
    torch = torch_or_none()
    got = [to_plain(x) for x in leaves(out)]
    want = list(leaves(ref))
    if len(got) != len(want):
        raise ValueError(f"output has {len(got)} parts, the reference {len(want)}")
    worst, scale = 0.0, 0.0
    for g, w in zip(got, want):
        if torch is not None and isinstance(w, torch.Tensor):
            if tuple(g.shape) != tuple(w.shape):
                raise ValueError(f"shape {tuple(g.shape)} against the reference {tuple(w.shape)}")
            diff = (g - w).abs()
            if not bool(torch.isfinite(g).all()):
                return math.inf, 1.0
            worst = max(worst, float(diff.max()) if diff.numel() else 0.0)
            scale = max(scale, float(w.abs().max()) if w.numel() else 0.0)
        else:
            if not math.isfinite(g):
                return math.inf, 1.0
            worst = max(worst, abs(g - w))
            scale = max(scale, abs(w))
    return worst, scale


class Arm:
    def __init__(self):
        self.bench = None
        self.fn = None
        self.inputs = None
        self.dtype = None
        self.flush = None

    def load(self, req):
        self.bench = load_file(req["bench"], "bench_under_test")
        impl = req["impl"]
        if impl == "@reference":
            self.fn = self.bench.reference
        else:
            path, _, name = impl.rpartition(":")
            module = load_file(os.path.abspath(path), "impl_" + os.path.basename(path).replace(".", "_"))
            self.fn = getattr(module, name)
        torch = torch_or_none()
        device = "cuda" if cuda(torch) else "cpu"
        if cuda(torch):
            self.flush = torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device="cuda")
        env = {"device": device, "python": sys.version.split()[0]}
        if torch is not None:
            env["torch"] = torch.__version__
            if cuda(torch):
                props = torch.cuda.get_device_properties(0)
                env.update(gpu=props.name, memory_gib=round(props.total_memory / 2**30, 1),
                           sm=f"{props.major}.{props.minor}")
        return {"ok": True, "env": env}

    def prepare(self, req):
        self.inputs = None
        torch = torch_or_none()
        if cuda(torch):
            torch.cuda.empty_cache()
        device = "cuda" if cuda(torch) else "cpu"
        self.dtype = req["dtype"]
        self.inputs = self.bench.make_inputs(req["shape"], req["dtype"], req["seed"], device)
        if cuda(torch):
            torch.cuda.reset_peak_memory_stats()
        return {"ok": True}

    def call(self):
        """The timed body: the bench's timed(fn, inputs) when it defines one, else fn(*inputs)."""
        timed = getattr(self.bench, "timed", None)
        return timed(self.fn, self.inputs) if timed else self.fn(*self.inputs)

    def save_reference(self, req):
        out = self.fn(*self.inputs)
        plain = [to_plain(x) for x in leaves(out)]
        torch = torch_or_none()
        if torch is not None:
            torch.save(plain, req["path"])
        else:
            with open(req["path"], "wb") as handle:
                pickle.dump(plain, handle)
        self.inputs = None
        return {"ok": True}

    def check(self, req):
        torch = torch_or_none()
        if torch is not None:
            ref = torch.load(req["path"], weights_only=False)
        else:
            with open(req["path"], "rb") as handle:
                ref = pickle.load(handle)
        out = self.fn(*self.inputs)
        worst, scale = error_of(out, ref)
        rel = worst / scale if scale > 0 else worst
        tols = {**DEFAULT_TOL, **(getattr(self.bench, "TOLERANCE", None) or {})}
        tol = tols.get(self.dtype, DEFAULT_TOL["float32"])
        return {"ok": True, "pass": rel <= tol, "max_abs": worst, "rel": rel, "tol": tol}

    def time(self, req):
        iters = int(req.get("iters", 10))
        torch = torch_or_none()
        if cuda(torch):
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            torch.cuda.synchronize()
            for i in range(iters):
                self.flush.zero_()
                starts[i].record()
                self.call()
                ends[i].record()
            torch.cuda.synchronize()
            ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
            peak = torch.cuda.max_memory_allocated() / 2**20
        else:
            ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                self.call()
                ms.append((time.perf_counter() - t0) * 1000)
            peak = None
        return {"ok": True, "ms": ms, "peak_mib": peak}


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)  # the benchmarked code's prints, C level ones included, go to stderr
    sys.stdout = sys.stderr
    arm = Arm()
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        op = req["op"]
        if op == "quit":
            break
        try:
            handler = {"load": arm.load, "prepare": arm.prepare, "reference": arm.save_reference, "check": arm.check,
                       "time": arm.time}[op]
            answer = handler(req)
        except Exception as error:
            answer = {"ok": False, "error": f"{type(error).__name__}: {error}"[:2000],
                      "trace": traceback.format_exc()[-4000:]}
        proto.write(json.dumps(answer) + "\n")
        proto.flush()


if __name__ == "__main__":
    main()
