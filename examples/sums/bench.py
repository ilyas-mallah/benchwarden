"""Four ways to sum a list, with no dependencies, so the whole path runs on any CPU:

    benchwarden bakeoff examples/sums/bench.py --local

`wrong` is off by one percent on purpose: the float64 check marks it failed and it is never timed.
"""
import math
import random

SHAPES = [300, 3000]  # list lengths
DTYPES = ["float32"]
BASELINE = "loop"
IMPLS = {"loop": "impls.py:loop_sum", "builtin": "impls.py:builtin_sum", "double": "impls.py:double_sum",
         "wrong": "impls.py:wrong_sum"}


def make_inputs(shape, dtype, seed, device):
    rng = random.Random(seed)
    return ([rng.random() for _ in range(shape)],)


def reference(xs):
    return math.fsum(xs)
