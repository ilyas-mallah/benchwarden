"""A bench with no torch, so the whole path runs on any CPU."""
import math
import random

SHAPES = [300, 3000]
DTYPES = ["float32"]
BASELINE = "loop"
IMPLS = {"loop": "impls.py:loop_sum", "builtin": "impls.py:builtin_sum", "double": "impls.py:double_sum",
         "wrong": "impls.py:wrong_sum", "broken": "broken.py:anything"}


def make_inputs(shape, dtype, seed, device):
    rng = random.Random(seed)
    return ([rng.random() for _ in range(shape)],)


def reference(xs):
    return math.fsum(xs)
