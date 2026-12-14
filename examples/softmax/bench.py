"""Three softmax implementations. The naive one skips the max subtraction, so it overflows on large logits and the
float64 check marks it failed instead of timing a wrong answer.

    benchwarden bakeoff examples/softmax/bench.py --local
    benchwarden bakeoff examples/softmax/bench.py --gpu H100,L40S --max-usd 1 --go --budget-confirmed --workspace W
"""
import torch

SHAPES = [[4096, 1024], [4096, 32768]]  # [rows, columns]
DTYPES = ["float32"]
BASELINE = "torch"
IMPLS = {"torch": "impls.py:torch_softmax", "stable": "impls.py:stable_softmax", "naive": "impls.py:naive_softmax"}


def make_inputs(shape, dtype, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn(*shape, device=device, generator=gen) * 40  # wide enough to overflow exp() without the max
    return (logits.to(getattr(torch, dtype)),)


def reference(logits):
    return torch.softmax(logits.double(), dim=-1)
