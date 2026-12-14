"""What a container costs, and how long a dollar cap lets it run."""
import re

from . import modal_client

TIMEOUT_MAX_S = 24 * 3600
# Dollars per hour read from `modal billing rates` on 2026-12-01, only for planning offline. A paid run reads live rates.
FALLBACK = {"gpu": {"T4": 0.59, "H100": 3.95, "H200": 4.54, "B200": 6.25, "B300": 7.10},
            "cpu_core": 0.0473, "mem_gib": 0.008}


def split_gpu(text):
    """'H100:2' -> ('H100', 2)."""
    name, _, count = text.partition(":")
    return name.rstrip("!+"), int(count or 1)


def parse_rates(data):
    """The `modal billing rates --json` dict as {'gpu': {...}, 'cpu_core': x, 'mem_gib': y}."""
    gpu = {}
    for key, value in data.items():
        found = re.fullmatch(r"gpu_hour_cost_(.+)", key)
        if found:
            gpu[found.group(1).upper().replace("_", "-")] = float(value)
    mem = next((float(v) for k, v in data.items() if "memory" in k and "sandbox" not in k and "gib" in k
                and k.endswith("cost")), None)
    return {"gpu": gpu, "cpu_core": float(data["cpu_hour_cost"]) if "cpu_hour_cost" in data else None, "mem_gib": mem}


def live():
    """The account's rates now, filled from FALLBACK where `modal billing rates` lacks a GPU type, or None."""
    data = modal_client.rates()
    if not data:
        return None
    found = parse_rates(data)
    return {"gpu": {**FALLBACK["gpu"], **found["gpu"]}, "cpu_core": found["cpu_core"] or FALLBACK["cpu_core"],
            "mem_gib": found["mem_gib"] or FALLBACK["mem_gib"]}


def gpu_rate(rates, name):
    table = rates["gpu"]
    for key in (name, name.upper(), name.replace("-", "")):
        if key in table:
            return table[key]
    raise KeyError(f"no rate known for GPU {name}")


def container_rate(rates, gpu, cpu, mem_gib):
    """Dollars per hour of the whole container: GPUs, cores and memory."""
    name, count = split_gpu(gpu)
    return count * gpu_rate(rates, name) + cpu * (rates["cpu_core"] or FALLBACK["cpu_core"]) \
        + mem_gib * (rates["mem_gib"] or FALLBACK["mem_gib"])


def timeout_for(cap_usd, rate_hour):
    """Seconds a container may run before its spend reaches the cap."""
    return int(min(TIMEOUT_MAX_S, cap_usd / rate_hour * 3600))


def split_cap(cap_usd, hourly):
    """One cap shared by containers that start together: every container gets the same minutes.
    Returns (seconds, dollars per container)."""
    total = sum(hourly)
    seconds = timeout_for(cap_usd, total)
    return seconds, [h * seconds / 3600 for h in hourly]
