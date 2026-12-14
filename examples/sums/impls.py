def loop_sum(xs):
    total = 0.0
    for x in xs:
        total += x
    return total


def builtin_sum(xs):
    return sum(xs)


def double_sum(xs):
    total = 0.0
    for _ in range(3):
        total = 0.0
        for x in xs:
            total += x
    return total


def wrong_sum(xs):
    return sum(xs) * 1.01
