"""The 20 test datasets of p40_builder, fixed before any test run: non-dev datasets, round-robin over
the domains (sorted) so that every domain gets one before any gets a second, the order inside each
domain shuffled with ``random.Random(SEED)`` from the sorted names.

Usage: python -m ovannot.rf100vl.builder.select_test  -> configs/rf100vl/lists/builder_test20.txt
"""

import random

from ovannot.rf100vl import common

SEED, N = 20261202, 20


def select() -> list[str]:
    dom, dev = common.domains(), set(common.group("dev"))
    rng = random.Random(SEED)
    by = {}
    for d in sorted(common.group("all")):
        if d not in dev:
            by.setdefault(dom[d], []).append(d)
    for k in sorted(by):
        rng.shuffle(by[k])
    out = []
    while len(out) < N:
        for k in sorted(by):
            if by[k] and len(out) < N:
                out.append(by[k].pop(0))
    return out


if __name__ == "__main__":
    f = common.LISTS / "builder_test20.txt"
    f.write_text("\n".join(select()) + "\n")
    print(f, open(f).read())
