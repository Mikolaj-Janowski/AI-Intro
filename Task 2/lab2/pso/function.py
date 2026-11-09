"""The objective of exercise 2 (Beale function).

    f(x, y) = (1.5 - x + xy)^2 + (2.25 - x + xy^2)^2 + (2.625 - x + xy^3)^2,   x, y in <-4.5, 4.5>

Global minimum f = 0 at (3, 0.5).  The function is a sum of squares, so f >= 0 everywhere.  Its
landscape is awkward for population methods: a long, almost flat and slightly curved valley
through the minimum, very steep walls towards the corners of the domain (f(-4.5, 4.5) ~ 1.8e5)
and an almost flat plateau around x ~ 0, where f ~ 14.2 for every y.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

LOWER, UPPER = -4.5, 4.5
BOUNDS: Tuple[Tuple[float, float], ...] = ((LOWER, UPPER), (LOWER, UPPER))
OPTIMUM = (3.0, 0.5)
OPTIMUM_VALUE = 0.0
DIMENSION = 2


def beale(p: Sequence[float]) -> float:
    x, y = p[0], p[1]
    a = 1.5 - x + x * y
    b = 2.25 - x + x * y * y
    c = 2.625 - x + x * y * y * y
    return a * a + b * b + c * c


def distance_to_optimum(p: Sequence[float]) -> float:
    return math.hypot(p[0] - OPTIMUM[0], p[1] - OPTIMUM[1])


def in_bounds(p: Sequence[float]) -> bool:
    return all(lo <= v <= hi for v, (lo, hi) in zip(p, BOUNDS))
