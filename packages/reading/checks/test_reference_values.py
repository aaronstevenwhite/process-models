"""Independent reference values for the pinned constants of the reading tests.

The values pinned in ``src/reading/links.qvr.md`` and
``src/reading/targeting.qvr.md`` that are not closed forms written in the
tests themselves are recomputed here with the Python standard library only.

- The logistic-normal average is computed by the trapezoidal rule on a fine
  grid, which converges geometrically for this smooth, rapidly decaying
  integrand, and by an independently constructed nine-point Gauss-Hermite rule.
- The landing density is the two-component normal mixture of Seelig et al.
  (2020, eq. 20) written out term by term.
"""

from math import exp, fsum, log, pi, sqrt

import pytest

REFERENCE = 0.6477264385258688
NINE_POINT = 0.6480238755333352
TOLERANCE = 5e-4


def logistic(x: float) -> float:
    """Return the logistic function at ``x``.

    Parameters
    ----------
    x : float
        The log odds.

    Returns
    -------
    float
        The probability ``1 / (1 + exp(-x))``.
    """
    return 1.0 / (1.0 + exp(-x))


def averaged(mean: float, deviation: float, step: float = 5e-4, bound: float = 40.0) -> float:
    """Average the logistic function over a normal intercept by the trapezoidal rule.

    Parameters
    ----------
    mean : float
        The log odds at a zero intercept.
    deviation : float
        The standard deviation of the intercept.
    step : float
        The grid spacing in standard units.
    bound : float
        The half-width of the grid in standard units.

    Returns
    -------
    float
        The integral of ``logistic(mean + deviation * z) * phi(z)``.
    """
    count = int(round(2 * bound / step))
    terms = []
    for i in range(count + 1):
        z = -bound + i * step
        terms.append(logistic(mean + deviation * z) * exp(-0.5 * z * z))
    return fsum(terms) * step / sqrt(2.0 * pi)


def hermite_rule(size: int) -> list[tuple[float, float]]:
    """Return the probabilists' Gauss-Hermite nodes and weights.

    Parameters
    ----------
    size : int
        The number of nodes.

    Returns
    -------
    list[tuple[float, float]]
        Pairs of node and weight for the weight function ``exp(-x**2 / 2)``.
        Each node is a root of the probabilists' Hermite polynomial of degree
        ``size``, bracketed on a grid and refined by bisection, and each
        weight is ``size! sqrt(2 pi) / (size He_{size-1}(x))**2``.
    """

    def hermite(degree: int, x: float) -> float:
        low, high = 1.0, x
        if degree == 0:
            return low
        for k in range(2, degree + 1):
            low, high = high, x * high - (k - 1) * low
        return high

    factorial = 1.0
    for k in range(2, size + 1):
        factorial *= k
    rule = []
    grid = [-10.0 + 1e-3 * (i + 0.5) for i in range(20000)]
    for left, right in zip(grid, grid[1:]):
        if hermite(size, left) * hermite(size, right) < 0.0:
            for _ in range(200):
                middle = 0.5 * (left + right)
                if hermite(size, left) * hermite(size, middle) <= 0.0:
                    right = middle
                else:
                    left = middle
            node = 0.5 * (left + right)
            weight = factorial * sqrt(2.0 * pi) / (size * hermite(size - 1, node)) ** 2
            rule.append((node, weight))
    assert len(rule) == size
    return rule


def test_reference_average() -> None:
    """The pinned average agrees with a second, coarser grid."""
    assert averaged(1.0, 2.0) == pytest.approx(REFERENCE, abs=1e-14)
    assert averaged(1.0, 2.0, step=1e-3) == pytest.approx(REFERENCE, abs=1e-14)


def test_nine_point_rule() -> None:
    """The nine-point value is within the stated tolerance and a mis-scaled rule is not."""
    rule = hermite_rule(9)
    assert sum(weight for _, weight in rule) == pytest.approx(sqrt(2.0 * pi), rel=1e-14)
    value = sum(weight * logistic(1.0 + 2.0 * node) for node, weight in rule) / sqrt(2.0 * pi)
    assert value == pytest.approx(NINE_POINT, abs=1e-14)
    assert abs(value - REFERENCE) < TOLERANCE
    for scale in (sqrt(2.0), 1.0 / sqrt(2.0)):
        wrong = sum(weight * logistic(1.0 + 2.0 * scale * node) for node, weight in rule) / sqrt(2.0 * pi)
        assert abs(wrong - REFERENCE) > 10 * TOLERANCE


def test_two_word_landing() -> None:
    """The pinned mixture log density sums the two weighted normal densities."""
    weights = (1.0 / 3.0, 2.0 / 3.0)
    centers = (0.0, 6.0)
    launch, observed = 2.0, 2.0
    shift_intercept = (0.5, -0.5)
    shift_slope = (0.25, 0.5)
    spread_intercept = (1.0, 0.5)
    spread_slope = (0.5, 0.25)
    total = 0.0
    for i in range(2):
        distance = abs(centers[i] - launch)
        mean = centers[i] + shift_intercept[i] - shift_slope[i] * distance
        spread = spread_intercept[i] + spread_slope[i] * distance
        z = (observed - mean) / spread
        total += weights[i] * exp(-0.5 * z * z) / (spread * sqrt(2.0 * pi))
    assert log(total) == pytest.approx(-1.911415018302467, abs=1e-14)
