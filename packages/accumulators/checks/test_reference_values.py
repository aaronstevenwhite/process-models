"""Independent reference values for the pinned constants of the accumulators tests.

Each value pinned in ``src/accumulators.qvr.md``, ``src/accumulators/ballistic.qvr.md``
or ``src/accumulators/race.qvr.md`` that is not a closed form
written in the test itself is recomputed here from the published equations,
with the Python standard library only, so that a pinned constant cannot have
been copied from the code under test.

- The linear ballistic accumulator follows Brown and Heathcote (2008), Eqs. 1
  to 3, and the narrow-range values integrate the fixed-start law over the
  starting point with a 20-point Gauss-Legendre rule.
- The Wiener first-passage density follows the large-time series of Navarro
  and Fuss (2009) for the lower boundary, with the upper boundary
  obtained by reflection, and is cross-checked against their small-time series.
"""

from math import cos, erfc, exp, log, pi, sin, sqrt

import pytest


def normal_tail(z: float) -> float:
    """Return the standard normal survival function at ``z``.

    Parameters
    ----------
    z : float
        The standardized point.

    Returns
    -------
    float
        The probability that a standard normal variable exceeds ``z``.
    """
    return 0.5 * erfc(z / sqrt(2.0))


def normal_density(z: float) -> float:
    """Return the standard normal density at ``z``.

    Parameters
    ----------
    z : float
        The standardized point.

    Returns
    -------
    float
        The density of the standard normal distribution.
    """
    return exp(-0.5 * z * z) / sqrt(2.0 * pi)


def lba_density(b: float, a: float, v: float, s: float, t: float) -> float:
    """Return the finishing-time density of one accumulator.

    Parameters
    ----------
    b : float
        The threshold.
    a : float
        The width of the uniform range of starting points.
    v : float
        The mean drift.
    s : float
        The standard deviation of the drift.
    t : float
        The decision time.

    Returns
    -------
    float
        Brown and Heathcote (2008), Eq. 2.
    """
    lower = (b - a - t * v) / (t * s)
    upper = (b - t * v) / (t * s)
    return (
        -v * normal_tail(upper)
        + s * normal_density(lower)
        + v * normal_tail(lower)
        - s * normal_density(upper)
    ) / a


def lba_cdf(b: float, a: float, v: float, s: float, t: float) -> float:
    """Return the finishing-time distribution function of one accumulator.

    Parameters
    ----------
    b : float
        The threshold.
    a : float
        The width of the uniform range of starting points.
    v : float
        The mean drift.
    s : float
        The standard deviation of the drift.
    t : float
        The decision time.

    Returns
    -------
    float
        Brown and Heathcote (2008), Eq. 1.
    """
    lower = (b - a - t * v) / (t * s)
    upper = (b - t * v) / (t * s)
    cdf_lower = 1.0 - normal_tail(lower)
    cdf_upper = 1.0 - normal_tail(upper)
    return (
        1.0
        + (b - a - t * v) / a * cdf_lower
        - (b - t * v) / a * cdf_upper
        + t * s / a * normal_density(lower)
        - t * s / a * normal_density(upper)
    )


def legendre_rule(size: int) -> list[tuple[float, float]]:
    """Return the nodes and weights of Gauss-Legendre quadrature on [-1, 1].

    Parameters
    ----------
    size : int
        The number of nodes.

    Returns
    -------
    list[tuple[float, float]]
        Pairs of node and weight, found by Newton's method on the Legendre
        polynomial of degree ``size``.
    """
    rule = []
    for i in range(1, size + 1):
        x = cos(pi * (i - 0.25) / (size + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, size + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            slope = size * (x * p1 - p0) / (x * x - 1.0)
            step = p1 / slope
            x -= step
            if abs(step) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, size + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        slope = size * (x * p1 - p0) / (x * x - 1.0)
        rule.append((x, 2.0 / ((1.0 - x * x) * slope * slope)))
    return rule


def averaged_start(b: float, a: float, v: float, s: float, t: float) -> tuple[float, float]:
    """Average the fixed-start density and distribution over the starting point.

    Parameters
    ----------
    b : float
        The threshold.
    a : float
        The width of the uniform range of starting points.
    v : float
        The mean drift.
    s : float
        The standard deviation of the drift.
    t : float
        The decision time.

    Returns
    -------
    tuple[float, float]
        The density and the distribution function, each the mean over a
        margin uniform on ``[b - a, b]`` of the fixed-start law, whose
        distribution function is the normal tail at ``(m/t - v)/s`` and whose
        density is ``phi((m/t - v)/s) m / (s t**2)``.
    """
    density = 0.0
    cdf = 0.0
    for node, weight in legendre_rule(20):
        margin = b - a + 0.5 * (1.0 + node) * a
        z = (margin / t - v) / s
        density += 0.5 * weight * normal_density(z) * margin / (s * t * t)
        cdf += 0.5 * weight * normal_tail(z)
    return density, cdf


def wiener_lower_large(a: float, w: float, v: float, t: float) -> float:
    """Return the lower-boundary first-passage density by the large-time series.

    Parameters
    ----------
    a : float
        The boundary separation.
    w : float
        The relative starting point.
    v : float
        The drift, positive toward the upper boundary.
    t : float
        The decision time.

    Returns
    -------
    float
        The large-time series of Navarro and Fuss (2009), summed to 400 terms.
    """
    u = t / (a * a)
    series = sum(k * exp(-k * k * pi * pi * u / 2.0) * sin(k * pi * w) for k in range(1, 401))
    return pi / (a * a) * exp(-v * a * w - v * v * t / 2.0) * series


def wiener_lower_small(a: float, w: float, v: float, t: float) -> float:
    """Return the lower-boundary first-passage density by the small-time series.

    Parameters
    ----------
    a : float
        The boundary separation.
    w : float
        The relative starting point.
    v : float
        The drift, positive toward the upper boundary.
    t : float
        The decision time.

    Returns
    -------
    float
        The small-time series of Navarro and Fuss (2009), over indices -200 to 200.
    """
    u = t / (a * a)
    series = sum(
        (w + 2 * k) * exp(-((w + 2 * k) ** 2) / (2.0 * u)) for k in range(-200, 201)
    )
    standard = series / sqrt(2.0 * pi * u ** 3)
    return exp(-v * a * w - v * v * t / 2.0) * standard / (a * a)


FIRST = (1.0, 0.5, 1.0, 1.0)
SECOND = (1.2, 0.3, 0.6, 0.8)


def test_identical_clock_marginals() -> None:
    """The marginals pinned in ``ballot_fixture`` follow Eqs. 1 and 2."""
    assert lba_density(*FIRST, 0.5) == pytest.approx(0.9966326039016646, abs=1e-14)
    assert lba_cdf(*FIRST, 0.5) == pytest.approx(0.31562680981374647, abs=1e-14)


def test_distinct_clock_race() -> None:
    """The joint densities pinned in ``distinct_race`` follow Eq. 3."""
    t = 0.75 - 0.25
    first_wins = lba_density(*FIRST, t) * (1.0 - lba_cdf(*SECOND, t))
    second_wins = lba_density(*SECOND, t) * (1.0 - lba_cdf(*FIRST, t))
    deadline = (1.0 - lba_cdf(*FIRST, t)) * (1.0 - lba_cdf(*SECOND, t))
    assert first_wins == pytest.approx(0.9633155674294724, abs=1e-14)
    assert second_wins == pytest.approx(0.25315418781819327, abs=1e-14)
    assert deadline == pytest.approx(0.6614948632593977, abs=1e-14)


@pytest.mark.parametrize(
    ("a", "t0", "w", "v", "time", "lower_log", "upper_log"),
    [
        (1.5, 0.2, 0.3, 0.8, 0.6, -1.0862880993582456, -0.22749419347166525),
        (1.0, 0.2, 0.5, 0.0, 0.6, -0.8291914102961070, -0.8291914102961070),
    ],
)
def test_wiener_densities(a: float, t0: float, w: float, v: float, time: float, lower_log: float, upper_log: float) -> None:
    """The log densities pinned in ``asymmetric_wiener`` and ``symmetric_wiener`` follow both series."""
    t = time - t0
    lower = wiener_lower_large(a, w, v, t)
    upper = wiener_lower_large(a, 1.0 - w, -v, t)
    assert lower == pytest.approx(wiener_lower_small(a, w, v, t), rel=1e-13)
    assert upper == pytest.approx(wiener_lower_small(a, 1.0 - w, -v, t), rel=1e-13)
    assert log(lower) == pytest.approx(lower_log, abs=1e-13)
    assert log(upper) == pytest.approx(upper_log, abs=1e-13)


@pytest.mark.parametrize(
    ("start_range", "density", "cdf"),
    [
        (0.999e-3, 0.39874294242463476, 0.5001992716524879),
        (1.001e-3, 0.3987425432166921, 0.5001996705946685),
    ],
)
def test_narrow_switch(start_range: float, density: float, cdf: float) -> None:
    """The values pinned in ``narrow_switch`` average the fixed-start law."""
    value = averaged_start(1.0, start_range, 1.0, 1.0, 1.0)
    assert value[0] == pytest.approx(density, abs=1e-15)
    assert value[1] == pytest.approx(cdf, abs=1e-15)
    assert lba_density(1.0, start_range, 1.0, 1.0, 1.0) == pytest.approx(density, abs=1e-12)
    assert lba_cdf(1.0, start_range, 1.0, 1.0, 1.0) == pytest.approx(cdf, abs=1e-12)


def conditional_quantile(q: float) -> float:
    """Return a quantile of the passage law conditional on finishing.

    Parameters
    ----------
    q : float
        The probability.

    Returns
    -------
    float
        The time ``t`` at which ``lba_cdf(*FIRST, t) / (1 - normal_tail(1))``
        equals ``q``, found by bisection on a logarithmic scale.
    """
    finished = 1.0 - normal_tail(1.0)
    low, high = 1e-6, 1e6
    for _ in range(200):
        middle = sqrt(low * high)
        if lba_cdf(*FIRST, middle) / finished < q:
            low = middle
        else:
            high = middle
    return sqrt(low * high)


def test_defective_passage_law() -> None:
    """The passage law at v/s = 1 leaves an atom at infinity and has the pinned quartiles."""
    rule = legendre_rule(64)
    mass = 0.0
    for node, weight in rule:
        u = 0.5 * (1.0 + node)
        mass += 0.5 * weight * lba_density(*FIRST, u / (1.0 - u)) / (1.0 - u) ** 2
    assert mass == pytest.approx(1.0 - normal_tail(1.0), abs=1e-12)
    assert normal_tail(1.0) == pytest.approx(0.15865525393145705, abs=1e-15)
    assert 1.0 - normal_tail(1.0) == pytest.approx(0.8413447460685429, abs=1e-15)
    assert conditional_quantile(0.25) == pytest.approx(0.40398411541001156, rel=1e-13)
    assert conditional_quantile(0.5) == pytest.approx(0.6221102666354464, rel=1e-13)
    assert conditional_quantile(0.75) == pytest.approx(1.131645818393079, rel=1e-13)
