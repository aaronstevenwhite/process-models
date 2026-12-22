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
SWIFT_HISTORY = -35.232004219602864
SWIFT_REFIXATION = -31.179700202426066
SWIFT_PAUSING = -38.1672103393766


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


def refixation_chance(site: float) -> float:
    """Return E-Z Reader's refixation probability at a landing site.

    Parameters
    ----------
    site : float
        The landing site on the line of two words centered at 0 and 7.

    Returns
    -------
    float
        0.05 times the distance from the center of the nearest word, at most
        one; a site midway between the words is nearer the first.
    """
    center = 7.0 if site > 3.5 else 0.0
    return min(1.0, 0.05 * abs(site - center))


def two_fixation_probability(step: float = 1e-4, bound: float = 40.0) -> float:
    """Return the probability that the first landing site is not refixated.

    Parameters
    ----------
    step : float
        The trapezoidal step in standard units of the landing error.
    bound : float
        The half-width of the grid in standard units.

    Returns
    -------
    float
        One less the mean refixation chance at 7 + 1.55 z for standard normal z.
    """
    count = int(round(2.0 * bound / step))
    terms = []
    for i in range(count + 1):
        z = -bound + i * step
        weight = 0.5 if i in (0, count) else 1.0
        terms.append(weight * refixation_chance(7.0 + 1.55 * z) * exp(-0.5 * z * z))
    return 1.0 - step * fsum(terms) / sqrt(2.0 * pi)


def test_simulation_moments() -> None:
    """The pinned moments of repeated E-Z Reader runs and their four-standard-error tolerances."""
    variance_unit = 0.22 * 0.22
    stages = (98.0, 125.0, 25.0)
    variance = variance_unit * fsum(a * a for a in stages)
    assert variance == pytest.approx(1251.3336, abs=1e-9)
    shape = 1.0 / variance_unit
    cumulant = fsum(6.0 * a**4 / shape**3 for a in stages)
    square_sd = sqrt(3.0 * variance * variance + cumulant - variance * variance)
    runs = 200.0
    assert 4.0 * sqrt(variance / runs) == pytest.approx(10.006, abs=1e-3)
    assert 4.0 * square_sd / sqrt(runs) == pytest.approx(518.5, abs=0.05)
    assert 4.0 * sqrt(2.0) * 1.55**2 / sqrt(runs) == pytest.approx(0.961, abs=1e-3)
    probability = two_fixation_probability()
    assert probability == pytest.approx(0.9388050867337576, abs=1e-9)
    assert 4.0 * sqrt(probability * (1.0 - probability) / runs) == pytest.approx(0.0678, abs=1e-4)


def letter_rate(eccentricity: float, span: float) -> float:
    """Return the processing rate of one letter (Seelig et al., 2020, Eqs. 10 and 11).

    Parameters
    ----------
    eccentricity : float
        The letter's distance from the gaze, positive to the right.
    span : float
        The half-width of the processing span on either side.

    Returns
    -------
    float
        The inverted parabola of height 3 / (2 (2 span)) that vanishes outside the span.
    """
    return 1.5 / (2.0 * span) * max(0.0, 1.0 - (eccentricity / span) ** 2)


def normal_density(x: float, mean: float, deviation: float) -> float:
    """Return the normal density at ``x``.

    Parameters
    ----------
    x : float
        The point.
    mean : float
        The mean.
    deviation : float
        The standard deviation.

    Returns
    -------
    float
        The density.
    """
    z = (x - mean) / deviation
    return exp(-0.5 * z * z) / (deviation * sqrt(2.0 * pi))


def swift_history() -> float:
    """Return the log likelihood of a fully observed SWIFT history, from Table 1 of Seelig et al. (2020).

    Two one-letter words at 0 and 6 with log frequency 0, so that both ceilings
    are the intercept 50; one step for the timer, each saccade stage and each
    word's activation; the gaze at 0. The history: word 0 rises after 10 units,
    word 1 after 15, the timer ends after 20, the labile stage after 30 (when
    both activations are 50, so that each word is the target with probability
    one half), the nonlabile stage after 5, and the saccade after 8, landing at
    5.5; then 12 units pass with no transition.

    Returns
    -------
    float
        The sum of the log densities of the six transitions, the log probability
        that nothing happens in the final interval, and the log density of the
        landing position, each target summed out.
    """
    alpha, inhibition, span = 50.0, 0.6, 8.0
    timer_rate = 1.0 / 250.0

    def words(gaze: float, moving: tuple[bool, bool]) -> list[float]:
        return [letter_rate(c - gaze, span) / alpha if m else 0.0 for c, m in zip((0.0, 6.0), moving)]

    def timer(foveal: float) -> float:
        return timer_rate / (1.0 + inhibition * foveal / alpha)

    steps = [
        ([timer(0.0), 0.0, 0.0, 0.0, *words(0.0, (True, True))], 10.0, 4),
        ([timer(50.0), 0.0, 0.0, 0.0, *words(0.0, (True, True))], 15.0, 5),
        ([timer(50.0), 0.0, 0.0, 0.0, *words(0.0, (True, True))], 20.0, 0),
        ([timer(50.0), 1.0 / 100.0, 0.0, 0.0, *words(0.0, (True, True))], 30.0, 1),
        ([timer(50.0), 0.0, 1.0 / 50.0, 0.0, *words(0.0, (True, True))], 5.0, 2),
        ([timer(50.0), 0.0, 0.0, 1.0 / 20.0, *words(0.0, (True, True))], 8.0, 3),
    ]
    total = fsum(log(rates[event]) - wait * fsum(rates) for rates, wait, event in steps)
    terminal = [timer(50.0), 0.0, 0.0, 0.0, *words(5.5, (True, True))]
    total -= 12.0 * fsum(terminal)
    near = normal_density(5.5, 0.0 + 0.5, 1.0)
    far = normal_density(5.5, 6.0 + 0.5 - 0.25 * 6.0, 1.0 + 0.5 * 6.0)
    total += log(0.5 * near + 0.5 * far)
    return total


def swift_refixation() -> float:
    """Return the log likelihood of a SWIFT history with a refixation, from Seelig et al. (2020).

    The words, parameters and gaze of ``swift_history``, with the refixation
    factor 0.9. The history: word 0 rises after 5 units, so that it is the
    only target; the timer ends after 20, the labile stage after 30, the
    nonlabile stage after 5, and the saccade after 8, landing at 0.5 on word
    0 again, while word 1, still rising, pauses (Section 2.4). The refixation
    resets the timer and starts a labile stage at once, whose mean duration
    is multiplied by f_r = 1/R (Section 3, case 3, Eq. 25); it ends after
    25, and then 10 units pass with no transition.

    Returns
    -------
    float
        The sum of the log densities of the six transitions, the log probability
        that nothing happens in the final interval, and the log density of the
        landing position at its only target.
    """
    alpha, inhibition, span, refixation = 50.0, 0.6, 8.0, 0.9
    timer_rate = 1.0 / 250.0

    def words(gaze: float, moving: tuple[bool, bool]) -> list[float]:
        return [letter_rate(c - gaze, span) / alpha if m else 0.0 for c, m in zip((0.0, 6.0), moving)]

    def timer(foveal: float) -> float:
        return timer_rate / (1.0 + inhibition * foveal / alpha)

    steps = [
        ([timer(0.0), 0.0, 0.0, 0.0, *words(0.0, (True, True))], 5.0, 4),
        ([timer(50.0), 0.0, 0.0, 0.0, *words(0.0, (True, True))], 20.0, 0),
        ([timer(50.0), 1.0 / 100.0, 0.0, 0.0, *words(0.0, (True, True))], 30.0, 1),
        ([timer(50.0), 0.0, 1.0 / 50.0, 0.0, *words(0.0, (True, True))], 5.0, 2),
        ([timer(50.0), 0.0, 0.0, 1.0 / 20.0, *words(0.0, (True, False))], 8.0, 3),
        ([timer(50.0), 1.0 / (100.0 / refixation), 0.0, 0.0, *words(0.5, (True, True))], 25.0, 1),
    ]
    total = fsum(log(rates[event]) - wait * fsum(rates) for rates, wait, event in steps)
    terminal = [timer(50.0), 0.0, 1.0 / 50.0, 0.0, *words(0.5, (True, True))]
    total -= 10.0 * fsum(terminal)
    total += log(normal_density(0.5, 0.0 + 0.5, 1.0))
    return total


def swift_pausing() -> float:
    """Return the log likelihood of a SWIFT history with a paused labile stage, from Seelig et al. (2020).

    The words, parameters and gaze of ``swift_history``. The history: word 1
    rises after 5 units, so that it is the only target; the timer ends after
    20 and the labile stage after 30; the timer ends again after 5, and the
    new labile stage, at its last step, pauses (Section 3, case 1) through
    the nonlabile stage, which ends after 5, and the saccade, which ends
    after 8, landing at 5.5 on word 1; the labile stage then ends after 4,
    and 6 units pass with no transition.

    Returns
    -------
    float
        The sum of the log densities of the seven transitions, the log
        probability that nothing happens in the final interval, and the log
        density of the landing position at its only target, launched from 0.
    """
    alpha, inhibition, span = 50.0, 0.6, 8.0
    timer_rate = 1.0 / 250.0

    def words(gaze: float, moving: tuple[bool, bool]) -> list[float]:
        return [letter_rate(c - gaze, span) / alpha if m else 0.0 for c, m in zip((0.0, 6.0), moving)]

    def timer(foveal: float) -> float:
        return timer_rate / (1.0 + inhibition * foveal / alpha)

    steps = [
        ([timer(0.0), 0.0, 0.0, 0.0, *words(0.0, (True, True))], 5.0, 5),
        ([timer(0.0), 0.0, 0.0, 0.0, *words(0.0, (True, True))], 20.0, 0),
        ([timer(0.0), 1.0 / 100.0, 0.0, 0.0, *words(0.0, (True, True))], 30.0, 1),
        ([timer(0.0), 0.0, 1.0 / 50.0, 0.0, *words(0.0, (True, True))], 5.0, 0),
        ([timer(0.0), 0.0, 1.0 / 50.0, 0.0, *words(0.0, (True, True))], 5.0, 2),
        ([timer(0.0), 0.0, 0.0, 1.0 / 20.0, *words(0.0, (False, True))], 8.0, 3),
        ([timer(50.0), 1.0 / 100.0, 0.0, 0.0, *words(5.5, (True, True))], 4.0, 1),
    ]
    total = fsum(log(rates[event]) - wait * fsum(rates) for rates, wait, event in steps)
    terminal = [timer(50.0), 0.0, 1.0 / 50.0, 0.0, *words(5.5, (True, True))]
    total -= 6.0 * fsum(terminal)
    total += log(normal_density(5.5, 6.0 + 0.5 - 0.25 * 6.0, 1.0 + 0.5 * 6.0))
    return total


def test_swift_refixation() -> None:
    """The pinned refixation history value starts a labile stage at once and pauses a rising word."""
    assert swift_refixation() == pytest.approx(SWIFT_REFIXATION, abs=1e-12)


def test_swift_pausing() -> None:
    """The pinned pausing history value holds the labile stage through the nonlabile stage and the saccade."""
    assert swift_pausing() == pytest.approx(SWIFT_PAUSING, abs=1e-12)


def test_swift_history() -> None:
    """The pinned SWIFT history value is the sum of its transitions, final interval and landing."""
    assert swift_history() == pytest.approx(SWIFT_HISTORY, abs=1e-12)
