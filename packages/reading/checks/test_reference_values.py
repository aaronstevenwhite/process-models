"""Independent reference values for the pinned constants of the reading tests.

The values pinned in ``src/reading/links.qvr.md`` and
``src/reading/targeting.qvr.md`` that are not closed forms written in the
tests themselves are recomputed here with the Python standard library only.

- The logistic-normal average is computed by the trapezoidal rule on a fine
  grid, which converges geometrically for this smooth, rapidly decaying
  integrand, and by an independently constructed nine-point Gauss-Hermite rule.
- The landing density is the two-component normal mixture of Seelig et al.
  (2020, eq. 20) written out term by term, for one saccade and summed over
  two saccades with their own launches and target weights.
- The E-Z Reader gamma shape is 1 / 0.22^2, and the landing log densities
  are normal log densities at the systematic error and spread of the
  landing map in ``src/reading/examples/ez_reader.qvr.md``, written out
  from its formula, for a saccade launched from 0 after a fixation of
  e^4.3 ms.
- The E-Z Reader refixation chance at a landing site is 0.05 times its
  distance from the nearest center, at most one, and the draws of the
  fixed-draw refixation tests are checked to bracket it.
- The SWIFT history values are recomputed by hand traces and by two sums
  over every assignment of targets to the saccades, each with the
  mislocation factor of Section 3, case 3: ``swift_enumerated`` for the
  two-word fixture, and ``swift_counted``, which runs the counters of
  Table 1 of Seelig et al. (2020) along ``swift_targeted`` for any
  parameters, line and gaze.
"""

from itertools import product
from math import exp, fsum, inf, log, pi, sqrt

import pytest

REFERENCE = 0.6477264385258688
NINE_POINT = 0.6480238755333352
TOLERANCE = 5e-4
SWIFT_HISTORY = -35.232006694391124
SWIFT_REFIXATION = -31.179700202426066
SWIFT_PAUSING = -38.1672103393766
SWIFT_BOTH = -38.8761515234922
SWIFT_RESET = -63.19252500951385
SWIFT_TWO = -90.88929800982311
SWIFT_NONE = -17.060101665155834
SWIFT_TWO_STEP = -37.24144460682522
SWIFT_STEPPED = -103.73725148614558
SWIFT_THREE_WORDS = -137.4932923315287
SWIFT_LETTERED = -97.57346357791947
SWIFT_RESTART_STEP = -73.69232602531902
EZ_GAMMA_SHAPE = 20.66115702479339
EZ_LANDING_ALONE = -1.5142487130089977
EZ_LANDING_MIXTURE = -1.7311162986648847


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


def test_two_saccade_landings() -> None:
    """Two saccades with their own launches and target weights score as the sum of their mixtures."""
    parameters = [(0.5, 0.25, 1.0, 0.5), (-0.5, 0.5, 0.5, 0.25)]
    centers = [0.0, 6.0]
    weights = [[1.0 / 3.0, 2.0 / 3.0], [0.75, 0.25]]
    total = []
    for launch, observed, row in zip([2.0, 8.0], [2.0, 5.0], weights):
        terms = []
        for (shift, slope, spread, spread_slope), center, weight in zip(parameters, centers, row):
            distance = abs(center - launch)
            mean = center + shift - slope * distance
            deviation = spread + spread_slope * distance
            terms.append(weight * exp(-0.5 * ((observed - mean) / deviation) ** 2) / (deviation * sqrt(2.0 * pi)))
        total.append(log(fsum(terms)))
    assert total[0] == pytest.approx(-1.911415018302467, abs=1e-14)
    assert total[1] == pytest.approx(-2.174001742404226, abs=1e-14)
    assert fsum(total) == pytest.approx(-4.085416760706693, abs=1e-14)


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


def test_refixation_brackets() -> None:
    """The draws of the fixed-draw refixation tests bracket the chance, and a doubled or halved slope leaves the bracket."""
    site = 7.0 + 2.0 * 1.55
    chance = refixation_chance(site)
    assert chance == pytest.approx(0.155, abs=1e-12)
    assert 0.15 < chance < 0.16
    assert not 0.15 < 2.0 * chance < 0.16 and not 0.15 < 0.5 * chance < 0.16
    assert refixation_chance(11.0) == 0.2
    assert 0.199 < refixation_chance(11.0) < 0.201
    assert not 0.199 < 2.0 * refixation_chance(11.0) < 0.201 and not 0.199 < 0.5 * refixation_chance(11.0) < 0.201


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
    5.5 on word 1; then 12 units pass with no transition. Aimed at word 0, the
    landing is mislocated (Section 3.1) and starts a labile stage at once whose
    mean duration is multiplied by 1/M = 1/1.5 (Section 3, case 3), which runs
    through the final interval.

    Returns
    -------
    float
        The sum of the log densities of the six transitions and the log of the
        two targets' terms, each the target's weight times its landing density
        times the probability that nothing happens in the final interval.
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
    near = normal_density(5.5, 0.0 + 0.5, 1.0) * exp(-12.0 * 1.5 / 100.0)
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
    is multiplied by f^r = 1/R (Section 3.2, case 3, Eq. 25); it ends after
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


def swift_branch(
    transitions: list[tuple[float, int]],
    final_wait: float,
    landings: list[float],
    targets: tuple[int, ...],
    steps: tuple[int, int, int, int],
) -> float:
    """Return the log probability of a SWIFT history and its targets, from Seelig et al. (2020).

    The words, parameters and gaze of ``swift_history``, with refixation factor
    R = 0.9 and mislocation factor M = 1.5. The counters run along the
    transitions (Table 1); a labile stage at its last step pauses while a
    nonlabile stage or a saccade runs (Section 3, case 1); a rising word pauses
    during a saccade (Section 2.4). A landing on the word fixated before resets
    the timer and starts a labile stage of factor 1/R, and otherwise a landing
    on a word other than its target does so with factor 1/M (Section 3, case 3).
    With no word active, the targets are equally likely.

    Parameters
    ----------
    transitions : list[tuple[float, int]]
        Each transition's wait and counter, 0 the timer, 1 to 3 the saccade
        stages, and 4 + j word j.
    final_wait : float
        The time after the last transition with none.
    landings : list[float]
        The landing position of each saccade.
    targets : tuple[int, ...]
        The target of each saccade.
    steps : tuple[int, int, int, int]
        The number of steps of the timer, the labile stage, the nonlabile
        stage and the saccade.

    Returns
    -------
    float
        The log probability of the transitions, the final interval, the
        landings and the targets, or negative infinity.

    Raises
    ------
    IndexError
        If the transitions end more saccades than there are landings.
    """
    timer_steps, labile_steps, nonlabile_steps, execution_steps = steps
    alpha, inhibition, span, centers = 50.0, 0.6, 8.0, (0.0, 6.0)
    state = {"timer": 0, "labile": None, "factor": 1.0, "nonlabile": None, "execution": None}
    words, falling, done = [0, 0], [False, False], [False, False]
    gaze, fixated, aim, launch, saccade = 0.0, 0, [0.0, 0.0], 0.0, 0
    total = 0.0

    def log_or_never(x: float) -> float:
        return log(x) if x > 0.0 else -float("inf")

    def rates() -> list[float]:
        activation = [alpha * w for w in words]
        timer = timer_steps / 250.0 / (1.0 + inhibition * activation[fixated] / alpha)
        running = state["nonlabile"] is not None or state["execution"] is not None
        labile = state["labile"]
        paused = labile is not None and labile + 1 >= labile_steps and running
        labile_rate = labile_steps / (100.0 * state["factor"]) if labile is not None and not paused else 0.0
        nonlabile_rate = nonlabile_steps / 50.0 if state["nonlabile"] is not None else 0.0
        execution_rate = execution_steps / 20.0 if state["execution"] is not None else 0.0
        moving = [not d and (state["execution"] is None or f) for d, f in zip(done, falling)]
        word_rates = [letter_rate(c - gaze, span) / alpha if m else 0.0 for c, m in zip(centers, moving)]
        return [timer, labile_rate, nonlabile_rate, execution_rate, *word_rates]

    def restart(factor: float) -> None:
        state.update(timer=0, labile=0, factor=factor)

    for wait, event in transitions:
        current = rates()
        total += log_or_never(current[event]) - wait * fsum(current)
        if event == 0:
            state["timer"] += 1
            if state["timer"] >= timer_steps:
                restart(1.0)
        elif event == 1 and state["labile"] is not None:
            if state["labile"] + 1 >= labile_steps:
                powered = [alpha * w for w in words]
                norm = fsum(powered)
                aim = [log_or_never(a / norm) for a in powered] if norm > 0.0 else [log(0.5), log(0.5)]
                state.update(labile=None, nonlabile=0)
            else:
                state["labile"] += 1
        elif event == 2 and state["nonlabile"] is not None:
            if state["nonlabile"] + 1 >= nonlabile_steps:
                state.update(nonlabile=None, execution=0)
                launch = gaze
            else:
                state["nonlabile"] += 1
        elif event == 3 and state["execution"] is not None:
            if state["execution"] + 1 >= execution_steps:
                state["execution"] = None
                landing, target = landings[saccade], targets[saccade]
                distance = abs(centers[target] - launch)
                density = normal_density(landing, centers[target] + 0.5 - 0.25 * distance, 1.0 + 0.5 * distance)
                total += aim[target] + log_or_never(density)
                landed = min(range(2), key=lambda j: abs(centers[j] - landing))
                refixation = landed == fixated
                gaze, fixated, saccade = landing, landed, saccade + 1
                if refixation:
                    restart(1.0 / 0.9)
                elif landed != target:
                    restart(1.0 / 1.5)
            else:
                state["execution"] += 1
        elif event >= 4:
            j = event - 4
            words[j] += -1 if falling[j] else 1
            falling[j] = falling[j] or words[j] >= 1
            done[j] = done[j] or (falling[j] and words[j] <= 0)
    return total - final_wait * fsum(rates())


def swift_enumerated(
    transitions: list[tuple[float, int]],
    final_wait: float,
    landings: list[float],
    steps: tuple[int, int, int, int] = (1, 1, 1, 1),
) -> float:
    """Return the log likelihood of a SWIFT history by summing over every sequence of targets.

    Parameters
    ----------
    transitions : list[tuple[float, int]]
        Each transition's wait and counter.
    final_wait : float
        The time after the last transition with none.
    landings : list[float]
        The landing position of each saccade.
    steps : tuple[int, int, int, int]
        The number of steps of the timer, the labile stage, the nonlabile
        stage and the saccade.

    Returns
    -------
    float
        The log of the sum, over the target sequences, of the probability of
        the history with those targets.
    """
    terms = [swift_branch(transitions, final_wait, landings, targets, steps) for targets in product(range(2), repeat=len(landings))]
    finite = [t for t in terms if t > -float("inf")]
    if not finite:
        return -float("inf")
    top = max(finite)
    return top + log(fsum(exp(t - top) for t in finite))


def test_swift_enumerated() -> None:
    """The pinned SWIFT values agree with the sum over every sequence of targets."""
    history = [(10.0, 4), (15.0, 5), (20.0, 0), (30.0, 1), (5.0, 2), (8.0, 3)]
    refixation = [(5.0, 4), (20.0, 0), (30.0, 1), (5.0, 2), (8.0, 3), (25.0, 1)]
    pausing = [(5.0, 5), (20.0, 0), (30.0, 1), (5.0, 0), (5.0, 2), (8.0, 3), (4.0, 1)]
    both = [(5.0, 4), (3.0, 5), (20.0, 0), (30.0, 1), (5.0, 2), (8.0, 3), (25.0, 1)]
    reset = [(2.0, 4), (3.0, 5), (4.0, 0), (4.0, 0), (4.0, 0), (10.0, 1), (5.0, 2), (3.0, 0), (6.0, 3), (4.0, 0), (4.0, 0), (7.0, 1)]
    two = [(2.0, 4), (3.0, 5), (4.0, 0), (4.0, 0), (10.0, 1), (6.0, 1), (4.0, 0), (4.0, 0), (5.0, 1), (3.0, 0), (5.0, 2), (6.0, 3), (7.0, 1), (4.0, 0), (5.0, 1), (5.0, 2), (6.0, 3), (7.0, 1)]
    overlap = [(10.0, 0), (20.0, 1), (5.0, 0), (5.0, 1), (5.0, 2), (8.0, 3)]
    assert swift_enumerated(history, 12.0, [5.5]) == pytest.approx(SWIFT_HISTORY, abs=1e-12)
    assert swift_enumerated(refixation, 10.0, [0.5]) == pytest.approx(SWIFT_REFIXATION, abs=1e-12)
    assert swift_enumerated(pausing, 6.0, [5.5]) == pytest.approx(SWIFT_PAUSING, abs=1e-12)
    assert swift_enumerated(both, 10.0, [0.5]) == pytest.approx(SWIFT_BOTH, abs=1e-12)
    assert swift_enumerated(reset, 3.0, [3.1], (3, 1, 1, 1)) == pytest.approx(SWIFT_RESET, abs=1e-12)
    assert swift_enumerated(two, 3.0, [3.1, 0.5], (2, 2, 1, 1)) == pytest.approx(SWIFT_TWO, abs=1e-12)
    assert swift_enumerated([(4.0, 4), (6.0, 0), (5.0, 1)], 2.0, []) == pytest.approx(SWIFT_NONE, abs=1e-12)
    two_step = [(10.0, 4), (15.0, 5), (20.0, 0), (30.0, 1), (5.0, 2), (4.0, 3), (4.0, 3)]
    assert swift_enumerated(two_step, 12.0, [5.5], (1, 1, 1, 2)) == pytest.approx(SWIFT_TWO_STEP, abs=1e-12)
    assert swift_enumerated(overlap, 12.0, [5.5]) == -float("inf")


SWIFT_LANDING = (0.5, 0.25, 1.0, 0.5)
SWIFT_BASE = {
    "timer_steps": 1, "timer_mean": 250.0, "inhibition": 0.6, "labile_steps": 1, "labile_mean": 100.0,
    "nonlabile_steps": 1, "nonlabile_mean": 50.0, "execution_steps": 1, "execution_mean": 20.0,
    "activation_steps": 1, "intercept": 50.0, "slope": 0.75, "span": 8.0, "length_exponent": 0.5,
    "power": 1.0, "refixation": 0.9, "mislocation": 1.5,
}

def swift_targeted(
    params: dict[str, float],
    letters: list[list[float]],
    centers: list[float],
    log_frequency: list[float],
    max_log_frequency: float,
    gaze: float,
    transitions: list[tuple[float, int]],
    final_wait: float,
    landings: list[float],
    targets: tuple[int, ...],
) -> float:
    """Return the log probability of a SWIFT history together with the target of each saccade.

    The counters follow Table 1 of Seelig et al. (2020), with labile pausing and
    the labile stage that a refixation or a mislocated fixation starts (Section
    3, cases 1 and 3). A landing on the word fixated before is a refixation; any
    other landing on a word other than its target is mislocated. Each resets the
    timer and starts a labile stage whose mean duration is multiplied by 1/R or
    1/M.

    Parameters
    ----------
    params : dict[str, float]
        The SWIFT parameters, keyed as in ``SWIFT_BASE``; step counts are integers.
    letters : list[list[float]]
        Each word's letter positions.
    centers : list[float]
        Each word's center, which saccades aim at and which the nearest word
        to a position is measured from (ties go to the lower index).
    log_frequency : list[float]
        Each word's log frequency.
    max_log_frequency : float
        The largest log frequency of the corpus, which scales the ceilings
        (Seelig et al., 2020, Eq. 13).
    gaze : float
        The initial gaze.
    transitions : list[tuple[float, int]]
        The waits and counters of the transitions: 0 the timer, 1 to 3 the
        labile, nonlabile and execution stages, 4 + j word j.
    final_wait : float
        The time after the last transition with no transition.
    landings : list[float]
        The landing position of each saccade.
    targets : tuple[int, ...]
        The target of each saccade.

    Returns
    -------
    float
        The log probability, or negative infinity if a transition or a target
        has probability zero.

    Raises
    ------
    ValueError
        If the transitions do not end exactly one saccade per landing position.
    """
    words = len(letters)
    ceilings = [params["intercept"] * (1.0 - params["slope"] * f / max_log_frequency) for f in log_frequency]
    steps = {name: int(params[name]) for name in ("timer_steps", "labile_steps", "nonlabile_steps", "execution_steps", "activation_steps")}

    def nearest(position: float) -> int:
        return min(range(words), key=lambda j: (abs(centers[j] - position), j))

    timer, labile, nonlabile, execution, stretch = 0, None, None, None, 1.0
    counts, falling, done = [0] * words, [False] * words, [False] * words
    where, fixated, launch, aim, saccade = gaze, nearest(gaze), gaze, [0.0] * words, 0

    def activation() -> list[float]:
        return [ceilings[j] * counts[j] / steps["activation_steps"] for j in range(words)]

    def rates() -> list[float]:
        foveal = activation()[fixated]
        executing = execution is not None
        paused = labile is not None and labile + 1 >= steps["labile_steps"] and (nonlabile is not None or executing)
        out = [
            steps["timer_steps"] / params["timer_mean"] / (1.0 + params["inhibition"] * foveal / params["intercept"]),
            steps["labile_steps"] / (params["labile_mean"] * stretch) if labile is not None and not paused else 0.0,
            steps["nonlabile_steps"] / params["nonlabile_mean"] if nonlabile is not None else 0.0,
            steps["execution_steps"] / params["execution_mean"] if executing else 0.0,
        ]
        for j in range(words):
            field = fsum(letter_rate(c - where, params["span"]) for c in letters[j]) / len(letters[j]) ** params["length_exponent"]
            moving = not done[j] and (falling[j] or not executing)
            out.append(steps["activation_steps"] / params["intercept"] * field if moving else 0.0)
        return out

    def weights(values: list[float]) -> list[float]:
        if params["power"] == 0.0 or not any(v > 0.0 for v in values):
            return [1.0 / words] * words
        powered = [v ** params["power"] if v > 0.0 else 0.0 for v in values]
        return [v / fsum(powered) for v in powered]

    total = 0.0
    shift_intercept, shift_slope, spread_intercept, spread_slope = SWIFT_LANDING
    for wait, event in transitions:
        current = rates()
        if current[event] <= 0.0:
            return -inf
        total += log(current[event]) - wait * fsum(current)
        if event == 0:
            timer += 1
            if timer >= steps["timer_steps"]:
                timer, labile, stretch = 0, 0, 1.0
        elif event == 1:
            if labile + 1 >= steps["labile_steps"]:
                labile, nonlabile, aim = None, 0, weights(activation())
            else:
                labile += 1
        elif event == 2:
            if nonlabile + 1 >= steps["nonlabile_steps"]:
                nonlabile, execution, launch = None, 0, where
            else:
                nonlabile += 1
        elif event == 3:
            if execution + 1 >= steps["execution_steps"]:
                execution = None
                if saccade == len(landings):
                    raise ValueError("a saccade ends with no landing position left")
                target, where = targets[saccade], landings[saccade]
                if aim[target] <= 0.0:
                    return -inf
                distance = abs(centers[target] - launch)
                mean = centers[target] + shift_intercept - shift_slope * distance
                total += log(aim[target]) + log(normal_density(where, mean, spread_intercept + spread_slope * distance))
                saccade += 1
                previous, fixated = fixated, nearest(where)
                if fixated == previous:
                    timer, labile, stretch = 0, 0, 1.0 / params["refixation"]
                elif fixated != target:
                    timer, labile, stretch = 0, 0, 1.0 / params["mislocation"]
            else:
                execution += 1
        else:
            j = event - 4
            counts[j] += -1 if falling[j] else 1
            falling[j] = falling[j] or counts[j] >= steps["activation_steps"]
            done[j] = done[j] or (falling[j] and counts[j] <= 0)
    if saccade != len(landings):
        raise ValueError("the transitions end fewer saccades than there are landing positions")
    return total - final_wait * fsum(rates())


def swift_counted(
    params: dict[str, float],
    letters: list[list[float]],
    centers: list[float],
    log_frequency: list[float],
    max_log_frequency: float,
    gaze: float,
    transitions: list[tuple[float, int]],
    final_wait: float,
    landings: list[float],
) -> float:
    """Return the log likelihood of a SWIFT history, summed over every sequence of targets.

    Parameters
    ----------
    params : dict[str, float]
        The SWIFT parameters, keyed as in ``SWIFT_BASE``.
    letters : list[list[float]]
        Each word's letter positions.
    centers : list[float]
        Each word's center.
    log_frequency : list[float]
        Each word's log frequency.
    max_log_frequency : float
        The largest log frequency of the corpus.
    gaze : float
        The initial gaze.
    transitions : list[tuple[float, int]]
        The waits and counters of the transitions.
    final_wait : float
        The time after the last transition with no transition.
    landings : list[float]
        The landing position of each saccade.

    Returns
    -------
    float
        The log of the sum over target sequences of ``swift_targeted``.
    """
    terms = [swift_targeted(params, letters, centers, log_frequency, max_log_frequency, gaze, transitions, final_wait, landings, t) for t in product(range(len(letters)), repeat=len(landings))]
    finite = [t for t in terms if t > -inf]
    if not finite:
        return -inf
    top = max(finite)
    return top + log(fsum(exp(t - top) for t in finite))



def test_swift_counted_matches_enumeration() -> None:
    """The general oracle reproduces the pinned values of the two-word histories."""
    two, flat = [[0.0], [6.0]], [0.0, 0.0]
    history = [(10.0, 4), (15.0, 5), (20.0, 0), (30.0, 1), (5.0, 2), (8.0, 3)]
    both = [(5.0, 4), (3.0, 5), (20.0, 0), (30.0, 1), (5.0, 2), (8.0, 3), (25.0, 1)]
    reset = [(2.0, 4), (3.0, 5), (4.0, 0), (4.0, 0), (4.0, 0), (10.0, 1), (5.0, 2), (3.0, 0), (6.0, 3), (4.0, 0), (4.0, 0), (7.0, 1)]
    two_saccades = [(2.0, 4), (3.0, 5), (4.0, 0), (4.0, 0), (10.0, 1), (6.0, 1), (4.0, 0), (4.0, 0), (5.0, 1), (3.0, 0), (5.0, 2), (6.0, 3), (7.0, 1), (4.0, 0), (5.0, 1), (5.0, 2), (6.0, 3), (7.0, 1)]
    assert swift_counted(SWIFT_BASE, two, [0.0, 6.0], flat, 1.0, 0.0, history, 12.0, [5.5]) == pytest.approx(SWIFT_HISTORY, abs=1e-12)
    assert swift_counted(SWIFT_BASE, two, [0.0, 6.0], flat, 1.0, 0.0, both, 10.0, [0.5]) == pytest.approx(SWIFT_BOTH, abs=1e-12)
    assert swift_counted(dict(SWIFT_BASE, timer_steps=3), two, [0.0, 6.0], flat, 1.0, 0.0, reset, 3.0, [3.1]) == pytest.approx(SWIFT_RESET, abs=1e-12)
    params = dict(SWIFT_BASE, timer_steps=2, labile_steps=2)
    assert swift_counted(params, two, [0.0, 6.0], flat, 1.0, 0.0, two_saccades, 3.0, [3.1, 0.5]) == pytest.approx(SWIFT_TWO, abs=1e-12)


def test_swift_stepped() -> None:
    """The pinned value of two-step counters, target power 2, a falling word and two saccades."""
    params = dict(SWIFT_BASE, timer_steps=2, labile_steps=2, nonlabile_steps=2, execution_steps=2, activation_steps=2, power=2.0)
    history = [(4.0, 4), (6.0, 5), (5.0, 4), (10.0, 0), (12.0, 0), (15.0, 1), (14.0, 1), (3.0, 2), (4.0, 2), (2.0, 4), (5.0, 3),
               (4.0, 3), (3.0, 4), (6.0, 5), (9.0, 0), (8.0, 0), (11.0, 1), (10.0, 1), (3.0, 2), (2.0, 2), (4.0, 3), (5.0, 3)]
    value = swift_counted(params, [[0.0], [6.0]], [0.0, 6.0], [0.0, 0.0], 1.0, 1.0, history, 7.0, [5.0, 6.5])
    assert value == pytest.approx(SWIFT_STEPPED, abs=1e-12)


def test_swift_three_words() -> None:
    """The pinned value of three words, target power one half and a word done during a saccade."""
    params = dict(SWIFT_BASE, timer_steps=3, labile_steps=2, nonlabile_steps=1, execution_steps=3, activation_steps=3, power=0.5)
    history = [(4.0, 4), (5.0, 5), (3.0, 4), (8.0, 0), (9.0, 0), (7.0, 0), (12.0, 1), (6.0, 0), (10.0, 1), (3.0, 2), (2.0, 3),
               (3.0, 3), (2.0, 3), (4.0, 5), (3.0, 4), (5.0, 5), (6.0, 0), (7.0, 0), (4.0, 4), (9.0, 1), (8.0, 0), (11.0, 1),
               (4.0, 2), (3.0, 4), (2.0, 3), (3.0, 4), (3.0, 3), (2.0, 3), (5.0, 5)]
    value = swift_counted(params, [[0.0], [5.0], [10.0]], [0.0, 5.0, 10.0], [0.0, 0.0, 0.0], 1.0, 2.0, history, 5.0, [4.0, 9.0])
    assert value == pytest.approx(SWIFT_THREE_WORDS, abs=1e-12)

def test_swift_lettered() -> None:
    """The pinned value of multi-letter words with frequencies, read from an initial gaze on word 1."""
    params = dict(SWIFT_BASE, timer_steps=2, labile_steps=2, activation_steps=2, power=1.5)
    history = [(3.0, 5), (2.0, 4), (4.0, 6), (5.0, 0), (5.0, 0), (6.0, 1), (4.0, 5), (7.0, 1), (3.0, 2), (4.0, 3),
               (5.0, 0), (4.0, 6), (5.0, 0), (6.0, 1), (3.0, 6), (7.0, 1), (3.0, 2), (4.0, 3), (6.0, 0)]
    letters = [[0.0, 1.0], [5.0, 6.0, 7.0], [10.0, 11.0]]
    value = swift_counted(params, letters, [0.5, 6.0, 10.5], [1.0, 0.0, 2.0], 2.0, 5.0, history, 4.0, [10.2, 0.7])
    assert value == pytest.approx(SWIFT_LETTERED, abs=1e-12)
    flat = swift_counted(dict(params, slope=0.0), letters, [0.5, 6.0, 10.5], [1.0, 0.0, 2.0], 2.0, 5.0, history, 4.0, [10.2, 0.7])
    unscaled = swift_counted(dict(params, length_exponent=0.0), letters, [0.5, 6.0, 10.5], [1.0, 0.0, 2.0], 2.0, 5.0, history, 4.0, [10.2, 0.7])
    assert abs(flat - value) > 0.1 and abs(unscaled - value) > 0.1


def test_swift_restart_step() -> None:
    """The pinned value of a history whose second landing is read only through the restart run."""
    params = dict(SWIFT_BASE, labile_steps=2)
    history = [(4.0, 0), (5.0, 1), (6.0, 1), (3.0, 0), (4.0, 1), (5.0, 2), (6.0, 3), (5.0, 1), (6.0, 1), (3.0, 0), (4.0, 1),
               (5.0, 2), (6.0, 3), (5.0, 1), (5.0, 2), (6.0, 3)]
    value = swift_counted(params, [[0.0], [6.0]], [0.0, 6.0], [0.0, 0.0], 1.0, 0.0, history, 3.0, [0.4, 6.1, 6.3])
    assert value == pytest.approx(SWIFT_RESTART_STEP, abs=1e-12)


def normal_log_density(x: float, mean: float, deviation: float) -> float:
    """Return the log of the normal density at ``x``.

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
        The log density.
    """
    z = (x - mean) / deviation
    return -0.5 * z * z - log(deviation) - 0.5 * log(2.0 * pi)


def test_ez_gamma_shape() -> None:
    """The gamma shape gives a standard deviation of 0.22 times the mean."""
    assert 1.0 / 0.22**2 == pytest.approx(EZ_GAMMA_SHAPE, abs=1e-12)


def test_ez_landing_mixture() -> None:
    """The E-Z Reader landing log densities for one target and for a weighted pair."""
    preferred, intercept, divisor, error_intercept, error_slope = 7.0, 7.3, 3.0, 0.5, 0.15
    dwell_log = 4.3

    def component(center: float) -> tuple[float, float]:
        size = abs(center - 0.0)
        bias = (preferred - size) * (intercept - dwell_log) / divisor
        return center + bias, error_intercept + error_slope * size

    near_mean, near_spread = component(4.0)
    far_mean, far_spread = component(11.0)
    assert (near_mean, near_spread, far_mean) == pytest.approx((7.0, 1.1, 7.0), abs=1e-12)
    assert far_spread == pytest.approx(2.15, abs=1e-12)
    alone = normal_log_density(8.1, near_mean, near_spread)
    mixed = log(0.25 * exp(alone) + 0.75 * exp(normal_log_density(8.1, far_mean, far_spread)))
    assert alone == pytest.approx(EZ_LANDING_ALONE, abs=1e-12)
    assert mixed == pytest.approx(EZ_LANDING_MIXTURE, abs=1e-12)


def swift_rates(
    stages: tuple[int | None, int | None, int | None],
    factor: float,
    words: list[int],
    falling: list[bool],
    done: list[bool],
    gaze: float,
    fixated: int,
) -> list[float]:
    """Return the rate of every SWIFT counter in one state (Seelig et al., 2020, Table 1).

    The parameters are those of the direct test of `counter_rates`: a timer of
    3 steps and mean 250 with foveal inhibition 0.6; labile, nonlabile and
    execution stages of 2, 3 and 2 steps and means 100, 50 and 20; 4
    activation steps; intercept 50; a span of 8 on either side; and a length
    exponent of 0.5. The line has three words with ceilings 50, 40 and 30:
    letters at 0 and 2, a letter at 5 and a padded slot, and a letter at 7.
    A labile stage at its last step pauses while a nonlabile stage or a
    saccade runs (Section 3.2, case 1), and a word still rising pauses during
    a saccade (Section 2.4).

    Parameters
    ----------
    stages : tuple[int | None, int | None, int | None]
        The step of the labile, nonlabile and execution stages, or None for a
        stage that is not running.
    factor : float
        The factor by which the labile stage's mean duration is multiplied.
    words : list[int]
        Each word's activation counter.
    falling : list[bool]
        Whether each word is falling.
    done : list[bool]
        Whether each word is done.
    gaze : float
        The gaze position.
    fixated : int
        The fixated word.

    Returns
    -------
    list[float]
        The rates of the timer, the three stages and the three words.
    """
    timer_steps, timer_mean, inhibition = 3, 250.0, 0.6
    labile_steps, labile_mean = 2, 100.0
    nonlabile_steps, nonlabile_mean = 3, 50.0
    execution_steps, execution_mean = 2, 20.0
    activation_steps, intercept, span, exponent = 4, 50.0, 8.0, 0.5
    ceilings = (50.0, 40.0, 30.0)
    letters = ((0.0, 2.0), (5.0,), (7.0,))
    labile, nonlabile, execution = stages
    activation = ceilings[fixated] * words[fixated] / activation_steps
    timer = timer_steps / timer_mean / (1.0 + inhibition * activation / intercept)
    saccade = nonlabile is not None or execution is not None
    paused = labile is not None and labile + 1 >= labile_steps and saccade
    labile_rate = labile_steps / (labile_mean * factor) if labile is not None and not paused else 0.0
    nonlabile_rate = nonlabile_steps / nonlabile_mean if nonlabile is not None else 0.0
    execution_rate = execution_steps / execution_mean if execution is not None else 0.0
    rates = [timer, labile_rate, nonlabile_rate, execution_rate]
    for j, positions in enumerate(letters):
        moving = not done[j] and (execution is None or falling[j])
        processing = fsum(letter_rate(c - gaze, span) for c in positions) / len(positions) ** exponent
        rates.append(activation_steps / intercept * processing if moving else 0.0)
    return rates


SWIFT_RATES_LABILE = [
    0.00923076923076923,
    0.018,
    0.0,
    0.0,
    0.010440873565957616,
    0.005625,
    0.0,
]
SWIFT_RATES_SACCADE = [
    0.00923076923076923,
    0.0,
    0.0,
    0.1,
    0.0,
    0.005625,
    0.0,
]
SWIFT_RATES_PROGRAM = [
    0.008823529411764707,
    0.0,
    0.06,
    0.0,
    0.010440873565957616,
    0.005625,
    0.00328125,
]


def test_swift_counter_rates() -> None:
    """The rates of three states: a labile stage of factor 1/R, a labile stage at its last step paused
    during a saccade, and the same stage paused while the nonlabile stage runs, with word 1 fixated."""
    labile = swift_rates((0, None, None), 1.0 / 0.9, [2, 3, 1], [False, True, False], [False, False, True], 1.0, 0)
    saccade = swift_rates((1, None, 0), 1.0, [2, 3, 1], [False, True, False], [False, False, True], 1.0, 0)
    program = swift_rates((1, 0, None), 1.0, [2, 3, 1], [False, True, False], [False, False, False], 1.0, 1)
    assert labile == pytest.approx(SWIFT_RATES_LABILE, abs=1e-15)
    assert saccade == pytest.approx(SWIFT_RATES_SACCADE, abs=1e-15)
    assert program == pytest.approx(SWIFT_RATES_PROGRAM, abs=1e-15)
