"""Independent reference values for the pinned constants of the neurodynamics tests.

The values pinned in ``src/neurodynamics/states.qvr.md``,
``src/neurodynamics/examples/jansen_rit.qvr.md`` and
``src/neurodynamics/examples/spm_dcm.qvr.md`` that are not closed forms
written in the tests themselves are recomputed here with the Python standard
library only.

- The evidence of a hidden Markov chain is the explicit sum over every
  sequence of states.
- Weights for the initial state and for each row of the transitions are
  normalized by their totals before the sum, and the likelihoods are not;
  the emission rows of the symbol chain are normalized as well.
- The evidence of a recording too long to enumerate is the same sum carried
  in exact rational arithmetic, whose log is taken only at the end.
- The mean square of 400 independent normal deviations of variance 1/64
  has standard error (1/64) sqrt(2/400), which sets the tolerance of the
  prior's spread in ``src/neurodynamics/examples/spm_dcm.qvr.md``.
- The stationary variance of the Euler-Maruyama chain behind
  ``stationary_power`` solves the discrete Lyapunov equation as a linear
  system, and the standard error of the mean square over the later half of
  the steps sums the exact autocovariances of the square of a stationary
  Gaussian chain.
"""

from fractions import Fraction
from itertools import product
from math import fsum, log, prod, sqrt

import pytest

TWO_STATE_EVIDENCE = 0.178
THREE_STATE_EVIDENCE = 0.11407872499999998
THREE_STATE_LIKELIHOOD_LOG_EVIDENCE = -1.458908065632403
THREE_SYMBOL_LOG_EVIDENCE = -3.709441409626831
LONG_RECORDING_LOG_EVIDENCE = -1602.5772613470078
WEIGHTED_LOG_EVIDENCE = -1.6713133161521876
WEIGHTED_CHAIN_LOG_EVIDENCE = -1.6820086052689356
STATIONARY_VARIANCE = 1.0263153458419736
STATIONARY_TOLERANCE = 0.1433


def evidence(initial: list[float], transition: list[list[float]], likelihoods: list[list[float]]) -> float:
    """Return the probability of a recording under a hidden Markov chain by summing over state sequences.

    Parameters
    ----------
    initial : list[float]
        The distribution of the state at the first observation.
    transition : list[list[float]]
        The transition probabilities, row the state before and column the state after.
    likelihoods : list[list[float]]
        The likelihood of each observation in each state.

    Returns
    -------
    float
        The sum over every sequence of states of its probability times the likelihoods.
    """
    states = len(initial)
    total = []
    for path in product(range(states), repeat=len(likelihoods)):
        steps = prod(transition[a][b] for a, b in zip(path, path[1:]))
        total.append(initial[path[0]] * steps * prod(row[z] for row, z in zip(likelihoods, path)))
    return fsum(total)


def test_two_state_evidence() -> None:
    """The two-state example sums to 0.178 over its four sequences."""
    value = evidence([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], [[0.8, 0.2], [0.2, 0.8]])
    assert value == pytest.approx(TWO_STATE_EVIDENCE, abs=1e-12)


def test_three_state_evidence() -> None:
    """The three-state chain over symbols 0, 1, 1 sums to the pinned value over its 27 sequences."""
    start = [0.2, 0.3, 0.5]
    transition = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]]
    emission = [[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]]
    initial = [fsum(start[i] * transition[i][j] for i in range(3)) for j in range(3)]
    likelihoods = [[emission[j][symbol] for j in range(3)] for symbol in (0, 1, 1)]
    assert evidence(initial, transition, likelihoods) == pytest.approx(THREE_STATE_EVIDENCE, abs=1e-12)


def test_three_state_likelihood_evidence() -> None:
    """The three-state chain over two rows of likelihoods sums to the pinned log evidence over its nine sequences."""
    start = [0.2, 0.3, 0.5]
    transition = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]]
    initial = [fsum(start[i] * transition[i][j] for i in range(3)) for j in range(3)]
    value = log(evidence(initial, transition, [[0.8, 0.3, 0.5], [0.2, 0.7, 0.5]]))
    assert value == pytest.approx(THREE_STATE_LIKELIHOOD_LOG_EVIDENCE, abs=1e-12)


def test_three_symbol_evidence() -> None:
    """The three-state chain emitting symbols 0, 1, 2 of three sums to the pinned log evidence over its 27 sequences."""
    start = [0.2, 0.3, 0.5]
    transition = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]]
    emission = [[0.8, 0.1, 0.1], [0.3, 0.6, 0.1], [0.5, 0.2, 0.3]]
    initial = [fsum(start[i] * transition[i][j] for i in range(3)) for j in range(3)]
    likelihoods = [[emission[j][symbol] for j in range(3)] for symbol in (0, 1, 2)]
    assert log(evidence(initial, transition, likelihoods)) == pytest.approx(THREE_SYMBOL_LOG_EVIDENCE, abs=1e-12)


def normalized(weights: list[float]) -> list[float]:
    """Return weights divided by their total.

    Parameters
    ----------
    weights : list[float]
        Weights that are not negative, with a positive total.

    Returns
    -------
    list[float]
        The distribution proportional to ``weights``.
    """
    total = fsum(weights)
    return [weight / total for weight in weights]


def test_weighted_log_evidence() -> None:
    """Initial weights (2, 1) and rows (2.7, 0.3), (0.2, 1.8) give the pinned log evidence once normalized, and not before."""
    initial = normalized([2.0, 1.0])
    transition = [normalized(row) for row in ([2.7, 0.3], [0.2, 1.8])]
    likelihoods = [[0.8, 0.2], [0.2, 0.8]]
    assert log(evidence(initial, transition, likelihoods)) == pytest.approx(WEIGHTED_LOG_EVIDENCE, abs=1e-12)
    raw = log(evidence([2.0, 1.0], [[2.7, 0.3], [0.2, 1.8]], likelihoods))
    assert abs(raw - WEIGHTED_LOG_EVIDENCE) > 1.0
    first = [fsum(initial[i] * transition[i][j] for i in range(2)) for j in range(2)]
    assert log(evidence(first, transition, likelihoods)) == pytest.approx(WEIGHTED_CHAIN_LOG_EVIDENCE, abs=1e-12)


def symbol_log_evidence(start: list[float], transition: list[list[float]], emission: list[list[float]], symbols: tuple[int, ...]) -> float:
    """Return the log probability of symbols under a chain that moves before each symbol.

    Parameters
    ----------
    start : list[float]
        The distribution of the state before the first symbol.
    transition : list[list[float]]
        The transition probabilities, row the state before and column the state after.
    emission : list[list[float]]
        The probability of each symbol in each state, one row per state.
    symbols : tuple[int, ...]
        The recorded symbols.

    Returns
    -------
    float
        The log of the sum over every sequence of states.
    """
    states = range(len(start))
    initial = [fsum(start[i] * transition[i][j] for i in states) for j in states]
    likelihoods = [[emission[j][symbol] for j in states] for symbol in symbols]
    return log(evidence(initial, transition, likelihoods))


def test_switching_scaled_weights() -> None:
    """Scaled start, transition and emission weights of the three-symbol chain give its log evidence once normalized, and not before."""
    start = [0.4, 0.6, 1.0]
    transition = [[1.8, 0.9, 0.3], [0.1, 0.25, 0.15], [1.0, 1.0, 2.0]]
    emission = [[8.0, 1.0, 1.0], [0.6, 1.2, 0.2], [0.5, 0.2, 0.3]]
    value = symbol_log_evidence(normalized(start), [normalized(row) for row in transition], [normalized(row) for row in emission], (0, 1, 2))
    assert value == pytest.approx(THREE_SYMBOL_LOG_EVIDENCE, abs=1e-12)
    assert abs(symbol_log_evidence(start, transition, emission, (0, 1, 2)) - THREE_SYMBOL_LOG_EVIDENCE) > 1.0


def exact_log_evidence(initial: list[Fraction], transition: list[list[Fraction]], likelihoods: list[list[Fraction]]) -> float:
    """Return the log probability of a recording under a hidden Markov chain from exact rational arithmetic.

    The unnormalized forward vector is carried as fractions, so that no
    product underflows however long the recording, and the log is taken of
    the exact numerator and denominator of the final sum.

    Parameters
    ----------
    initial : list[Fraction]
        The distribution of the state at the first observation.
    transition : list[list[Fraction]]
        The transition probabilities, row the state before and column the state after.
    likelihoods : list[list[Fraction]]
        The likelihood of each observation in each state.

    Returns
    -------
    float
        The log of the sum over every sequence of states.
    """
    states = range(len(initial))
    alpha = [initial[j] * likelihoods[0][j] for j in states]
    for row in likelihoods[1:]:
        alpha = [sum((alpha[i] * transition[i][j] for i in states), Fraction(0)) * row[j] for j in states]
    total = sum(alpha, Fraction(0))
    return log(total.numerator) - log(total.denominator)


def test_long_recording_evidence() -> None:
    """Four hundred rows of likelihoods 0.01 and 0.02 under a persistent two-state chain give the pinned log evidence."""
    nine, one = Fraction(9, 10), Fraction(1, 10)
    row = [Fraction(1, 100), Fraction(2, 100)]
    value = exact_log_evidence([Fraction(1, 2)] * 2, [[nine, one], [one, nine]], [row] * 400)
    assert value == pytest.approx(LONG_RECORDING_LOG_EVIDENCE, abs=1e-9)
    assert value < -1500.0


def test_prior_spread_tolerance() -> None:
    """The four-standard-error band of the prior's mean square excludes a halved, doubled or squared deviation."""
    variance = 1.0 / 64.0
    tolerance = 4.0 * variance * sqrt(2.0 / 400.0)
    assert tolerance == pytest.approx(0.00442, abs=1e-5)
    for wrong in (variance / 4.0, variance * 4.0, variance * variance):
        assert abs(wrong - variance) > 2.0 * tolerance


def stationary_moments(step: float, averaged: int) -> tuple[float, float]:
    """Return the stationary variance of the filter's potential and the standard error of its mean square.

    The disconnected stellate filter with unit gain and rate is
    x'' + 2 x' + x = 2 dW/dt. One Euler-Maruyama step of size h maps (x, u) to
    M (x, u) + (0, 2 sqrt(h) z) with M = [[1, h], [-h, 1 - 2h]].

    Parameters
    ----------
    step : float
        The step size h.
    averaged : int
        The number of steps over which the square of the potential is averaged.

    Returns
    -------
    tuple[float, float]
        The stationary variance of x, and the standard error of the mean of x^2
        over ``averaged`` consecutive stationary steps.
    """
    m = [[1.0, step], [-step, 1.0 - 2.0 * step]]
    noise = 4.0 * step
    # Sigma = M Sigma M^T + Q in the unknowns (s_xx, s_xu, s_uu), with Q = diag(0, noise).
    a, b = m[0]
    c, d = m[1]
    rows = [
        [a * a - 1.0, 2.0 * a * b, b * b, 0.0],
        [a * c, a * d + b * c - 1.0, b * d, 0.0],
        [c * c, 2.0 * c * d, d * d - 1.0, -noise],
    ]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(rows[r][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(3):
            if r != col:
                factor = rows[r][col] / rows[col][col]
                rows[r] = [x - factor * y for x, y in zip(rows[r], rows[col])]
    sxx, sxu, suu = (rows[i][3] / rows[i][i] for i in range(3))
    covariance = [[sxx, sxu], [sxu, suu]]
    power = [[1.0, 0.0], [0.0, 1.0]]
    lagged = []
    for _ in range(averaged):
        lagged.append(power[0][0] * covariance[0][0] + power[0][1] * covariance[1][0])
        power = [[fsum(m[i][k] * power[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    autocovariance = [2.0 * x * x for x in lagged]
    variance = (autocovariance[0] + 2.0 * fsum((1.0 - k / averaged) * autocovariance[k] for k in range(1, averaged))) / averaged
    return sxx, sqrt(variance)


def test_stationary_variance_and_tolerance() -> None:
    """The pinned variance solves the Lyapunov equation, and the tolerance is four standard errors that exclude a 10% noise scale."""
    variance, error = stationary_moments(0.05, 80000)
    assert variance == pytest.approx(STATIONARY_VARIANCE, abs=1e-12)
    assert STATIONARY_TOLERANCE == pytest.approx(4.0 * error, abs=5e-4)
    assert abs(1.21 * variance - STATIONARY_VARIANCE) > STATIONARY_TOLERANCE
