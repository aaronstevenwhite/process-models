---
title: "Accumulator models of choice and latency"
description: "Scores a choice and its latency under the Wiener diffusion model or a race of linear ballistic accumulators."
---

Accumulator models explain a choice and its latency by one process: evidence
accumulates until it reaches a boundary, which determines the response, and the
time of arrival determines the latency. This module scores two such models. In
the diffusion model, one process moves between two boundaries. In the linear
ballistic accumulator, each response has its own process, and the first to reach
its threshold wins.

## Diffusion

In the model of [Ratcliff (1978)](https://doi.org/10.1037/0033-295X.85.2.59),
evidence starts between the boundaries $0$ and $a$ and follows

$$X_0 = w\,a, \qquad \mathrm{d}X_t = v\,\mathrm{d}t + \mathrm{d}B_t,$$

where $v$ is the drift, $0 < w < 1$ the relative starting point, or bias, and $B$
a standard Brownian motion. The decision time is the first $t$ at which $X_t$
reaches $0$ or $a$, and the observed latency adds a nondecision delay.
`wiener_score` returns the log joint density of the boundary and the latency.
The densities for the two boundaries each integrate to the probability of that
response, so that they sum to one over both. The variance of the increments is
fixed at one, which sets the scale of $a$ and $v$. Parameters estimated with
another convention, such as a standard deviation of $0.1$, must be rescaled.

## Linear ballistic accumulation

In the linear ballistic accumulator (LBA) of [Brown and Heathcote
(2008)](https://doi.org/10.1016/j.cogpsych.2007.12.002), an accumulator starts at
a point $k$ drawn uniformly from $[0, A]$ and rises at a constant rate $d$ drawn
from $\mathcal{N}(v, s^2)$, so that it reaches the threshold $b \geq A$ at time

$$T = \frac{b - k}{d} \quad\text{if } d > 0.$$

An accumulator whose rate is not positive never finishes. The noise thus lies
between trials and not within them.

For $t > 0$, let $z_- = ((b - A)/t - v)/s$ and $z_+ = (b/t - v)/s$. With $\phi$
the standard normal density and $\bar\Phi$ its survival function, the density
and cumulative probability of $T$ are (Brown & Heathcote, 2008, §3 and
Appendix A)

$$
\begin{aligned}
f(t) &= \frac{v[\bar\Phi(z_-)-\bar\Phi(z_+)]+s[\phi(z_-)-\phi(z_+)]}{A},\qquad
\\
F(t) &= \frac{st}{A}\left[z_+\bar\Phi(z_+)-z_-\bar\Phi(z_-)
                           +\phi(z_-)-\phi(z_+)\right].
\end{aligned}
$$

When $A = 0$, the starting point is fixed, and the cumulative probability is
$\bar\Phi((b/t - v)/s)$.

The responses form an [independent race](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/chronometry/races.qvr.md). The joint density of a
response and its time is the density of the winner times the survival
probabilities $1 - F_j(t)$ of the others, and a deadline contributes the product
of all of the survival probabilities. As $t$ grows, $F(t)$ approaches
$\bar\Phi(-v/s) < 1$, the probability of a positive rate. With probability
$\prod_j \Phi(-v_j/s_j)$, then, no accumulator ever finishes. A study that
discards trials without a response should divide by the probability that at least
one does.

When $A/(st)$ is small, the differences in the formulas lose precision, since
they subtract nearly equal numbers. The implementation then averages the
fixed-start law over $k$ by three-point [Gauss–Legendre
quadrature](https://en.wikipedia.org/wiki/Gauss%E2%80%93Legendre_quadrature), with
the nodes and weights of the builtin `gauss_legendre`.

`ballistic_score` takes the clocks as a tensor, the nondecision time, and a
race record of [`chronometry.races`](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/chronometry/races.qvr.md).
It folds along the clocks, adding the log density of the winner and the log
survival of every other clock, and it counts down the position of the winner as
it goes. When the cumulative probability is close to one, the score integrates
$\Phi$ directly in log space to retain a small survival probability.
A result is an error, in this order, if the delay is negative or not
finite, if there are no clocks, if the observed time is not positive, if a clock
has invalid parameters, or if the winner is not one of the clocks. A response no
later than the delay has density zero, and its score is $-\infty$.

```qvr
import chronometry as C
import chronometry.races as R
import observation as O
import std.data as D
import std.math as M

export family Boundary : Type
    constructor Lower : Boundary
    constructor Upper : Boundary

export record Diffusion {boundary : Real, delay : Real, bias : Real, drift : Real}

export define wiener_score(p : Diffusion, side : Boundary, time : Real) : D.Result[O.Problem, Real] !{} =
    let boundary <- C.positive(p.boundary)
    let delay <- M.finite(p.delay)
    let drift <- M.finite(p.drift)
    if boundary && delay && drift && p.delay >= 0.0 && p.bias > 0.0 && p.bias < 1.0 then
        let elapsed <- M.finite(time)
        if elapsed && time > p.delay then
            let law = Wiener(boundary=p.boundary, ndt=p.delay, bias=p.bias, drift=p.drift)
            case side
                Lower =>
                    return D.Ok(weight_value(log_prob(law, -time)))
                Upper =>
                    return D.Ok(weight_value(log_prob(law, time)))
        else
            return D.Err(O.InvalidObservation)
    else
        return D.Err(O.InvalidParameters)

export record Ballistic {threshold : Real, start_range : Real, drift : Real, drift_sd : Real}
export record Passage {density : Real, cumulative : Real}

define ballistic_valid(p : Ballistic) : Bool !{} =
    let threshold <- C.positive(p.threshold)
    let spread <- C.positive(p.drift_sd)
    let drift <- M.finite(p.drift)
    return threshold && spread && drift && p.start_range >= 0.0 && p.start_range <= p.threshold

define normal_tail(z : Real) : Real !{} =
    return 0.5 * erfc(z * 0.7071067811865476)

define normal_density(z : Real) : Real !{} =
    return 0.3989422804014327 * exp(-0.5 * z * z)

define fixed_start(margin : Real, drift : Real, scale : Real, elapsed : Real) : Passage !{} =
    let rate = margin / elapsed
    let z = (rate - drift) / scale
    let cumulative <- normal_tail(z)
    let probability <- normal_density(z)
    if probability == 0.0 then
        return {density = 0.0, cumulative = cumulative}
    else
        return {density = probability * (rate / elapsed) / scale, cumulative = cumulative}

define narrow_start(p : Ballistic, elapsed : Real) : Passage !{} =
    let rule = gauss_legendre(size=3)
    let margins = p.threshold - p.start_range + 0.5 * (1.0 + rule.nodes) * p.start_range
    let passages <- traverse(margins, margin -> fixed_start(margin, p.drift, p.drift_sd, elapsed))
    let densities = map(passages, passage -> passage.density)
    let cumulative = map(passages, passage -> passage.cumulative)
    return {density = 0.5 * sum(rule.weights * densities), cumulative = 0.5 * sum(rule.weights * cumulative)}

define at_passage(p : Ballistic, elapsed : Real) : Passage !{} =
    if elapsed <= 0.0 then
        return {density = 0.0, cumulative = 0.0}
    else
        let finite <- M.finite(elapsed)
        if not finite then
            let eventual <- normal_tail(-p.drift / p.drift_sd)
            return {density = 0.0, cumulative = eventual}
        else
            let upper = (p.threshold / elapsed - p.drift) / p.drift_sd
            if p.start_range == 0.0 then
                fixed_start(p.threshold, p.drift, p.drift_sd, elapsed)
            else
                let lower = ((p.threshold - p.start_range) / elapsed - p.drift) / p.drift_sd
                let earlier <- normal_tail(lower)
                let later <- normal_tail(upper)
                if earlier == 0.0 || later == 1.0 then
                    return {density = 0.0, cumulative = later}
                else
                    let width = (p.start_range / elapsed) / p.drift_sd
                    if width < 1e-3 then
                        narrow_start(p, elapsed)
                    else
                        let lower_density <- normal_density(lower)
                        let upper_density <- normal_density(upper)
                        let delta = lower_density - upper_density
                        let diff = earlier - later
                        let cumulative = later + (delta - lower * diff) / width
                        let density = (p.drift * diff + p.drift_sd * delta) / p.start_range
                        return {density = max(0.0, density), cumulative = min(1.0, max(0.0, cumulative))}

export define ballistic_passage(p : Ballistic, elapsed : Real) : D.Result[O.Problem, Passage] !{} =
    let valid <- ballistic_valid(p)
    if not valid then
        return D.Err(O.InvalidParameters)
    else
        if elapsed >= 0.0 then
            let evaluated <- at_passage(p, elapsed)
            return D.Ok(evaluated)
        else
            return D.Err(O.InvalidObservation)

#! For x >= 5, write the integral of Phi up to -x as phi(x) * r / (x + r),
#! where r is the continued fraction 1/(x + 2/(x + 3/(x + ...))).
define log_integral_scale(x : Real) : Real !{} =
    let levels = for i : Fin 32. 32.0 - real(i)
    let r = fold(levels, 0.0, tail -> level -> level / (x + tail))
    return log(r) - log(x + r)

define log_integrated_cdf(z : Real) : Real !{} =
    if z <= -5.0 then
        let scale <- log_integral_scale(-z)
        return (-0.5 * z) * z - 0.9189385332046727 + scale
    else
        let density <- normal_density(z)
        let cdf <- normal_tail(-z)
        return log(density + z * cdf)

define log_start_survival(upper : Real, width : Real) : Real !{} =
    if width * (1.0 + abs(upper)) < 1e-3 then
        let rule = gauss_legendre(size=3)
        let nodes = upper - 0.5 * (1.0 - rule.nodes) * width
        let terms = map(nodes, z -> log_ndtr(z)) + log(0.5 * rule.weights)
        return fold(terms, log(0.0), acc -> term -> log_add(acc, term))
    else
        if upper <= -5.0 then
            let x = -upper
            let high_scale <- log_integral_scale(x)
            let low_scale <- log_integral_scale(x + width)
            let log_ratio = low_scale - high_scale - width * (x + 0.5 * width)
            return (-0.5 * x) * x - 0.9189385332046727 + high_scale + log1mexp(log_ratio) - log(width)
        else
            let high <- log_integrated_cdf(upper)
            let low <- log_integrated_cdf(upper - width)
            return high + log1mexp(low - high) - log(width)

define standardized_margin(margin : Real, elapsed : Real, drift : Real, scale : Real) : Real !{} =
    let rate = margin / elapsed
    let rate_finite <- M.finite(rate)
    if rate_finite then
        let centered = rate - drift
        let centered_finite <- M.finite(centered)
        if centered_finite then
            return centered / scale
        else
            return rate / scale - drift / scale
    else
        let shift = elapsed * drift
        let spread = elapsed * scale
        let centered = margin - shift
        let centered_finite <- M.finite(centered)
        if centered_finite then
            return centered / spread
        else
            return margin / spread - shift / spread

#! With a positive infinite standardized upper bound, the width of the
#! normal transition is below resolution on the scale of start positions.
define log_uniform_survival(p : Ballistic, elapsed : Real) : Real !{} =
    if p.drift <= 0.0 then
        return 0.0
    else
        let rate = p.threshold / elapsed
        let finite <- M.finite(rate)
        if finite then
            return min(0.0, log(rate - p.drift) + log(elapsed) - log(p.start_range))
        else
            return min(0.0, log(p.threshold - elapsed * p.drift) - log(p.start_range))

define log_survival(p : Ballistic, elapsed : Real) : Real !{} =
    if elapsed <= 0.0 then
        return 0.0
    else
        let finite <- M.finite(elapsed)
        if not finite then
            return log_ndtr(-p.drift / p.drift_sd)
        else
            let upper <- standardized_margin(p.threshold, elapsed, p.drift, p.drift_sd)
            if p.start_range == 0.0 then
                return log_ndtr(upper)
            else
                let upper_finite <- M.finite(upper)
                if not upper_finite then
                    if upper < 0.0 then
                        return upper
                    else
                        log_uniform_survival(p, elapsed)
                else
                    let width <- standardized_margin(p.start_range, elapsed, 0.0, p.drift_sd)
                    let width_finite <- M.finite(width)
                    if not width_finite then
                        let high <- log_integrated_cdf(upper)
                        return high - log(p.start_range) + log(elapsed) + log(p.drift_sd)
                    else
                        let rate_finite <- M.finite(p.threshold / elapsed)
                        if rate_finite then
                            let passage <- at_passage(p, elapsed)
                            if passage.cumulative <= 0.5 then
                                return log1p(-passage.cumulative)
                            else
                                log_start_survival(upper, width)
                        else
                            if upper - width > 8.0 then
                                return log_ndtr(upper - width)
                            else
                                log_start_survival(upper, width)

record Race {remaining : Int, valid : Bool, total : Real}

define add_clock(race : Race, clock : Ballistic, elapsed : Real) : Race !{} =
    if not race.valid then
        return race
    else
        let valid <- ballistic_valid(clock)
        if not valid then
            return {remaining = race.remaining, valid = false, total = race.total}
        else
            if race.remaining == 0 then
                let passage <- at_passage(clock, elapsed)
                return {remaining = -1, valid = true, total = race.total + log(passage.density)}
            else
                let survival <- log_survival(clock, elapsed)
                return {remaining = race.remaining - 1, valid = true, total = race.total + survival}

define race_score[Clock : Nat](clocks : Ballistic[Fin Clock], elapsed : Real, winner : Int) : D.Result[O.Problem, Real] !{} =
    let start : Race = {remaining = winner, valid = true, total = 0.0}
    let race <- fold(clocks, start, state -> clock -> add_clock(state, clock, elapsed))
    if not race.valid then
        return D.Err(O.InvalidParameters)
    else
        if race.remaining >= 0 then
            return D.Err(O.InvalidObservation)
        else
            return D.Ok(race.total)

export define ballistic_score[Clock : Nat](clocks : Ballistic[Fin Clock], delay : Real, seen : R.Record) : D.Result[O.Problem, Real] !{} =
    let valid_delay <- M.finite(delay)
    if valid_delay && delay >= 0.0 then
        if length(clocks) == 0 then
            return D.Err(O.NoAlternatives)
        else
            case seen
                R.Finish(winner, time) =>
                    let valid <- C.positive(time)
                    if valid && winner >= 0 then
                        race_score[Clock](clocks, time - delay, winner)
                    else
                        return D.Err(O.InvalidObservation)
                R.Deadline(time) =>
                    let valid <- C.positive(time)
                    if valid then
                        race_score[Clock](clocks, time - delay, -1)
                    else
                        return D.Err(O.InvalidObservation)
    else
        return D.Err(O.InvalidParameters)
```

## Examples

With $b = 1$, $A = 0.5$, $v = 1$, and $s = 1$, the density at $t = 0.5$ is
$0.99663$ and the cumulative probability is $0.31563$. In a race between two such
accumulators with a nondecision time of $0.25$, the joint density of either
response at $0.75$ is the first number times one minus the second, and the
probability that neither has finished by a deadline of $0.75$ is the square of one
minus the second. The remaining tests check that an unbiased diffusion without
drift reaches its two boundaries with equal density and that $F(t)$ approaches
$\bar\Phi(-1) \approx 0.8413$ at long times.

```qvr
define ballot_fixture() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let clocks = [clock, clock]
    let passage <- ballistic_passage(clock, 0.5)
    let won <- ballistic_score[2](clocks, 0.25, R.Finish(1, 0.75))
    let deadline <- ballistic_score[2](clocks, 0.25, R.Deadline(0.75))
    case (passage, won, deadline)
        (D.Ok(value), D.Ok(log_winner), D.Ok(log_survival)) =>
            let survival = 1.0 - 0.31562680981374647
            let marginals = abs(value.density - 0.9966326039016646) < 1e-12 && abs(value.cumulative - 0.31562680981374647) < 1e-12
            let scores = abs(exp(log_winner) - 0.9966326039016646 * survival) < 1e-12 && abs(exp(log_survival) - survival * survival) < 1e-12
            return marginals && scores
        _ =>
            return false

define symmetric_wiener() : Bool !{} =
    let params : Diffusion = {boundary = 1.0, delay = 0.2, bias = 0.5, drift = 0.0}
    let left <- wiener_score(params, Lower, 0.6)
    let right <- wiener_score(params, Upper, 0.6)
    case (left, right)
        (D.Ok(a), D.Ok(b)) =>
            let finite <- M.finite(a)
            return finite && a == b
        _ =>
            return false

test "ballistic passage reproduces the independent marginal and race scores" [numbers=float64] =
    expect ballot_fixture()

test "centered zero-drift diffusion has equal density at either boundary" [numbers=float64] =
    expect symmetric_wiener()

define long_horizon() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let forever <- M.inf()
    let late <- ballistic_passage(clock, 1e18)
    let eventual <- ballistic_passage(clock, forever)
    case (late, eventual)
        (D.Ok(a), D.Ok(b)) =>
            return abs(a.cumulative - b.cumulative) < 1e-12 && abs(a.cumulative - 0.8413447460685429) < 1e-12 && a.density > 0.0 && b.density == 0.0
        _ =>
            return false

test "a very long finite horizon approaches the probability of positive drift" [numbers=float64] =
    expect long_horizon()
```

The fold over the clocks reports problems in the stated order. A race without clocks has no alternatives. A winner beyond the last clock is an invalid observation, unless one of the clocks has invalid parameters. A response at the delay itself is possible as an observation but has density zero.

```qvr
define problem_of(result : D.Result[O.Problem, Real]) : Int !{} =
    case result
        D.Ok(_) =>
            return 0
        D.Err(O.NoAlternatives) =>
            return 1
        D.Err(O.InvalidObservation) =>
            return 2
        D.Err(O.InvalidParameters) =>
            return 3

define race_problems() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let broken : Ballistic = {threshold = 0.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let none : Ballistic[Fin 0] = for i : Fin 0. clock
    let empty <- ballistic_score[0](none, 0.25, R.Finish(0, 0.75))
    let beyond <- ballistic_score[2]([clock, clock], 0.25, R.Finish(2, 0.75))
    let invalid <- ballistic_score[2]([clock, broken], 0.25, R.Finish(2, 0.75))
    let negative <- ballistic_score[1]([clock], -0.1, R.Finish(0, 0.75))
    let early <- ballistic_score[1]([clock], 0.25, R.Finish(0, 0.25))
    let a <- problem_of(empty)
    let b <- problem_of(beyond)
    let c <- problem_of(invalid)
    let d <- problem_of(negative)
    case early
        D.Ok(score) =>
            return a == 1 && b == 2 && c == 3 && d == 3 && exp(score) == 0.0
        D.Err(_) =>
            return false

test "the race reports missing clocks, invalid parameters and an absent winner in order" [numbers=float64] =
    expect race_problems()
```

When the range of starting points is zero, the law is that of a fixed start. When it is very small but positive, the quadrature gives the same law to within the precision of the test.

```qvr
define narrow_limit() : Bool !{} =
    let fixed : Ballistic = {threshold = 1.0, start_range = 0.0, drift = 1.0, drift_sd = 1.0}
    let narrow : Ballistic = {threshold = 1.0, start_range = 1e-9, drift = 1.0, drift_sd = 1.0}
    let a <- ballistic_passage(fixed, 0.5)
    let b <- ballistic_passage(narrow, 0.5)
    case (a, b)
        (D.Ok(x), D.Ok(y)) =>
            return abs(x.density - y.density) < 1e-8 && abs(x.cumulative - y.cumulative) < 1e-8
        _ =>
            return false

test "a vanishing range of starting points approaches the fixed-start law" [numbers=float64] =
    expect narrow_limit()
```

The deadline can have a positive probability even when the joint probability
is too small to express in float64. The race returns its finite log score.

```qvr
define small_survival() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 3.0, drift_sd = 0.3}
    let clocks = for i : Fin 400. clock
    let deadline <- ballistic_score[400](clocks, 0.25, R.Deadline(2.75))
    case deadline
        D.Ok(score) =>
            return abs(score + 16971.34927187623) < 1e-8
        _ =>
            return false

test "a rare deadline retains a finite log survival for 400 clocks" [numbers=float64] =
    expect small_survival()
```

For a fixed or nearly fixed starting point, the race keeps the log survival
finite even when the survival of one clock rounds to zero.

```qvr
define far_tail() : Bool !{} =
    let fixed : Ballistic = {threshold = 1.0, start_range = 0.0, drift = 41.0, drift_sd = 1.0}
    let narrow : Ballistic = {threshold = 1.0, start_range = 1e-8, drift = 41.0, drift_sd = 1.0}
    let a <- ballistic_score[1]([fixed], 0.0, R.Deadline(1.0))
    let b <- ballistic_score[1]([narrow], 0.0, R.Deadline(1.0))
    case (a, b)
        (D.Ok(x), D.Ok(y)) =>
            return abs(x + 804.6084420137538) < 1e-10 && y < x && x - y < 3e-7
        _ =>
            return false

test "fixed and narrow starts retain the log of an underflowing normal tail" [numbers=float64] =
    expect far_tail()
```

Finite clock parameters can give standardized thresholds beyond the floating
point range. When they do, the race computes the probability of the deadline
from the limiting normal tail or the fraction of starting positions below
threshold.

```qvr
define overflowed_standardization() : Bool !{} =
    let below : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1e100, drift_sd = 1e-220}
    let straddle : Ballistic = {threshold = 1.0, start_range = 1.0, drift = 0.5, drift_sd = 1e-310}
    let at_upper : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1e-310}
    let finite_z : Ballistic = {threshold = 1e308, start_range = 0.0, drift = 1e308, drift_sd = 1e308}
    let a <- ballistic_score[1]([below], 0.0, R.Deadline(1.0))
    let b <- ballistic_score[1]([straddle], 0.0, R.Deadline(1.0))
    let c <- ballistic_score[1]([at_upper], 0.0, R.Deadline(1.0))
    let d <- ballistic_score[1]([finite_z], 0.0, R.Deadline(0.5))
    let infinity <- M.inf()
    case (a, b, c, d)
        (D.Ok(x), D.Ok(y), D.Ok(z), D.Ok(w)) =>
            let endpoint = log(1e-310) - log(0.5) - 0.9189385332046727
            return x == -infinity && abs(y - log(0.5)) < 1e-12 && abs(z - endpoint) < 1e-10 && abs(w + 0.1727537790234499) < 1e-12
        _ =>
            return false

test "finite clock parameters with overflowed standardized bounds retain their limiting survival" [numbers=float64] =
    expect overflowed_standardization()
```

## References

- Brown, S. D., & Heathcote, A. (2008). The simplest complete model of choice response time: Linear ballistic accumulation. *Cognitive Psychology*, 57(3), 153–178. [doi:10.1016/j.cogpsych.2007.12.002](https://doi.org/10.1016/j.cogpsych.2007.12.002)
- Ratcliff, R. (1978). A theory of memory retrieval. *Psychological Review*, 85(2), 59–108. [doi:10.1037/0033-295X.85.2.59](https://doi.org/10.1037/0033-295X.85.2.59)
