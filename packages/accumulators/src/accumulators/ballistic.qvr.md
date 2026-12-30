---
title: "Linear ballistic accumulation"
description: "The finishing time of one linear ballistic accumulator: its passage law, its declared distribution, and its latency law."
---

A race of accumulators is scored from the law of the time at which each accumulator finishes, through its density for the winner and its survival function for every other accumulator. This module gives that law for one linear ballistic accumulator, or clock, in three forms: a validated passage law, `ballistic_passage`, which returns the density and cumulative probability of the finishing time; a declared distribution, `BallisticFinish`, which a program can observe, censor, or sample; and a latency law, `BallisticClock`. [`accumulators.race`](race.qvr.md) builds the race from them.

Three properties of the law complicate its evaluation: (i) it is defective, since an accumulator whose rate is not positive never finishes; (ii) its closed forms subtract nearly equal numbers when the range of starting points is narrow; and (iii) a survival probability can round to zero while its logarithm is finite. The section on numerical evaluation treats the second and the third.

## The passage law

In the linear ballistic accumulator (LBA) of [Brown and Heathcote (2008, pp. 158–159)](https://doi.org/10.1016/j.cogpsych.2007.12.002), an accumulator starts at a point $k$ drawn uniformly from $[0, A]$ and rises at a constant rate $d$ drawn from $\mathcal{N}(v, s^2)$, so that it reaches the threshold $b \geq A$ at time

$$T = \frac{b - k}{d} \quad\text{if } d > 0.$$

An accumulator whose rate is not positive never finishes. The noise thus lies between trials and not within them. Since $T$ is a ratio, multiplying $b$, $A$, $v$, and $s$ by a common positive constant leaves its law unchanged, and a client that estimates these parameters must fix one of them to set the scale.

For $t > 0$, let $z_- = ((b - A)/t - v)/s$ and $z_+ = (b/t - v)/s$. With $\phi$ the standard normal density and $\bar\Phi$ its survival function, the density and cumulative probability of $T$ are

$$
\begin{aligned}
f(t) &= \frac{v[\bar\Phi(z_-)-\bar\Phi(z_+)]+s[\phi(z_-)-\phi(z_+)]}{A},\qquad
\\
F(t) &= \frac{st}{A}\left[z_+\bar\Phi(z_+)-z_-\bar\Phi(z_-)
                           +\phi(z_-)-\phi(z_+)\right].
\end{aligned}
$$

These are Eqs. 2 and 1 of [Brown and Heathcote (2008, p. 159)](https://doi.org/10.1016/j.cogpsych.2007.12.002), which their Appendix A derives, rewritten with $\bar\Phi$ in place of the normal distribution function. When $A = 0$, a case that the source does not treat separately, the starting point is fixed, the cumulative probability is $\bar\Phi(z_+)$, and the density is $\phi(z_+)\,b/(st^2)$.

A `Ballistic` record has the fields `threshold` for $b$, `start_range` for $A$, `drift` for the mean rate $v$, and `drift_sd` for the rate standard deviation $s$. Brown and Heathcote give all accumulators a common $s$ ([2008, p. 158](https://doi.org/10.1016/j.cogpsych.2007.12.002)), whereas each `Ballistic` has its own. `ballistic_passage(p, elapsed)` returns a `Passage` whose `density` is $f$ and whose `cumulative` is $F$ at the decision time `elapsed`, that is, at a time from which any delay has already been subtracted.

`ballistic_passage` returns `D.Err(O.InvalidParameters)` unless $b$ and $s$ are positive and finite, $v$ is finite, and $0 \leq A \leq b$. It otherwise returns `D.Err(O.InvalidObservation)` when `elapsed` is negative or not a number. At `elapsed` equal to zero it returns zero in both fields without evaluating the law, and at positive infinity the density is zero and the cumulative probability is its limit, the probability $\Phi(v/s)$ of a positive rate.

The private definitions beneath `ballistic_passage` do not branch on the time. Each computes every case of the law at a time where all of them can be evaluated and selects the case that applies, and so the law can be evaluated at a whole plate of times at once. When $A/(st)$ is small they average the fixed-start law by quadrature, for the reason that the section on numerical evaluation gives.

```qvr
import chronometry as C
import chronometry.events as E
import observation as O
import std.data as D
import std.math as M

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
    return {density = select(probability == 0.0, 0.0, probability * (rate / elapsed) / scale), cumulative = cumulative}

define narrow_start(p : Ballistic, elapsed : Real) : Passage !{} =
    let rule = gauss_legendre(size=3)
    let margins = p.threshold - p.start_range + 0.5 * (1.0 + rule.nodes) * p.start_range
    let passages <- traverse(margins, margin -> fixed_start(margin, p.drift, p.drift_sd, elapsed))
    let densities = map(passages, passage -> passage.density)
    let cumulative = map(passages, passage -> passage.cumulative)
    return {density = 0.5 * sum(rule.weights * densities), cumulative = 0.5 * sum(rule.weights * cumulative)}

#! A positive finite time at which every case below can be evaluated, so
#! that each case is computed and the one that applies is selected. This
#! lets the law be evaluated at a whole plate of times at once.
define clock_time(elapsed : Real) : Real !{} =
    let finite <- M.finite(elapsed)
    return select(elapsed > 0.0, select(finite, elapsed, 1.0), 1.0)

define ranged_start(p : Ballistic, elapsed : Real) : Passage !{} =
    let upper = (p.threshold / elapsed - p.drift) / p.drift_sd
    let lower = ((p.threshold - p.start_range) / elapsed - p.drift) / p.drift_sd
    let earlier <- normal_tail(lower)
    let later <- normal_tail(upper)
    let width = (p.start_range / elapsed) / p.drift_sd
    let narrow <- narrow_start(p, elapsed)
    let lower_density <- normal_density(lower)
    let upper_density <- normal_density(upper)
    let delta = lower_density - upper_density
    let diff = earlier - later
    let span = select(width < 1e-3, 1.0, width)
    let range = select(p.start_range == 0.0, 1.0, p.start_range)
    let closed_cumulative = min(1.0, max(0.0, later + (delta - lower * diff) / span))
    let closed_density = max(0.0, (p.drift * diff + p.drift_sd * delta) / range)
    let flat = real(earlier == 0.0) + real(later == 1.0) > 0.0
    let density = select(flat, 0.0, select(width < 1e-3, narrow.density, closed_density))
    let cumulative = select(flat, later, select(width < 1e-3, narrow.cumulative, closed_cumulative))
    return {density = density, cumulative = cumulative}

define at_passage(p : Ballistic, elapsed : Real) : Passage !{} =
    let finite <- M.finite(elapsed)
    let clock <- clock_time(elapsed)
    let eventual <- normal_tail(-p.drift / p.drift_sd)
    let fixed <- fixed_start(p.threshold, p.drift, p.drift_sd, clock)
    let ranged <- ranged_start(p, clock)
    let density = select(p.start_range == 0.0, fixed.density, ranged.density)
    let cumulative = select(p.start_range == 0.0, fixed.cumulative, ranged.cumulative)
    let timed_density = select(finite, density, 0.0)
    let timed_cumulative = select(finite, cumulative, eventual)
    return {density = select(elapsed <= 0.0, 0.0, timed_density), cumulative = select(elapsed <= 0.0, 0.0, timed_cumulative)}

export define ballistic_passage(p : Ballistic, elapsed : Real) : D.Result[O.Problem, Passage] !{} =
    let valid <- ballistic_valid(p)
    if not valid then
        return D.Err(O.InvalidParameters)
    else
        if elapsed > 0.0 then
            let evaluated <- at_passage(p, elapsed)
            return D.Ok(evaluated)
        else
            if elapsed == 0.0 then
                return D.Ok({density = 0.0, cumulative = 0.0})
            else
                return D.Err(O.InvalidObservation)
```

`BallisticFinish(threshold, start_range, drift, drift_sd)` declares the law of $T$ as a [distribution](https://quivers.dev/reference/qvr/declared-distributions/), so that a program can observe a finishing time, censor it, or sample it. It is a law on $(0, +\infty]$. Its density $f$ integrates to $\Phi(v/s)$, the probability of a positive rate, and the remaining mass $\Phi(-v/s)$ is an atom at $+\infty$, which `sample` returns when the rate that it draws is not positive and which `log_ccdf` counts at every finite time.

The declaration gives its support as `extended_positive`, under which `log_prob` at $+\infty$ returns the log of that atom, and `check_declared_family` thus compares the integral of $f$ plus the atom with one. The tests in the Examples section check both terms at $v/s = 1$. The distribution does not validate its parameters.

`BallisticClock` presents the same law as a `LatencyLaw` of [`chronometry`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/chronometry/src/chronometry.qvr.md). Its `Params` is `Ballistic`, its `law` is `BallisticFinish` at those parameters, and its `valid` imposes the conditions on parameters that `ballistic_passage` imposes. The `Recorded` functor of `chronometry` gives any `LatencyLaw` the recording that [`chronometry.events`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/chronometry/src/chronometry/events.qvr.md) scores, and a client that scores exact or censored latencies in this way can thus take one ballistic accumulator as its clock.

```qvr

#! The finishing time of one accumulator, a law on the extended half line
#! (0, +inf]. Its density integrates to Phi(v/s), the probability of a
#! positive rate, and the remaining mass Phi(-v/s) is an atom at +inf, which
#! `sample` returns and `log_ccdf` counts at every finite time.
#! At infinity, log_prob returns the log of the remaining mass.
export distribution BallisticFinish(threshold : Real, start_range : Real, drift : Real, drift_sd : Real) [support=extended_positive] : Real
    define log_density(elapsed : Real) : Real !{} =
        let p : Ballistic = {threshold = threshold, start_range = start_range, drift = drift, drift_sd = drift_sd}
        let passage <- at_passage(p, elapsed)
        return log(passage.density)
    define log_cdf(elapsed : Real) : Real !{} =
        let p : Ballistic = {threshold = threshold, start_range = start_range, drift = drift, drift_sd = drift_sd}
        let passage <- at_passage(p, elapsed)
        return log(passage.cumulative)
    define log_ccdf(elapsed : Real) : Real !{} =
        let p : Ballistic = {threshold = threshold, start_range = start_range, drift = drift, drift_sd = drift_sd}
        log_survival(p, elapsed)
    define sample() : Real !{random} =
        let start <- perform random.sample[Real](site("start"), Uniform(low=0.0, high=1.0))
        let rate <- perform random.sample[Real](site("rate"), Normal(loc=drift, scale=drift_sd))
        finish_time(threshold, start_range, start, rate)

export module BallisticClock : C.LatencyLaw
    export family Params : Type = Ballistic
    export define law(p : Params) : Sampleable[Real] !{} =
        return BallisticFinish(threshold=p.threshold, start_range=p.start_range, drift=p.drift, drift_sd=p.drift_sd)
    export define valid(p : Params) : Bool !{} =
        ballistic_valid(p)
```

`finish_time` is the time at which an accumulator with a given starting point and rate reaches its threshold, and it is $+\infty$ when the rate is not positive. `BallisticFinish.sample` returns it for the starting point and the rate that it draws, and `finish_times` applies it to every clock of a tensor.

```qvr
#! The time at which an accumulator that starts at `start_range * start`
#! and rises at `rate` reaches `threshold`; never if the rate is not
#! positive. `BallisticFinish.sample` uses it, and the generative race
#! reaches it through that sampler.
define finish_time(threshold : Real, start_range : Real, start : Real, rate : Real) : Real !{} =
    let never <- M.inf()
    let positive = rate > 0.0
    return select(positive, (threshold - start_range * start) / select(positive, rate, 1.0), never)

define finish_times[Clock : Nat](
    thresholds : Real[Fin Clock], start_ranges : Real[Fin Clock], start : Real[Fin Clock], rates : Real[Fin Clock],
) : Real[Fin Clock] !{} =
    traverse(for k : Fin Clock. int(k), k -> finish_time(thresholds[k], start_ranges[k], start[k], rates[k]))
```

### Numerical evaluation

When $A/(st)$ is small, the differences in the closed forms lose precision, since they subtract nearly equal numbers. Below $A/(st) = 10^{-3}$, `ballistic_passage` thus averages the fixed-start law over $k$ by three-point [Gauss–Legendre quadrature](https://en.wikipedia.org/wiki/Gauss%E2%80%93Legendre_quadrature), with the nodes and weights of the builtin `gauss_legendre`. The quadrature approximates the average, and the tests of the narrow range below bound the error of the three-point rule at the parameters that they use.

The log survival of a clock, which `log_ccdf` returns and the score of [`accumulators.race`](race.qvr.md) adds over the clocks that have not finished, is $\log(1 - F)$ when $F \leq 0.5$. Above that, subtracting from one would round a small survival probability to zero, and so `log_survival` integrates $\Phi$ directly. The survival probability is the mean of $\Phi$ over $[z_-, z_+]$, which is $(G(z_+) - G(z_-))/(z_+ - z_-)$ for the antiderivative $G(z) = z\,\Phi(z) + \phi(z)$, and `log_survival` computes the logarithm of this difference without leaving log space. For $z \leq -5$ it evaluates $G$ from the continued fraction for the [Mills ratio](https://en.wikipedia.org/wiki/Mills_ratio) $\bar\Phi(x)/\phi(x) = 1/(x + 1/(x + 2/(x + \cdots)))$, truncated at 32 levels.

Finite parameters can also give a standardized threshold $z_+$, or a standardized range $z_+ - z_-$, beyond the floating point range. `log_survival` then uses the limit that applies, and a test of `accumulators.race` takes one clock for each of the four.

If $b/t$ overflows but $z_+$ is finite, `log_survival` rearranges the division and uses the normal tail. If $z_+$ is negative and infinite, the log survival is $-\infty$. If $z_+$ is positive and infinite, the survival probability is the fraction of starting points from which a clock that rises at the mean rate $v$ is still below threshold at the decision time. If only the range is infinite, the mean of $\Phi$ reduces to $G(z_+)\,st/A$.

```qvr
#! For x >= 5, write the integral of Phi up to -x as phi(x) * r / (x + r),
#! where r is the continued fraction 1/(x + 2/(x + 3/(x + ...))).
define log_integral_scale(x : Real) : Real !{} =
    let levels = for i : Fin 32. 32.0 - real(int(i))
    let r = fold(levels, 0.0, tail -> level -> level / (x + tail))
    return log(r) - log(x + r)

define log_integrated_cdf(z : Real) : Real !{} =
    let tail = z <= -5.0
    let scale <- log_integral_scale(select(tail, -z, 5.0))
    let density <- normal_density(z)
    let cdf <- normal_tail(-z)
    return select(tail, (-0.5 * z) * z - 0.9189385332046727 + scale, log(select(tail, 1.0, density + z * cdf)))

#! A value at which an unselected case can be evaluated: NaN, which no
#! selected case receives, is replaced by zero where `used` is false.
define defined(value : Real, used : Bool) : Real !{} =
    return select(used, value, select(value == value, value, 0.0))

#! `used` says whether the caller selects the result. Where it does not, the
#! arguments of `log1mexp` are replaced by -1.
define log_start_survival(upper : Real, width : Real, used : Bool) : Real !{} =
    let rule = gauss_legendre(size=3)
    let nodes = upper - 0.5 * (1.0 - rule.nodes) * width
    let small = width * (1.0 + abs(upper)) < 1e-3
    let narrow_used = real(used) * real(small) > 0.0
    let points = select(narrow_used, nodes, select(nodes == nodes, nodes, 0.0))
    let narrow = logsumexp(log_ndtr(points) + log(0.5 * rule.weights))
    let far = upper <= -5.0
    let distant_used = real(used) * real(not small) * real(far) > 0.0
    let near_used = real(used) * real(not small) * real(not far) > 0.0
    let span = select(width > 0.0, width, 1.0)
    let x = select(far, -upper, 5.0)
    let high_scale <- log_integral_scale(x)
    let low_scale <- log_integral_scale(x + span)
    let log_ratio = low_scale - high_scale - span * (x + 0.5 * span)
    let distant = (-0.5 * x) * x - 0.9189385332046727 + high_scale + log1mexp(select(distant_used, log_ratio, -1.0)) - log(span)
    let high <- log_integrated_cdf(upper)
    let low <- log_integrated_cdf(upper - width)
    let near = high + log1mexp(select(near_used, low - high, -1.0)) - log(span)
    return select(small, narrow, select(far, distant, near))

define standardized_margin(margin : Real, elapsed : Real, drift : Real, scale : Real) : Real !{} =
    let rate = margin / elapsed
    let rate_finite <- M.finite(rate)
    let centered_rate = rate - drift
    let centered_rate_finite <- M.finite(centered_rate)
    let shift = elapsed * drift
    let spread = select(rate_finite, 1.0, elapsed * scale)
    let centered = margin - shift
    let centered_finite <- M.finite(centered)
    let by_rate = select(centered_rate_finite, centered_rate / scale, rate / scale - drift / scale)
    let by_time = select(centered_finite, centered / spread, margin / spread - shift / spread)
    return select(rate_finite, by_rate, by_time)

#! With a positive infinite standardized upper bound, the width of the
#! normal transition is below resolution on the scale of start positions.
#! Where that bound is finite the result is not used, and the arguments of
#! the logarithms are replaced by one.
define log_uniform_survival(p : Ballistic, elapsed : Real) : Real !{} =
    let rate = p.threshold / elapsed
    let finite <- M.finite(rate)
    let excess = rate - p.drift
    let remaining = p.threshold - elapsed * p.drift
    let by_rate = min(0.0, log(select(excess > 0.0, excess, 1.0)) + log(elapsed) - log(p.start_range))
    let by_time = min(0.0, log(select(remaining > 0.0, remaining, 1.0)) - log(p.start_range))
    return select(p.drift <= 0.0, 0.0, select(finite, by_rate, by_time))

#! Every case is computed at a usable time and the one that applies is
#! selected, as in `at_passage`.
define log_survival(p : Ballistic, elapsed : Real) : Real !{} =
    let finite <- M.finite(elapsed)
    let clock <- clock_time(elapsed)
    let eventual = log_ndtr(-p.drift / p.drift_sd)
    let upper <- standardized_margin(p.threshold, clock, p.drift, p.drift_sd)
    let upper_finite <- M.finite(upper)
    let uniform <- log_uniform_survival(p, clock)
    let width <- standardized_margin(p.start_range, clock, 0.0, p.drift_sd)
    let width_finite <- M.finite(width)
    let high <- log_integrated_cdf(upper)
    let wide = high - log(p.start_range) + log(clock) + log(p.drift_sd)
    let rate_finite <- M.finite(p.threshold / clock)
    let passage <- at_passage(p, clock)
    let integrating = select(rate_finite, real(passage.cumulative > 0.5), real(upper - width <= 8.0))
    let used = real(elapsed > 0.0) * real(finite) * real(p.start_range != 0.0) * real(upper_finite) * real(width_finite) * integrating > 0.0
    let integrated <- log_start_survival(upper, width, used)
    let complement = log1p(select(passage.cumulative <= 0.5, -passage.cumulative, 0.0))
    let by_complement = select(passage.cumulative <= 0.5, complement, integrated)
    let tail_used = real(elapsed > 0.0) * real(finite) * real(p.start_range != 0.0) * real(upper_finite) * real(width_finite) * real(not rate_finite) * real(upper - width > 8.0) > 0.0
    let tail_bound <- defined(upper - width, tail_used)
    let by_tail = select(upper - width > 8.0, log_ndtr(tail_bound), integrated)
    let resolved = select(rate_finite, by_complement, by_tail)
    let bounded = select(width_finite, resolved, wide)
    let overflowed = select(upper < 0.0, upper, uniform)
    let ranged = select(upper_finite, bounded, overflowed)
    let fixed_used = real(elapsed > 0.0) * real(finite) * real(p.start_range == 0.0) > 0.0
    let fixed_bound <- defined(upper, fixed_used)
    let started = select(p.start_range == 0.0, log_ndtr(fixed_bound), ranged)
    return select(elapsed <= 0.0, 0.0, select(finite, started, eventual))
```

## Examples

The first test takes the clock with $b = 1$, $A = 0.5$, $v = 1$, and $s = 1$, and checks that $F(t)$ at $t = 10^{18}$ agrees with its value at infinity and with $\bar\Phi(-1) \approx 0.8413$ to within $10^{-12}$, and that the density is positive at the finite time and zero at infinity. The second test checks the bounds of `ballistic_passage` on the same clock and on two invalid ones. At a decision time of zero both fields are exactly zero, a negative decision time is an invalid observation, and a negative range of starting points and a range above the threshold are each invalid parameters.

```qvr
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

#! At elapsed time zero nothing has finished and the density is zero; a
#! negative elapsed time is refused, and so are a negative range of
#! starting points and a range above the threshold.
define passage_bounds() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let below : Ballistic = {threshold = 1.0, start_range = -0.1, drift = 1.0, drift_sd = 1.0}
    let above : Ballistic = {threshold = 1.0, start_range = 1.5, drift = 1.0, drift_sd = 1.0}
    let start <- ballistic_passage(clock, 0.0)
    let before <- ballistic_passage(clock, -1.0)
    let negative <- ballistic_passage(below, 1.0)
    let wide <- ballistic_passage(above, 1.0)
    case (start, before, negative, wide)
        (D.Ok(a), D.Err(O.InvalidObservation), D.Err(O.InvalidParameters), D.Err(O.InvalidParameters)) =>
            return a.density == 0.0 && a.cumulative == 0.0
        _ =>
            return false

test "the passage law is zero at elapsed time zero and refuses negative times and start ranges outside the threshold" [numbers=float64] =
    expect passage_bounds()
```

When the range of starting points is zero, the law is that of a fixed start. The third test compares that law with the quadrature for $A = 10^{-9}$ at $t = 0.5$, where the two must agree to within $10^{-8}$ in both fields. It would detect a wrong normalization of the quadrature weights, but any node within so narrow a range gives the same value at this tolerance.

The fourth test is sensitive to the nodes. At $b = v = s = 1$ and $t = 1$, it evaluates the law at $A = 0.999 \times 10^{-3}$, where the quadrature applies, and at $A = 1.001 \times 10^{-3}$, where the closed form does. Each value must agree to within $10^{-12}$ with a 20-point Gauss–Legendre average of the fixed-start law, which `checks/test_reference_values.py` computes with the Python standard library, and a node away from the three-point positions moves the value by about $10^{-4}$.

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

define narrow_switch() : Bool !{} =
    let quadrature : Ballistic = {threshold = 1.0, start_range = 0.999e-3, drift = 1.0, drift_sd = 1.0}
    let closed : Ballistic = {threshold = 1.0, start_range = 1.001e-3, drift = 1.0, drift_sd = 1.0}
    let a <- ballistic_passage(quadrature, 1.0)
    let b <- ballistic_passage(closed, 1.0)
    case (a, b)
        (D.Ok(x), D.Ok(y)) =>
            return abs(x.density - 0.39874294242463476) < 1e-12 && abs(x.cumulative - 0.5001992716524879) < 1e-12 && abs(y.density - 0.3987425432166921) < 1e-12 && abs(y.cumulative - 0.5001996705946685) < 1e-12
        _ =>
            return false

test "the passage law agrees with an independent average on both sides of the quadrature switch" [numbers=float64] =
    expect narrow_switch()
```

The remaining tests concern the latency law, the declared distribution, and its sampler. The first of them scores the clock of the first test, whose density and cumulative probability at $0.5$ are $0.99663$ and $0.31563$. Scored through `chronometry.events` as the recorded law `C.Recorded(BallisticClock)`, the clock must give $\log f$, $\log(1 - F)$, and $\log F$ at $0.5$ for an exact, a right-censored, and a left-censored latency, to within $10^{-12}$, and a clock with a threshold of zero must be refused.

Three tests check the defective law at $v/s = 1$, where the atom is $\Phi(-1) \approx 0.15866$. The exponential of `log_prob` at $+\infty$ must give the atom, and the density, integrated over $t = u/(1 - u)$ by 64-point Gauss–Legendre quadrature in $u$, must give $\Phi(1) \approx 0.84134$, each to within $10^{-10}$.

The cumulative probability at the pinned times $0.40398$, $0.62211$, and $1.13165$, divided by $\Phi(1)$, must give $0.25$, $0.5$, and $0.75$ to within $10^{-12}$, and so those times are the quartiles of the law conditional on finishing. `checks/test_reference_values.py` computes the atom and the three quartiles independently.

Seeded runs of 4000 draws check the sampler. Each of them requires a frequency to lie within about four binomial standard deviations of its probability, a tolerance between $0.024$ and $0.035$. One set of runs draws starting points and rates from the builtin `Uniform` and `Normal` families and applies `finish_times` to them, and thus the `finish_time` that `BallisticFinish.sample` uses. It compares the frequency of finishing by $0.5$ with $F(0.5)$, the frequency of finishing at all with $\Phi(1)$, the frequency of never finishing with the atom, and the frequencies below the three conditional quartiles with $0.25$, $0.5$, and $0.75$.

A second set makes the last four comparisons on 4000 draws of `BallisticFinish` itself, which the program `sampled_fraction` samples on the same plate. Two single draws with a rate standard deviation of $10^{-9}$ check the extremes, where a fixed start with rate $2$ finishes at $0.5$ and a rate of $-2$ never finishes.

```qvr
# The ballistic clock with chronometry's recording, which events.score reads.
module RecordedClock = C.Recorded(BallisticClock)

define latency_law() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let broken : Ballistic = {threshold = 0.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let exact <- E.score(RecordedClock, clock, C.Time(0.5))
    let longer <- E.score(RecordedClock, clock, C.AtLeast(0.5))
    let shorter <- E.score(RecordedClock, clock, C.AtMost(0.5))
    let refused <- E.score(RecordedClock, broken, C.Time(0.5))
    case (exact, longer, shorter, refused)
        (D.Ok(x), D.Ok(y), D.Ok(z), D.Err(O.InvalidParameters)) =>
            return abs(x - log(0.9966326039016646)) < 1e-12 && abs(y - log(1.0 - 0.31562680981374647)) < 1e-12 && abs(z - log(0.31562680981374647)) < 1e-12
        _ =>
            return false

test "the ballistic clock is a latency law whose density and tails are the passage law's" [numbers=float64] =
    expect latency_law()

object Draws : FinSet 4000
object Fraction : Real 1

program finish_frequency(threshold : Real, start_range : Real, drift : Real, drift_sd : Real, cut : Real) : Draws -> Fraction
    let start : Draws <- sample Uniform(low=0.0, high=1.0)
    let standard : Draws <- sample Normal(loc=0.0, scale=1.0)
    let finish <- finish_times(threshold + 0.0 * start, start_range + 0.0 * start, start, drift + drift_sd * standard)
    let below = mean(real(finish <= cut))
    return below

test "seeded runs of the mechanism finish by a time as often as the passage law says" [numbers=float64, seed=11] =
    expect finish_frequency(1.0, 0.5, 1.0, 1.0, 0.5) == 0.31562680981374647 within 0.03

test "seeded runs of the mechanism never finish with the probability of a rate that is not positive" [numbers=float64, seed=13] =
    expect finish_frequency(1.0, 0.5, 1.0, 1.0, 1e300) == 0.8413447460685429 within 0.03

object Once : FinSet 1
object FinishTime : Real 1

program one_finish(threshold : Real, start_range : Real, drift : Real, drift_sd : Real) : Once -> FinishTime
    let finish <- sample BallisticFinish(threshold=threshold, start_range=start_range, drift=drift, drift_sd=drift_sd)
    return finish

test "a seeded draw of the passage law with a fixed start and a nearly fixed rate is the threshold over the rate" [numbers=float64, seed=7] =
    expect one_finish(1.0, 0.0, 2.0, 1e-9) == 0.5 within 1e-8

test "a seeded draw of the passage law with a negative rate never finishes" [numbers=float64, seed=7] =
    expect one_finish(1.0, 0.5, -2.0, 1e-9) > 1e300

#! BallisticFinish is a defective law on (0, +inf]: its density integrates to
#! Phi(v/s) and the rest, Phi(-v/s), is an atom at +inf. At v/s = 1 the atom
#! is 0.15865525393145705, so the tests below check the law as that; the
#! pinned Phi(1) and Phi(-1) are recomputed in `checks/test_reference_values.py`. The density is
#! integrated over t = u / (1 - u) by 64-point Gauss-Legendre quadrature in u,
#! whose error at these parameters is below 1e-12.
define finish_density(clock : Ballistic, elapsed : Real) : Real !{} =
    let law = BallisticFinish(threshold=clock.threshold, start_range=clock.start_range, drift=clock.drift, drift_sd=clock.drift_sd)
    return exp(weight_value(log_prob(law, elapsed)))

define finished_mass(threshold : Real, start_range : Real, drift : Real, drift_sd : Real) : Real !{} =
    let clock : Ballistic = {threshold = threshold, start_range = start_range, drift = drift, drift_sd = drift_sd}
    let rule = gauss_legendre(size=64)
    let u = 0.5 * (1.0 + rule.nodes)
    let times = u / (1.0 - u)
    let densities <- traverse(times, time -> finish_density(clock, time))
    return 0.5 * sum(rule.weights * densities / ((1.0 - u) * (1.0 - u)))

define never_finishes() : Real !{} =
    let forever <- M.inf()
    let clock : Ballistic = {threshold=1.0, start_range=0.5, drift=1.0, drift_sd=1.0}
    finish_density(clock, forever)

test "the score at infinity accounts for clocks that never finish" [numbers=float64] =
    expect never_finishes() == 0.15865525393145705 within 1e-10

test "the passage density integrates to the probability of a positive rate, leaving an atom at infinity" [numbers=float64] =
    expect finished_mass(1.0, 0.5, 1.0, 1.0) == 0.8413447460685429 within 1e-10

#! Each run draws 4000 starting points and rates from the families that
#! `BallisticFinish.sample` draws from and takes their finishing times by
#! `finish_time`, which the sampler returns. It counts the runs that never
#! finish and the finishing runs below the quartiles of the law conditional
#! on finishing. The quartiles 0.40398411541001156, 0.6221102666354464 and
#! 1.131645818393079 are computed independently in
#! `checks/test_reference_values.py`, and the first test ties them to the
#! law's own distribution function. Each frequency must lie within four
#! binomial standard deviations of its probability.
program finish_fraction(which : Int) : Draws -> Fraction
    let start : Draws <- sample Uniform(low=0.0, high=1.0)
    let standard : Draws <- sample Normal(loc=0.0, scale=1.0)
    let finish <- finish_times(1.0 + 0.0 * start, 0.5 + 0.0 * start, start, 1.0 + standard)
    let finite = real(finish < 1e300)
    let counts = [sum(1.0 - finite), sum(finite), sum(finite * real(finish <= 0.40398411541001156)), sum(finite * real(finish <= 0.6221102666354464)), sum(finite * real(finish <= 1.131645818393079))]
    let base = select(which == 0, 4000.0, counts[1])
    let fraction = counts[which] / base
    return fraction

define conditional_quartiles() : Bool !{} =
    let tail <- normal_tail(1.0)
    let finished = 1.0 - tail
    let first <- BallisticFinish.log_cdf(1.0, 0.5, 1.0, 1.0, 0.40398411541001156)
    let second <- BallisticFinish.log_cdf(1.0, 0.5, 1.0, 1.0, 0.6221102666354464)
    let third <- BallisticFinish.log_cdf(1.0, 0.5, 1.0, 1.0, 1.131645818393079)
    return abs(exp(first) / finished - 0.25) < 1e-12 && abs(exp(second) / finished - 0.5) < 1e-12 && abs(exp(third) / finished - 0.75) < 1e-12

test "the pinned times are the quartiles of the passage law conditional on finishing" [numbers=float64] =
    expect conditional_quartiles()

test "seeded runs of the sampler mechanism never finish as often as the atom at infinity" [numbers=float64, seed=31] =
    expect finish_fraction(0) == 0.15865525393145705 within 0.024

test "seeded finishing runs fall below the first conditional quartile a quarter of the time" [numbers=float64, seed=37] =
    expect finish_fraction(2) == 0.25 within 0.03

test "seeded finishing runs fall below the conditional median half of the time" [numbers=float64, seed=41] =
    expect finish_fraction(3) == 0.5 within 0.035

test "seeded finishing runs fall below the third conditional quartile three quarters of the time" [numbers=float64, seed=43] =
    expect finish_fraction(4) == 0.75 within 0.03

#! Draw the same number of finishing times from the declared law on the Draws plate.
program sampled_fraction(which : Int) : Draws -> Fraction
    let finish : Draws <- sample BallisticFinish(threshold=1.0, start_range=0.5, drift=1.0, drift_sd=1.0)
    let finite = real(finish < 1e300)
    let counts = [sum(1.0 - finite), sum(finite), sum(finite * real(finish <= 0.40398411541001156)), sum(finite * real(finish <= 0.6221102666354464)), sum(finite * real(finish <= 1.131645818393079))]
    let base = select(which == 0, 4000.0, counts[1])
    let fraction = counts[which] / base
    return fraction

test "seeded draws of the passage law never finish as often as the atom at infinity" [numbers=float64, seed=31] =
    expect sampled_fraction(0) == 0.15865525393145705 within 0.024

test "seeded finishing draws fall below the first conditional quartile a quarter of the time" [numbers=float64, seed=37] =
    expect sampled_fraction(2) == 0.25 within 0.03

test "seeded finishing draws fall below the conditional median half of the time" [numbers=float64, seed=41] =
    expect sampled_fraction(3) == 0.5 within 0.035

test "seeded finishing draws fall below the third conditional quartile three quarters of the time" [numbers=float64, seed=43] =
    expect sampled_fraction(4) == 0.75 within 0.03

```

## References

- Brown, S. D., & Heathcote, A. (2008). The simplest complete model of choice response time: Linear ballistic accumulation. *Cognitive Psychology*, 57(3), 153–178. [doi:10.1016/j.cogpsych.2007.12.002](https://doi.org/10.1016/j.cogpsych.2007.12.002)
