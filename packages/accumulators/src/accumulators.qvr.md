---
title: "Accumulator models of choice and latency"
description: "Scores a choice and its latency under the Wiener diffusion model or a race of linear ballistic accumulators."
---

A choice experiment records which response was made and when, and a model of the choice must assign a probability to the two measurements jointly. Accumulator models do so with a single process: evidence accumulates until it reaches a boundary, the boundary that it reaches determines the response, and the time of arrival determines the latency. This module scores an observed response and its latency under two such models. In the diffusion model, one process moves between two boundaries. In the linear ballistic accumulator, each response has its own process, and the first process to reach its threshold determines the response.

Each score is the log of a joint density over a response and a time, returned as a `D.Result[O.Problem, Real]` whose error cases are the problems of [`observation`](https://github.com/quivers-dev/timeseries/tree/main/packages/observation). Every exported definition has the empty effect row `!{}`. The module fixes no unit of time: latencies, delays and deadlines must share one unit, and the remaining parameters are scaled to it as described for each model.

## Diffusion

In the diffusion model of [Ratcliff (1978)](https://doi.org/10.1037/0033-295X.85.2.59), evidence starts between the boundaries $0$ and $a$ and follows

$$X_0 = w\,a, \qquad \mathrm{d}X_t = v\,\mathrm{d}t + \mathrm{d}B_t,$$

where $v$ is the drift, $0 < w < 1$ is the relative starting point, or bias, and $B$ is a standard Brownian motion. The decision time is the first $t$ at which $X_t$ reaches $0$ or $a$, and the observed latency adds a nondecision delay $t_0 \geq 0$ to it. Ratcliff's model also lets the drift vary from trial to trial. A `Diffusion` record holds a single drift, and so a client that wants that variability must integrate the score over drifts itself.

The fields of `Diffusion` are `boundary` for $a$, `delay` for $t_0$, `bias` for $w$ and `drift` for $v$. `wiener_score(p, side, time)` returns the log joint density of reaching the boundary `side` at the latency `time`. The density of each boundary integrates over time to the probability of that response, and thus the two integrals sum to one. We evaluate the density with the builtin `Wiener` family, which takes a signed time that is positive at the upper boundary and negative at the lower one ([Quivers, *Programs*, §6.2](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/semantics/programs.md#62-joint-reaction-time-and-decision-responses)).

The increments of $B$ have unit variance, which fixes the scale of $a$ and $v$. Parameters estimated under another convention must be rescaled before they are passed: if the increments have standard deviation $\sigma$ (for instance, $0.1$), divide both $a$ and $v$ by $\sigma$ and leave $w$ and $t_0$ as they are.

`wiener_score` checks its parameters before its observation. It returns `D.Err(O.InvalidParameters)` unless $a$ is positive and finite, $t_0$ is finite and nonnegative, $v$ is finite and $0 < w < 1$. It then returns `D.Err(O.InvalidObservation)` unless `time` is positive and finite. A positive, finite latency at or before the delay is an impossible observation, and its score is $-\infty$, as it is under `ballistic_score` below.

```qvr
import chronometry as C
import chronometry.events as E
import chronometry.races as R
import observation as O
import std.data as D
import std.math as M

export family Boundary : Type
    constructor Lower : Boundary
    constructor Upper : Boundary

export record Diffusion {boundary : Real, delay : Real, bias : Real, drift : Real}

object Trial : FinSet 1

handler weigh[A : Type] for Score : A -> A * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    add(w : LogWeight) resumes 1 =>
        resume() with (total + weight_value(w))

export program diffusion_choice(boundary : Real, delay : Real, bias : Real, drift : Real, signed_time : Real) : Trial -> Trial
    observe signed_time <- Wiener(boundary=boundary, ndt=delay, bias=bias, drift=drift)
    return signed_time

define diffusion_weight(p : Diffusion, signed_time : Real) : Real * Real !{} =
    handle score with weigh[Real](0.0) in
        diffusion_choice(p.boundary, p.delay, p.bias, p.drift, signed_time)

export define wiener_score(p : Diffusion, side : Boundary, time : Real) : D.Result[O.Problem, Real] !{} =
    let boundary <- C.positive(p.boundary)
    let delay <- M.finite(p.delay)
    let drift <- M.finite(p.drift)
    if boundary && delay && drift && p.delay >= 0.0 && p.bias > 0.0 && p.bias < 1.0 then
        let observed <- C.positive(time)
        if not observed then
            return D.Err(O.InvalidObservation)
        else
            if time > p.delay then
                case side
                    Lower =>
                        let run <- diffusion_weight(p, -time)
                        return D.Ok(run[1])
                    Upper =>
                        let run <- diffusion_weight(p, time)
                        return D.Ok(run[1])
            else
                let infinity <- M.inf()
                return D.Ok(-infinity)
    else
        return D.Err(O.InvalidParameters)
```

## Linear ballistic accumulation

In the linear ballistic accumulator (LBA) of [Brown and Heathcote (2008)](https://doi.org/10.1016/j.cogpsych.2007.12.002), an accumulator starts at a point $k$ drawn uniformly from $[0, A]$ and rises at a constant rate $d$ drawn from $\mathcal{N}(v, s^2)$, so that it reaches the threshold $b \geq A$ at time

$$T = \frac{b - k}{d} \quad\text{if } d > 0.$$

An accumulator whose rate is not positive never finishes. The noise thus lies between trials and not within them. Since $T$ is a ratio, multiplying $b$, $A$, $v$ and $s$ by a common positive constant leaves its law unchanged, and a client that estimates these parameters must fix one of them to set the scale.

For $t > 0$, let $z_- = ((b - A)/t - v)/s$ and $z_+ = (b/t - v)/s$. With $\phi$ the standard normal density and $\bar\Phi$ its survival function, the density and cumulative probability of $T$ are

$$
\begin{aligned}
f(t) &= \frac{v[\bar\Phi(z_-)-\bar\Phi(z_+)]+s[\phi(z_-)-\phi(z_+)]}{A},\qquad
\\
F(t) &= \frac{st}{A}\left[z_+\bar\Phi(z_+)-z_-\bar\Phi(z_-)
                           +\phi(z_-)-\phi(z_+)\right].
\end{aligned}
$$

These are Eqs. 2 and 1 of Brown and Heathcote (2008, p. 159), which their Appendix A derives, rewritten with $\bar\Phi$ in place of the normal distribution function. When $A = 0$, a case that the source does not treat separately, the starting point is fixed, the cumulative probability is $\bar\Phi(z_+)$ and the density is $\phi(z_+)\,b/(st^2)$.

A `Ballistic` record has the fields `threshold` for $b$, `start_range` for $A$, `drift` for $v$ and `drift_sd` for $s$. Brown and Heathcote give all accumulators a common $s$, whereas each `Ballistic` has its own. `ballistic_passage(p, elapsed)` returns a `Passage` whose `density` is $f$ and whose `cumulative` is $F$ at the decision time `elapsed`, that is, at a time from which any delay has already been subtracted.

`ballistic_passage` returns `D.Err(O.InvalidParameters)` unless $b$ and $s$ are positive and finite, $v$ is finite and $0 \leq A \leq b$. It otherwise returns `D.Err(O.InvalidObservation)` when `elapsed` is negative or not a number. At `elapsed` equal to zero both fields are zero, and at positive infinity the density is zero and the cumulative probability is the limit described next.

```qvr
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
```

```qvr
instance random : Random

export distribution BallisticFinish(threshold : Real, start_range : Real, drift : Real, drift_sd : Real) : Real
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
        if rate > 0.0 then
            return (threshold - start_range * start) / rate
        else
            M.inf()

export module BallisticClock : C.LatencyLaw
    export family Params : Type = Ballistic
    export define law(p : Params) : Sampleable[Real] !{} =
        return BallisticFinish(threshold=p.threshold, start_range=p.start_range, drift=p.drift, drift_sd=p.drift_sd)
    export define valid(p : Params) : Bool !{} =
        ballistic_valid(p)
```

### The race

The responses form an [independent race](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/src/chronometry/races.qvr.md). The joint density of a response and its time is the density of the winner multiplied by the survival probabilities $1 - F_j(t)$ of the others (Brown & Heathcote, 2008, Eq. 3), and a deadline contributes the product of all of the survival probabilities.

As $t$ grows, $F(t)$ approaches $\bar\Phi(-v/s) < 1$, the probability of a positive rate. With probability $\prod_j \Phi(-v_j/s_j)$, then, no accumulator ever finishes, and the joint densities of the responses integrate to less than one. The score does not condition on a response. A study that discards trials without a response should divide by the probability that at least one accumulator finishes.

`ballistic_score[Clock](clocks, delay, seen)` takes the accumulators as a tensor of `Clock` records, one nondecision delay that all of them share, and a race record of [`chronometry.races`](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/src/chronometry/races.qvr.md): either `R.Finish(winner, time)`, where `winner` is the zero-based position of the winning clock, or `R.Deadline(time)`. It folds along the clocks at the decision time `time - delay`, adding the log density of the winner and the log survival of every other clock, and it counts down the position of the winner as it goes. The type checker establishes that the tensor has exactly `Clock` entries. That `winner` is one of them is checked when the score runs.

The score reports the first of the following problems that applies.

1. `O.InvalidParameters` if the delay is negative or not finite.
2. `O.NoAlternatives` if there are no clocks.
3. `O.InvalidObservation` if the observed time is not positive and finite, or if the winner's position is negative.
4. `O.InvalidParameters` if any clock fails the conditions that `ballistic_passage` imposes.
5. `O.InvalidObservation` if the winner's position is not below `Clock`.

A response no later than the delay is not an error. It has density zero, and its score is $-\infty$. A deadline no later than the delay has a score of zero, since no accumulator can have finished by then.

```qvr
export program ballistic_race[Clock : Nat](
    thresholds : Real[Fin Clock], start_ranges : Real[Fin Clock], drifts : Real[Fin Clock], spreads : Real[Fin Clock],
    elapsed : Real[Fin Clock], status : Int[Fin Clock],
) : Clock -> Clock
    observe elapsed : Clock <- BallisticFinish(threshold=thresholds, start_range=start_ranges, drift=drifts, drift_sd=spreads) [cens=status]
    return elapsed

define race_weight[Clock : Nat](clocks : Ballistic[Fin Clock], elapsed : Real, winner : Int) : Real[Fin Clock] * Real !{} =
    let thresholds = map(clocks, clock -> clock.threshold)
    let start_ranges = map(clocks, clock -> clock.start_range)
    let drifts = map(clocks, clock -> clock.drift)
    let spreads = map(clocks, clock -> clock.drift_sd)
    let times = map(clocks, clock -> elapsed)
    let status = for i : Fin Clock. select(int(i) == winner, 0, 1)
    handle score with weigh[Real[Fin Clock]](0.0) in
        ballistic_race[Clock](thresholds, start_ranges, drifts, spreads, times, status)

define race_score[Clock : Nat](clocks : Ballistic[Fin Clock], elapsed : Real, winner : Int) : D.Result[O.Problem, Real] !{} =
    let checked <- traverse(clocks, clock -> ballistic_valid(clock))
    if sum(real(checked)) < real(length(clocks)) then
        return D.Err(O.InvalidParameters)
    else
        if winner >= length(clocks) then
            return D.Err(O.InvalidObservation)
        else
            let run <- race_weight[Clock](clocks, elapsed, winner)
            return D.Ok(run[1])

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

### Numerical evaluation

When $A/(st)$ is small, the differences in the closed forms lose precision, since they subtract nearly equal numbers. Below $A/(st) = 10^{-3}$, `ballistic_passage` thus averages the fixed-start law over $k$ by three-point [Gauss–Legendre quadrature](https://en.wikipedia.org/wiki/Gauss%E2%80%93Legendre_quadrature), with the nodes and weights of the builtin `gauss_legendre`. The quadrature approximates the average, and the narrow-range test below bounds its error at one point.

The log survival of a clock is $\log(1 - F)$ when $F \leq 0.5$. Above that, subtracting from one would round a small survival probability to zero, and so the score integrates $\Phi$ directly. The survival probability is the mean of $\Phi$ over $[z_-, z_+]$, which is $(G(z_+) - G(z_-))/(z_+ - z_-)$ for the antiderivative $G(z) = z\,\Phi(z) + \phi(z)$, and the score computes the logarithm of this difference without leaving log space. For $z \leq -5$ it evaluates $G$ from the continued fraction for the [Mills ratio](https://en.wikipedia.org/wiki/Mills_ratio) $\bar\Phi(x)/\phi(x) = 1/(x + 1/(x + 2/(x + \cdots)))$, truncated at 32 levels.

Finite parameters can also give a standardized threshold $z_+$ beyond the floating point range. The score then uses the limit that applies: the normal tail when $z_+$ is finite after rearrangement, a log survival of $-\infty$ when $z_+$ is negative and infinite, and otherwise the fraction of starting points from which a clock with rate $v$ is still below threshold at the decision time.

```qvr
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
```

## Examples

The first test pins the closed forms at one point. With $b = 1$, $A = 0.5$, $v = 1$ and $s = 1$, the density at $t = 0.5$ is $0.99663$ and the cumulative probability is $0.31563$. In a race between two such accumulators with a nondecision delay of $0.25$, the joint density of either response at $0.75$ is the first number times one minus the second, and the probability that neither has finished by a deadline of $0.75$ is the square of one minus the second. The test compares all four quantities with these values to within $10^{-12}$.

The second test checks that an unbiased diffusion without drift has exactly the same density at its two boundaries. It establishes that both sides are scored and finite.

The next three tests use parameters without these symmetries. The third races two distinct clocks, with $(b, A, v, s) = (1, 0.5, 1, 1)$ and $(1.2, 0.3, 0.6, 0.8)$, a delay of $0.25$ and a latency of $0.75$. It compares the score of each winner and of the deadline with $f_0(1 - F_1) \approx 0.96332$, $f_1(1 - F_0) \approx 0.25315$ and $(1 - F_0)(1 - F_1) \approx 0.66149$, and so a score that took the wrong clock for the winner would fail. The fourth scores a biased diffusion with drift, $a = 1.5$, $t_0 = 0.2$, $w = 0.3$ and $v = 0.8$, at a latency of $0.6$. Its log density is $-1.08629$ at the lower boundary and $-0.22749$ at the upper one, which distinguishes the two boundaries and $w$ from $1 - w$. Both sets of reference values come from `checks/test_reference_values.py`, which computes them with the Python standard library: the race from Eqs. 1 to 3 of Brown and Heathcote (2008), and the diffusion density from the large-time series of [Navarro and Fuss (2009)](https://doi.org/10.1016/j.jmp.2009.02.003), with the upper boundary obtained by reflection. The fifth checks that a latency at or before the delay has a probability of exactly zero, that invalid parameters are reported before it, and that latencies of zero and $+\infty$ are invalid observations.

The sixth test checks that $F(t)$ at $t = 10^{18}$ agrees with its value at infinity and with $\bar\Phi(-1) \approx 0.8413$ to within $10^{-12}$, and that the density is positive at the finite time and zero at infinity.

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

define distinct_race() : Bool !{} =
    let first : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let second : Ballistic = {threshold = 1.2, start_range = 0.3, drift = 0.6, drift_sd = 0.8}
    let clocks = [first, second]
    let first_wins <- ballistic_score[2](clocks, 0.25, R.Finish(0, 0.75))
    let second_wins <- ballistic_score[2](clocks, 0.25, R.Finish(1, 0.75))
    let deadline <- ballistic_score[2](clocks, 0.25, R.Deadline(0.75))
    case (first_wins, second_wins, deadline)
        (D.Ok(a), D.Ok(b), D.Ok(c)) =>
            return abs(exp(a) - 0.9633155674294724) < 1e-12 && abs(exp(b) - 0.25315418781819327) < 1e-12 && abs(exp(c) - 0.6614948632593977) < 1e-12
        _ =>
            return false

test "a race of two distinct clocks scores each winner with its own density" [numbers=float64] =
    expect distinct_race()

define asymmetric_wiener() : Bool !{} =
    let params : Diffusion = {boundary = 1.5, delay = 0.2, bias = 0.3, drift = 0.8}
    let lower <- wiener_score(params, Lower, 0.6)
    let upper <- wiener_score(params, Upper, 0.6)
    case (lower, upper)
        (D.Ok(a), D.Ok(b)) =>
            return abs(a + 1.0862880993582456) < 1e-12 && abs(b + 0.22749419347166525) < 1e-12
        _ =>
            return false

test "a biased diffusion with drift has the independently computed density at each boundary" [numbers=float64] =
    expect asymmetric_wiener()

define impossible_latency() : Bool !{} =
    let params : Diffusion = {boundary = 1.0, delay = 0.2, bias = 0.5, drift = 0.0}
    let broken : Diffusion = {boundary = 1.0, delay = 0.2, bias = 1.0, drift = 0.0}
    let infinity <- M.inf()
    let at_delay <- wiener_score(params, Upper, 0.2)
    let before_delay <- wiener_score(params, Lower, 0.1)
    let invalid_first <- wiener_score(broken, Upper, 0.2)
    let zero <- wiener_score(params, Upper, 0.0)
    let unbounded <- wiener_score(params, Lower, infinity)
    case (at_delay, before_delay, invalid_first, zero, unbounded)
        (D.Ok(a), D.Ok(b), D.Err(O.InvalidParameters), D.Err(O.InvalidObservation), D.Err(O.InvalidObservation)) =>
            return exp(a) == 0.0 && exp(b) == 0.0
        _ =>
            return false

test "a latency no later than the delay is impossible and invalid parameters are reported first" [numbers=float64] =
    expect impossible_latency()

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

The next test checks the order in which `ballistic_score` reports problems, on five cases. A race without clocks has no alternatives. A winner beyond the last clock is an invalid observation, unless one of the clocks has invalid parameters, in which case the parameters are reported. A negative delay is an invalid parameter. A response at the delay itself is accepted as an observation and has density zero. The test does not exercise a negative winner, a nonpositive time or a delay that is not finite.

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

When the range of starting points is zero, the law is that of a fixed start. The test below compares that law with the quadrature for $A = 10^{-9}$ at $t = 0.5$, where the two must agree to within $10^{-8}$ in both fields. It would detect a wrong normalization of the quadrature weights, but any node within so narrow a range gives the same value at this tolerance. The second test below is sensitive to the nodes. At $b = v = s = 1$ and $t = 1$, it evaluates the law at $A = 0.999 \times 10^{-3}$, where the quadrature applies, and at $A = 1.001 \times 10^{-3}$, where the closed form does. Each value must agree to within $10^{-12}$ with a 20-point Gauss–Legendre average of the fixed-start law, and a node away from the three-point positions moves the value by about $10^{-4}$.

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

A deadline can have a positive probability that is too small to express in float64. For 400 identical clocks with $v = 3$ and $s = 0.3$, the survival probability of each at a decision time of $2.5$ is near $4 \times 10^{-19}$, and the product underflows. The race returns its finite log score, which the test pins at $-16971.349$ to within $10^{-8}$.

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

For a fixed or nearly fixed starting point, the race keeps the log survival finite even when the survival probability of one clock rounds to zero. With $b = 1$, $v = 41$, $s = 1$ and a deadline at decision time $1$, the fixed-start clock has $z_+ = -40$, and the test pins its score at $\log\Phi(-40) \approx -804.608$. It also requires the score for $A = 10^{-8}$ to be lower, by less than $3 \times 10^{-7}$. A clock that starts higher is more likely to have finished, and so this ordering would fail if the quadrature placed its nodes on the wrong side of $z_+$.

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

The last test uses finite clock parameters whose standardized thresholds overflow or underflow, one for each of four limits. A drift of $10^{100}$ with a spread of $10^{-220}$ leaves no chance of survival, and the score is $-\infty$. A clock with $A = b = 1$, $v = 0.5$ and a negligible spread survives a deadline at decision time $1$ exactly when it starts below $0.5$, and the score is $\log 0.5$. A clock whose mean rate reaches the threshold exactly at the deadline, from the lowest starting point, has $z_+ = 0$ and an infinite standardized range, and its score is $\log(s/A) + \log\phi(0)$. A clock with threshold, drift and spread all at $10^{308}$ has $z_+ = 1$ once the division is rearranged, and its score is $\log\Phi(1)$.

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

```qvr
define race_factors() : Bool !{} =
    let first : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let second : Ballistic = {threshold = 1.2, start_range = 0.3, drift = 0.6, drift_sd = 0.8}
    let a <- ballistic_passage(first, 0.5)
    let b <- ballistic_passage(second, 0.5)
    let won <- ballistic_score[2]([first, second], 0.25, R.Finish(1, 0.75))
    let deadline <- ballistic_score[2]([first, second], 0.25, R.Deadline(0.75))
    case (a, b, won, deadline)
        (D.Ok(x), D.Ok(y), D.Ok(w), D.Ok(d)) =>
            let winner = log(y.density) + log1p(-x.cumulative)
            let censored = log1p(-x.cumulative) + log1p(-y.cumulative)
            return abs(w - winner) < 1e-12 && abs(d - censored) < 1e-12
        _ =>
            return false

test "the race program's weight is the winner's passage density times the others' survival" [numbers=float64] =
    expect race_factors()

define latency_law() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let broken : Ballistic = {threshold = 0.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let exact <- E.score(BallisticClock, clock, C.Time(0.5))
    let longer <- E.score(BallisticClock, clock, C.AtLeast(0.5))
    let shorter <- E.score(BallisticClock, clock, C.AtMost(0.5))
    let refused <- E.score(BallisticClock, broken, C.Time(0.5))
    case (exact, longer, shorter, refused)
        (D.Ok(x), D.Ok(y), D.Ok(z), D.Err(O.InvalidParameters)) =>
            return abs(x - log(0.9966326039016646)) < 1e-12 && abs(y - log(1.0 - 0.31562680981374647)) < 1e-12 && abs(z - log(0.31562680981374647)) < 1e-12
        _ =>
            return false

test "the ballistic clock is a latency law whose density and tails are the passage law's" [numbers=float64] =
    expect latency_law()

define wiener_law() : Bool !{} =
    let params : Diffusion = {boundary = 1.5, delay = 0.2, bias = 0.3, drift = 0.8}
    let law = Wiener(boundary=1.5, ndt=0.2, bias=0.3, drift=0.8)
    let lower <- wiener_score(params, Lower, 0.6)
    let upper <- wiener_score(params, Upper, 0.6)
    case (lower, upper)
        (D.Ok(a), D.Ok(b)) =>
            return a == weight_value(log_prob(law, -0.6)) && b == weight_value(log_prob(law, 0.6))
        _ =>
            return false

test "the diffusion program's weight is the Wiener density of the signed latency" [numbers=float64] =
    expect wiener_law()
```

## References

- Brown, S. D., & Heathcote, A. (2008). The simplest complete model of choice response time: Linear ballistic accumulation. *Cognitive Psychology*, 57(3), 153–178. [doi:10.1016/j.cogpsych.2007.12.002](https://doi.org/10.1016/j.cogpsych.2007.12.002)
- Navarro, D. J., & Fuss, I. G. (2009). Fast and accurate calculations for first-passage times in Wiener diffusion models. *Journal of Mathematical Psychology*, 53(4), 222–230. [doi:10.1016/j.jmp.2009.02.003](https://doi.org/10.1016/j.jmp.2009.02.003)
- Ratcliff, R. (1978). A theory of memory retrieval. *Psychological Review*, 85(2), 59–108. [doi:10.1037/0033-295X.85.2.59](https://doi.org/10.1037/0033-295X.85.2.59)
