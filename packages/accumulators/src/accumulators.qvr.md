---
title: "Accumulator models of choice and latency"
description: "Scores a choice and its latency under the Wiener diffusion model or a race of linear ballistic accumulators."
---

A choice experiment records which response was made and when, and a model of the choice must assign a probability to the two measurements jointly. Accumulator models derive both measurements from one event, the arrival of accumulating evidence at a boundary: the boundary that is reached determines the response, and the time of arrival determines the latency.

This module scores an observed response and its latency under two such models. In the diffusion model, one process moves between two boundaries. In the linear ballistic accumulator of [Brown and Heathcote (2008)](https://doi.org/10.1016/j.cogpsych.2007.12.002), each response has its own process, and the first process to reach its threshold determines the response.

Each score is the log of a joint density over a response and a time, returned as a `D.Result[O.Problem, Real]` whose error cases are the problems of [`observation`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/observation). The exported definitions `wiener_score`, `ballistic_passage`, and `ballistic_score` have no effect, and each declares the empty effect row `!{}`.

This module defines the diffusion score and re-exports the two modules that treat the linear ballistic accumulator. [`accumulators.ballistic`](accumulators/ballistic.qvr.md) defines `ballistic_passage` and the finishing time of one ballistic accumulator as a declared distribution, whose sampler performs `random`. [`accumulators.race`](accumulators/race.qvr.md) defines `ballistic_score` and two programs, of which one scores a race and the other draws its outcome.

The module fixes no unit of time: latencies, delays, and deadlines must share one unit, and the remaining parameters are scaled to it as described for each model.

## Diffusion

In the diffusion model of [Ratcliff (1978)](https://doi.org/10.1037/0033-295X.85.2.59), evidence starts between the boundaries $0$ and $a$ and follows

$$X_0 = w\,a, \qquad \mathrm{d}X_t = v\,\mathrm{d}t + \mathrm{d}B_t,$$

where $v$ is the drift, $0 < w < 1$ is the relative starting point, or bias, and $B$ is a standard [Brownian motion](https://en.wikipedia.org/wiki/Wiener_process). The decision time is the first $t$ at which $X_t$ reaches $0$ or $a$, and the observed latency adds a nondecision delay $t_0 \geq 0$ to it. The relative starting point $w = z/a$, for a starting point $z$, and the unit variance of the increments of $B$ both follow [Navarro and Fuss (2009)](https://doi.org/10.1016/j.jmp.2009.02.003), who set the standard deviation of the increments to one (their footnote 1). Ratcliff's process has its variance as a parameter.

Ratcliff's model also lets the drift vary from item to item with a normal distribution ([1978, pp. 63, 71](https://doi.org/10.1037/0033-295X.85.2.59)), which later usage describes as variation from trial to trial. A `Diffusion` record holds a single drift, and so a client that wants that variability must average the density, that is, the exponential of the score, over drifts itself.

The fields of `Diffusion` are `boundary` for $a$, `delay` for $t_0$, `bias` for $w$, and `drift` for $v$. `wiener_score(p, side, time)` returns the log joint density of reaching the boundary `side` at the latency `time`. The density of each boundary integrates over time to the probability of that response, and the two integrals sum to one. We evaluate the density with the builtin `Wiener` family, which takes a signed time that is positive at the upper boundary and negative at the lower one ([Quivers, *Programs*, §6.2](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/semantics/programs.md#62-joint-reaction-time-and-decision-responses)).

The increments of $B$ have unit variance, which fixes the scale of $a$ and $v$. Parameters estimated under another convention must be rescaled before they are passed: if the increments have standard deviation $\sigma$ (for instance, $0.1$), the client divides both $a$ and $v$ by $\sigma$ and leaves $w$ and $t_0$ as they are.

`wiener_score` checks its parameters before its observation. It returns `D.Err(O.InvalidParameters)` unless $a$ is positive and finite, $t_0$ is finite and nonnegative, $v$ is finite, and $0 < w < 1$. It then returns `D.Err(O.InvalidObservation)` unless `time` is positive and finite. A positive, finite latency at or before the delay is an impossible observation, and its score is $-\infty$, as it is under `ballistic_score` of [`accumulators.race`](accumulators/race.qvr.md).

```qvr
import chronometry as C
import observation as O
import std.data as D
import std.math as M

export import accumulators.ballistic
export import accumulators.race

export family Boundary : Type
    constructor Lower : Boundary
    constructor Upper : Boundary

export record Diffusion {boundary : Real, delay : Real, bias : Real, drift : Real}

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
                let law = Wiener(boundary=p.boundary, ndt=p.delay, bias=p.bias, drift=p.drift)
                case side
                    Lower =>
                        return D.Ok(weight_value(log_prob(law, -time)))
                    Upper =>
                        return D.Ok(weight_value(log_prob(law, time)))
            else
                let infinity <- M.inf()
                return D.Ok(-infinity)
    else
        return D.Err(O.InvalidParameters)
```

## Examples

The first test checks that an unbiased diffusion without drift has exactly the same density at its two boundaries, and it pins the log of that density at $-0.82919$ to within $10^{-12}$. It establishes that both sides are scored and finite, but by symmetry it cannot tell the boundaries apart.

The second test uses parameters without these symmetries. It scores a biased diffusion with drift, $a = 1.5$, $t_0 = 0.2$, $w = 0.3$, and $v = 0.8$, at a latency of $0.6$. Its log density is $-1.08629$ at the lower boundary and $-0.22749$ at the upper one, which distinguishes the two boundaries and $w$ from $1 - w$.

The reference values of both tests come from `checks/test_reference_values.py`, which computes them with the Python standard library. It takes the diffusion density from the large-time series given by [Navarro and Fuss (2009)](https://doi.org/10.1016/j.jmp.2009.02.003). It obtains the upper boundary by reflection, and it checks each value against their small-time series. The same file computes the reference values of the race from Eqs. 1 to 3 of [Brown and Heathcote (2008)](https://doi.org/10.1016/j.cogpsych.2007.12.002), for the tests of [`accumulators.race`](accumulators/race.qvr.md).

The third test checks that a latency at or before the delay has a probability of exactly zero, that invalid parameters are reported before the latency is examined, and that latencies of zero and $+\infty$ are invalid observations.

The fourth test checks each condition on the parameters by itself. Valid parameters are accepted at a latency of $0.5$, and `wiener_score` returns `D.Err(O.InvalidParameters)` for a boundary separation of zero, a negative boundary separation, a negative delay, an infinite drift, and a bias of zero, each with the other parameters valid. The third test covers a bias of one.

The fifth test checks the remaining limits of each range in the same way. `wiener_score` returns `D.Err(O.InvalidParameters)` for a bias of $1.5$, a bias of $-0.5$, an infinite boundary separation, and an infinite delay, and for a boundary separation, delay, bias, or drift that is not a number.

No test simulates the diffusion.

```qvr
define symmetric_wiener() : Bool !{} =
    let params : Diffusion = {boundary = 1.0, delay = 0.2, bias = 0.5, drift = 0.0}
    let left <- wiener_score(params, Lower, 0.6)
    let right <- wiener_score(params, Upper, 0.6)
    case (left, right)
        (D.Ok(a), D.Ok(b)) =>
            return a == b && abs(a + 0.8291914102961070) < 1e-12
        _ =>
            return false

test "centered zero-drift diffusion has equal density at either boundary" [numbers=float64] =
    expect symmetric_wiener()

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

#! Whether a latency of 0.5 is refused for the parameters `p`.
define parameters_refused(p : Diffusion) : Bool !{} =
    let scored <- wiener_score(p, Upper, 0.5)
    case scored
        D.Err(O.InvalidParameters) =>
            return true
        _ =>
            return false

#! Each parameter check refuses on its own: a boundary of zero, a negative
#! boundary, a negative delay, an infinite drift and a bias of zero.
define parameter_ranges() : Bool !{} =
    let infinity <- M.inf()
    let accepted <- parameters_refused({boundary = 1.0, delay = 0.2, bias = 0.5, drift = 0.0})
    let flat <- parameters_refused({boundary = 0.0, delay = 0.2, bias = 0.5, drift = 0.0})
    let negative <- parameters_refused({boundary = -1.0, delay = 0.2, bias = 0.5, drift = 0.0})
    let early <- parameters_refused({boundary = 1.0, delay = -0.1, bias = 0.5, drift = 0.0})
    let unbounded <- parameters_refused({boundary = 1.0, delay = 0.2, bias = 0.5, drift = infinity})
    let lower <- parameters_refused({boundary = 1.0, delay = 0.2, bias = 0.0, drift = 0.0})
    return not accepted && flat && negative && early && unbounded && lower

test "each parameter out of range is refused on its own" [numbers=float64] =
    expect parameter_ranges()

#! The limits of each range are refused on their own as well: a bias above
#! one and below zero, an infinite boundary separation, an infinite delay,
#! and a boundary, delay, bias or drift that is not a number.
define parameter_limits() : Bool !{} =
    let infinity <- M.inf()
    let undefined <- M.nan()
    let upper <- parameters_refused({boundary = 1.0, delay = 0.2, bias = 1.5, drift = 0.0})
    let below <- parameters_refused({boundary = 1.0, delay = 0.2, bias = -0.5, drift = 0.0})
    let wide <- parameters_refused({boundary = infinity, delay = 0.2, bias = 0.5, drift = 0.0})
    let late <- parameters_refused({boundary = 1.0, delay = infinity, bias = 0.5, drift = 0.0})
    let boundary <- parameters_refused({boundary = undefined, delay = 0.2, bias = 0.5, drift = 0.0})
    let delay <- parameters_refused({boundary = 1.0, delay = undefined, bias = 0.5, drift = 0.0})
    let bias <- parameters_refused({boundary = 1.0, delay = 0.2, bias = undefined, drift = 0.0})
    let drift <- parameters_refused({boundary = 1.0, delay = 0.2, bias = 0.5, drift = undefined})
    return upper && below && wide && late && boundary && delay && bias && drift

test "biases outside the unit interval, infinite separations and delays, and parameters that are not numbers are refused" [numbers=float64] =
    expect parameter_limits()

```

## References

- Brown, S. D., & Heathcote, A. (2008). The simplest complete model of choice response time: Linear ballistic accumulation. *Cognitive Psychology*, 57(3), 153–178. [doi:10.1016/j.cogpsych.2007.12.002](https://doi.org/10.1016/j.cogpsych.2007.12.002)
- Navarro, D. J., & Fuss, I. G. (2009). Fast and accurate calculations for first-passage times in Wiener diffusion models. *Journal of Mathematical Psychology*, 53(4), 222–230. [doi:10.1016/j.jmp.2009.02.003](https://doi.org/10.1016/j.jmp.2009.02.003)
- Ratcliff, R. (1978). A theory of memory retrieval. *Psychological Review*, 85(2), 59–108. [doi:10.1037/0033-295X.85.2.59](https://doi.org/10.1037/0033-295X.85.2.59)
