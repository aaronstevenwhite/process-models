---
title: "Where and when the eyes move"
description: "Joint log likelihood of where a fixation lands and how long it lasts, with a location-dependent duration law."
---

A model of a scanpath must predict both where each fixation falls and how long it lasts. This module gives the likelihood of one fixation as the product of the two, where the distribution of the duration may depend on the location.

Let the candidate locations have scores $\eta_1, \ldots, \eta_K$, given as a vector. Given the predictors $x$, location $k$ is chosen and held for a time $d$ with log density

$$\log p(k, d \mid x) = \eta_k - \log \sum_{l} e^{\eta_l} + \log f(d \mid \theta_k).$$

The caller provides the parameters $\theta_k$ for the location that was chosen, and the density $f$ is any of the [laws of `chronometry`](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/chronometry/laws.qvr.md). `lognormal_fixation` fixes $f$ as log-normal. If the duration is missing, only the location contributes, and if it is a lower bound, $f$ is replaced by the probability of a longer duration.

One of the candidates can represent the end of the trial, so that the number of fixations is also part of the model. The log likelihood of a scanpath is then the sum over its fixations, with scores that may depend on the ones before.

```qvr
import chronometry as C
import chronometry.choice as Choice
import chronometry.events as E
import chronometry.laws as Latency
import observation as O
import std.data as D

export define fixation[Location : Nat](
    module L : C.LatencyLaw, logits : Real[Fin Location], selected : Int, duration : C.Duration,
    parameters : L.Params,
) : D.Result[O.Problem, Real] !{} =
    let time_score <- E.score(L, parameters, duration)
    let choice_score <- Choice.choice[Location](logits, selected)
    case (time_score, choice_score)
        (D.Ok(time), D.Ok(position)) =>
            return D.Ok(time + position)
        (D.Err(problem), _) =>
            return D.Err(problem)
        (_, D.Err(problem)) =>
            return D.Err(problem)

export define lognormal_fixation[Location : Nat](
    logits : Real[Fin Location], selected : Int,
    duration : C.Duration, log_mean : Real, log_sd : Real,
) : D.Result[O.Problem, Real] !{} =
    fixation[Location](Latency.LogNormalLaw, logits, selected, duration, {mu = log_mean, sigma = log_sd})
```

## Example

With two equally likely locations, the location contributes $\log(1/2)$. A duration of 1 under the standard log-normal adds $-\tfrac12 \log 2\pi$, and a missing one adds nothing.

```qvr
define fixation_example() : Bool !{} =
    let offered = [0.0, 0.0]
    let missing <- lognormal_fixation[2](offered, 1, C.Missing, 0.0, 1.0)
    let exact <- lognormal_fixation[2](offered, 1, C.Time(1.0), 0.0, 1.0)
    case (missing, exact)
        (D.Ok(a), D.Ok(b)) =>
            return abs(a - log(0.5)) < 1e-12 && abs(b - a + 0.9189385332046727) < 1e-12
        _ =>
            return false

test "location and dwell time contribute separate factors" [numbers=float64] =
    expect fixation_example()
```
