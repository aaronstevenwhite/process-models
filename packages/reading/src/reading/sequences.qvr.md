---
title: "Where and when the eyes move"
description: "Joint log likelihood of where a fixation lands and how long it lasts, with a location-dependent duration law."
---

A model of a scanpath must predict both where each fixation falls and how long it lasts. This module gives the log likelihood of one fixation as the sum of a term for the location and a term for the duration, where the distribution of the duration may depend on the location.

## The likelihood of one fixation

Let the candidate locations have scores $\eta_1, \ldots, \eta_K$, given as a vector. Given the predictors $x$ from which the scores were computed, location $k$ is chosen and held for a time $d$ with log density

$$\log p(k, d \mid x) = \eta_k - \log \sum_{l} e^{\eta_l} + \log f(d \mid \theta_k).$$

The caller provides the parameters $\theta_k$ for the location that was chosen, and the density $f$ is any of the [laws of `chronometry`](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/src/chronometry/laws.qvr.md), passed to `fixation` as a module. `lognormal_fixation` fixes $f$ as log-normal, with `log_mean` and `log_sd` the mean and standard deviation of the logarithm of the duration.

The duration is a `C.Duration`. If it is missing, only the location contributes, and if it is a lower bound, $f$ is replaced by the probability of a longer duration. Both functions return a `D.Result`. When the duration term or the location term is refused by `chronometry`, the result is the `O.Problem` that it reported, and the problem of the duration term is returned when both are refused.

One of the candidates can represent the end of the trial, so that the number of fixations is also part of the model. The log likelihood of a scanpath is then the sum over its fixations, with scores that may depend on the fixations before.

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

The test below offers two equally likely locations, so the location contributes $\log(1/2)$. A duration of 1 under the standard log-normal adds $-\tfrac12 \log 2\pi$, and a missing duration adds nothing. Both values are compared to within $10^{-12}$ in double precision. The second test replaces the duration with the lower bound `C.AtLeast(1)`, which contributes the probability $1/2$ of a longer fixation, so that the score is $\log 0.25$. The third checks the refusals: a log standard deviation of zero is reported as `InvalidParameters`, a location outside the two offered as `InvalidObservation`, and the first of these when both occur.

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

define censored_example() : Bool !{} =
    let offered = [0.0, 0.0]
    let censored <- lognormal_fixation[2](offered, 1, C.AtLeast(1.0), 0.0, 1.0)
    case censored
        D.Ok(score) =>
            return abs(score - log(0.25)) < 1e-12
        D.Err(_) =>
            return false

test "a lower bound on the duration contributes the probability of a longer fixation" [numbers=float64] =
    expect censored_example()

define refused_example() : Bool !{} =
    let offered = [0.0, 0.0]
    let duration <- lognormal_fixation[2](offered, 1, C.Time(1.0), 0.0, 0.0)
    let location <- lognormal_fixation[2](offered, 2, C.Time(1.0), 0.0, 1.0)
    let both <- lognormal_fixation[2](offered, 2, C.Time(1.0), 0.0, 0.0)
    case (duration, location, both)
        (D.Err(O.InvalidParameters), D.Err(O.InvalidObservation), D.Err(O.InvalidParameters)) =>
            return true
        _ =>
            return false

test "a refused duration or location is reported, and the duration's problem comes first" [numbers=float64] =
    expect refused_example()
```
