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
import reading as R
import std.data as D
import std.math as M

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
    LogNormalFixations.fixation_score[Location](logits, selected, duration, {mu = log_mean, sigma = log_sd})
```

```qvr
object Fixation : FinSet 1

export record Recorded {time : Real, status : Int, upper : Real}

#! A missing duration is recorded as the certain event that it is at most
#! +inf, which has log probability zero under every law.
export define recorded(duration : C.Duration) : Recorded !{} =
    let infinity <- M.inf()
    case duration
        C.Time(time) =>
            return {time = time, status = 0, upper = 0.0}
        C.AtLeast(time) =>
            return {time = time, status = 1, upper = 0.0}
        C.AtMost(time) =>
            return {time = time, status = -1, upper = 0.0}
        C.Between(low, high) =>
            return {time = low, status = 2, upper = high}
        C.Missing =>
            return {time = infinity, status = -1, upper = 0.0}

define duration_problem(module L : C.LatencyLaw, parameters : L.Params, duration : C.Duration) : D.Option[O.Problem] !{} =
    let valid <- L.valid(parameters)
    if valid then
        case duration
            C.Missing =>
                return D.None
            C.Between(low, high) =>
                let positive_low <- C.positive(low)
                let positive_high <- C.positive(high)
                if positive_low && positive_high && high > low then
                    return D.None
                else
                    return D.Some(O.InvalidObservation)
            C.Time(time) =>
                point_problem(time)
            C.AtLeast(time) =>
                point_problem(time)
            C.AtMost(time) =>
                point_problem(time)
    else
        return D.Some(O.InvalidParameters)

define point_problem(time : Real) : D.Option[O.Problem] !{} =
    let admissible <- C.positive(time)
    if admissible then
        return D.None
    else
        return D.Some(O.InvalidObservation)

define location_problem[Location : Nat](logits : Real[Fin Location], selected : Int) : D.Option[O.Problem] !{} =
    if selected < 0 || selected >= length(logits) then
        return D.Some(O.InvalidObservation)
    else
        let infinity <- M.inf()
        if sum(select(logits < infinity, 0, 1)) > 0 then
            return D.Some(O.InvalidParameters)
        else
            if logsumexp(logits) > -infinity then
                return D.None
            else
                return D.Some(O.NoAlternatives)

export module Fixations(L : C.LatencyLaw)
    export program fixation[Location : Nat](
        parameters : L.Params, logits : Real[Fin Location], selected : Int,
        duration : Real, status : Int, upper : Real,
    ) : Fixation -> Fixation
        observe selected <- Categorical(logits=logits)
        let law <- L.law(parameters)
        observe duration <- law [cens=status, cens_upper=upper]
        return duration

    export define fixation_score[Location : Nat](
        logits : Real[Fin Location], selected : Int, duration : C.Duration, parameters : L.Params,
    ) : D.Result[O.Problem, Real] !{} =
        let time_problem <- duration_problem(L, parameters, duration)
        let place_problem <- location_problem[Location](logits, selected)
        case (time_problem, place_problem)
            (D.Some(problem), _) =>
                return D.Err(problem)
            (_, D.Some(problem)) =>
                return D.Err(problem)
            (D.None, D.None) =>
                let event <- recorded(duration)
                let run <- weighed[Location](parameters, logits, selected, event)
                return D.Ok(run[1])

    define weighed[Location : Nat](
        parameters : L.Params, logits : Real[Fin Location], selected : Int, event : Recorded,
    ) : Real * Real !{} =
        handle score with R.weigh[Real](0.0) in
            fixation[Location](parameters, logits, selected, event.time, event.status, event.upper)

export module LogNormalFixations = Fixations(Latency.LogNormalLaw)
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

```qvr
define law_tie(kind : Int, place : Int, scale : Int) : Bool !{} =
    let duration <- duration_case(kind)
    let offered = [0.0, 1.5, -0.5]
    let sigma = 0.5 * real(scale)
    let generic <- fixation[3](Latency.LogNormalLaw, offered, place, duration, {mu = 0.2, sigma = sigma})
    let stated <- LogNormalFixations.fixation_score[3](offered, place, duration, {mu = 0.2, sigma = sigma})
    let exgaussian <- fixation[3](Latency.ExGaussianLaw, offered, place, duration, {mu = 0.2, sigma = sigma, tau = 0.3})
    let exgaussian_stated <- ExGaussianFixations.fixation_score[3](offered, place, duration, {mu = 0.2, sigma = sigma, tau = 0.3})
    let first <- same_result(generic, stated)
    let second <- same_result(exgaussian, exgaussian_stated)
    return first && second

define same_result(left : D.Result[O.Problem, Real], right : D.Result[O.Problem, Real]) : Bool !{} =
    case (left, right)
        (D.Ok(a), D.Ok(b)) =>
            return abs(a - b) < 1e-12
        (D.Err(O.InvalidParameters), D.Err(O.InvalidParameters)) =>
            return true
        (D.Err(O.InvalidObservation), D.Err(O.InvalidObservation)) =>
            return true
        _ =>
            return false

define duration_case(kind : Int) : C.Duration !{} =
    if kind == 0 then
        return C.Time(0.7)
    else
        if kind == 1 then
            return C.AtLeast(1.3)
        else
            if kind == 2 then
                return C.AtMost(0.4)
            else
                if kind == 3 then
                    return C.Between(0.5, 2.0)
                else
                    if kind == 4 then
                        return C.Missing
                    else
                        return C.Time(-1.0)

module ExGaussianFixations = Fixations(Latency.ExGaussianLaw)

property "the fixation program's weight is the generic score, refusals included" [numbers=float64] forall (kind : Int in [0, 1, 2, 3, 4, 5], place : Int in [0, 2, 3], scale : Int in [0, 1, 3]) =
    expect law_tie(kind, place, scale)
```
