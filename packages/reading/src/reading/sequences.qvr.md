---
title: "Where and when the eyes move"
description: "Joint log likelihood of where a fixation lands and how long it lasts, with a location-dependent duration law."
---

A model of a scanpath must predict both where each fixation falls and how long it lasts. This module gives the log likelihood of one fixation as the sum of a term for the location and a term for the duration, where the distribution of the duration may depend on the location.

## The likelihood of one fixation

Let the candidate locations have scores $\eta_1, \ldots, \eta_K$, given as a vector. Given the predictors $x$ from which the scores were computed, location $k$ is chosen and held for a time $d$ with log density

$$\log p(k, d \mid x) = \eta_k - \log \sum_{l} e^{\eta_l} + \log f(d \mid \theta_k).$$

The caller provides the parameters $\theta_k$ for the location that was chosen, and the density $f$ is that of any of the [laws of `chronometry`](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/src/chronometry/laws.qvr.md), or of any other module with the `LatencyLaw` signature of that package.

One of the candidates can represent the end of the trial, so that the number of fixations is also part of the model. The log likelihood of a scanpath is then the sum over its fixations, with scores that may depend on the fixations before.

### The programs

The module states the fixation as a program over a law value. `fixation[Location](law, logits, selected, duration, status, upper)` observes the location `selected` from a categorical distribution whose logits are the scores, and it observes the duration from `law` under a censoring status. The status is 0 for an exact duration, 1 for a lower bound, $-1$ for an upper bound and 2 for an interval from `duration` to `upper`, which is read for intervals only. The weight of the program is thus the log density above, with $f$ replaced by the probability of the recorded event when the duration is censored.

`placement[Location](logits, selected)` is the fixation whose duration was not recorded, and it observes the location alone, so that only the location contributes to its weight. Both are programs into the one-point object `Fixation`, and each returns the point of that object, which carries no information. Neither program validates its arguments.

### The scores

`fixation_score[Location](L, logits, selected, duration, parameters)` is the validated score, which takes the law as a module `L` with the `LatencyLaw` signature, the parameters as a value of `L.Params`, and the duration as a `C.Duration`. It returns the weight of `fixation` at the law value `L.law(parameters)`, or the weight of `placement` when the duration is `C.Missing`, and it reads each weight with the `weigh` handler of `std.weights`. `lognormal_fixation` fixes the law as `LogNormalLaw`, with `log_mean` and `log_sd` the mean and standard deviation of the logarithm of the duration.

A missing duration thus leaves only the term for the location, and a lower bound replaces $f$ by the probability of a longer duration. `recorded` gives the translation from a `C.Duration` to the time, status and upper limit that `fixation` takes, as a `Recorded` record, and it returns `D.None` for a missing duration.

Both scores return a `D.Result` whose error cases are the `O.Problem` values of [`observation`](https://github.com/quivers-dev/timeseries/tree/main/packages/observation), and both have the empty effect row. Before it runs a program, `fixation_score` asks `chronometry` to score the duration with `E.score` and the location with `Choice.choice`, and it returns the problem that either reports. The problem of the duration term is returned when both are refused. The type checker establishes that `parameters` belongs to the law that was passed, while the position of `selected` among the candidates is checked when the score runs.

The block below defines the two programs, the two scores, and `Recorded` with `recorded`. The private `weighed` and `placed` run the programs under the handler.

```qvr
import std.weights as weights
import chronometry as C
import chronometry.choice as Choice
import chronometry.events as E
import chronometry.laws as Latency
import observation as O
import std.data as D

#! The one-point object: a program into it has one value, and what it
#! says of a fixation is the weight it puts on it.
object Fixation : FinSet 1

#! The fixation as a program over any law of durations: the location is
#! observed from the softmax of the scores, and the duration from the law,
#! censored as `status` says (0 exact, 1 at least, -1 at most, 2 between it
#! and `upper`).
export program fixation[Location : Nat](
    law : Sampleable[Real], logits : Real[Fin Location], selected : Int,
    duration : Real, status : Int, upper : Real,
) : Fixation -> Fixation
    observe selected <- Categorical(logits=logits)
    observe duration <- law [cens=status, cens_upper=upper]
    let point = 0
    return point

#! A fixation whose duration was not recorded: only its location is observed.
export program placement[Location : Nat](logits : Real[Fin Location], selected : Int) : Fixation -> Fixation
    observe selected <- Categorical(logits=logits)
    let point = 0
    return point

#! The score of one fixation under the law `L` with `parameters`. The
#! refusals are chronometry's: those of `E.score` for the duration, then
#! those of `Choice.choice` for the location.
export define fixation_score[Location : Nat](
    module L : C.LatencyLaw, logits : Real[Fin Location], selected : Int, duration : C.Duration,
    parameters : L.Params,
) : D.Result[O.Problem, Real] !{} =
    let time_score <- E.score(L, parameters, duration)
    let choice_score <- Choice.choice[Location](logits, selected)
    case (time_score, choice_score)
        (D.Err(problem), _) =>
            return D.Err(problem)
        (_, D.Err(problem)) =>
            return D.Err(problem)
        _ =>
            let law <- L.law(parameters)
            let event <- recorded(duration)
            case event
                D.Some(observed) =>
                    let run <- weighed[Location](law, logits, selected, observed)
                    return D.Ok(weight_value(run[1]))
                D.None =>
                    let run <- placed[Location](logits, selected)
                    return D.Ok(weight_value(run[1]))

export define lognormal_fixation[Location : Nat](
    logits : Real[Fin Location], selected : Int,
    duration : C.Duration, log_mean : Real, log_sd : Real,
) : D.Result[O.Problem, Real] !{} =
    fixation_score[Location](Latency.LogNormalLaw, logits, selected, duration, {mu = log_mean, sigma = log_sd})

export record Recorded {time : Real, status : Int, upper : Real}

#! The censoring of a recorded duration, or none when it was not recorded.
export define recorded(duration : C.Duration) : D.Option[Recorded] !{} =
    case duration
        C.Time(time) =>
            return D.Some({time = time, status = 0, upper = 0.0})
        C.AtLeast(time) =>
            return D.Some({time = time, status = 1, upper = 0.0})
        C.AtMost(time) =>
            return D.Some({time = time, status = -1, upper = 0.0})
        C.Between(low, high) =>
            return D.Some({time = low, status = 2, upper = high})
        C.Missing =>
            return D.None

define weighed[Location : Nat](
    law : Sampleable[Real], logits : Real[Fin Location], selected : Int, event : Recorded,
) : Int * LogWeight !{} =
    handle score with weights.weigh in
        fixation[Location](law, logits, selected, event.time, event.status, event.upper)

define placed[Location : Nat](logits : Real[Fin Location], selected : Int) : Int * LogWeight !{} =
    handle score with weights.weigh in
        placement[Location](logits, selected)
```

## Example

The first test below offers two equally likely locations, so the location contributes $\log(1/2)$. A duration of 1 under the standard log-normal adds $-\tfrac12 \log 2\pi$, and a missing duration adds nothing. Both values are compared to within $10^{-12}$ in double precision.

The second test replaces the duration with the lower bound `C.AtLeast(1)`, which contributes the probability $1/2$ of a longer fixation, so that the score is $\log 0.25$. The third checks the refusals: a log standard deviation of zero is reported as `InvalidParameters`, a location outside the two offered as `InvalidObservation`, and the first of these when both occur.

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

The property in the block below ties the programs to the closed forms of `chronometry`. Over three candidate locations with scores $(0, 1.5, -0.5)$, it requires `fixation_score` to equal the sum of `E.score` for the duration and `Choice.choice` for the location to within $10^{-12}$, under both `LogNormalLaw` and `ExGaussianLaw`, and to report an `InvalidParameters` or `InvalidObservation` problem wherever one of the two reports it.

The 54 cases cross six durations, three locations and three values of $\sigma$. The durations are an exact time, a lower bound, an upper bound, an interval, a missing duration and the invalid time $-1$. The locations are the first candidate, the last, and the position 3, which is outside the candidates, and $\sigma$ is 0, which is invalid, 0.5 or 1.5. The property thus supports the agreement at these cases, for these two laws.

```qvr
#! Ties the programs to chronometry's closed forms: the score under each law
#! is `E.score` of the duration plus `Choice.choice` of the location.
define law_tie(kind : Int, place : Int, scale : Int) : Bool !{} =
    let duration <- duration_case(kind)
    let offered = [0.0, 1.5, -0.5]
    let sigma = 0.5 * real(scale)
    let lognormal <- fixation_score[3](Latency.LogNormalLaw, offered, place, duration, {mu = 0.2, sigma = sigma})
    let lognormal_time <- E.score(Latency.LogNormalLaw, {mu = 0.2, sigma = sigma}, duration)
    let exgaussian <- fixation_score[3](Latency.ExGaussianLaw, offered, place, duration, {mu = 0.2, sigma = sigma, tau = 0.3})
    let exgaussian_time <- E.score(Latency.ExGaussianLaw, {mu = 0.2, sigma = sigma, tau = 0.3}, duration)
    let position <- Choice.choice[3](offered, place)
    let first <- same_result(lognormal, lognormal_time, position)
    let second <- same_result(exgaussian, exgaussian_time, position)
    return first && second

define same_result(
    program_score : D.Result[O.Problem, Real], time : D.Result[O.Problem, Real], position : D.Result[O.Problem, Real],
) : Bool !{} =
    case (program_score, time, position)
        (D.Ok(a), D.Ok(b), D.Ok(c)) =>
            return abs(a - b - c) < 1e-12
        (D.Err(O.InvalidParameters), D.Err(O.InvalidParameters), _) =>
            return true
        (D.Err(O.InvalidObservation), D.Err(O.InvalidObservation), _) =>
            return true
        (D.Err(O.InvalidObservation), D.Ok(_), D.Err(O.InvalidObservation)) =>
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

property "the fixation program's weight is chronometry's duration score plus its location score, refusals included" [numbers=float64] forall (kind : Int in [0, 1, 2, 3, 4, 5], place : Int in [0, 2, 3], scale : Int in [0, 1, 3]) =
    expect law_tie(kind, place, scale)
```
