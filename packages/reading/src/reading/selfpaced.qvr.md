---
title: "Self-paced reading"
description: "Onset times of regions as sums of button-press intervals, lower-bounded reading times for trials that reach a deadline, and the likelihood of a trial under a latency law."
---

In self-paced reading, a person presses a button to reveal each region of a text, and the time between presses is the measurement (e.g. [Just et al., 1982, pp. 229–230](https://doi.org/10.1037/0096-3445.111.2.228)). The times at which the regions appear are thus determined by the person's own responses, and they must be computed from those responses. A response that does not arrive before a deadline gives only a lower bound on the reading time, and a likelihood for the trial must treat that region differently from the others.

This module states how the onset times follow from the reading times, represents a reading time that reached a deadline, and scores the reading times of one trial under a law of latencies.

## Onset times

If region $j$ is shown for a time $d_j$, then region $i$ appears at

$$t_i = \sum_{j < i} d_j$$

after the start of the trial, so that the first region appears at time zero. These times are needed to relate the presentation to anything else recorded on the same clock, such as brain activity.

`cumulative` of [`clocks.grids`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/clocks/src/clocks/grids.qvr.md) computes them. Given a start time and the durations, it places the regions, numbered from zero, on a metric clock, and it refuses a start that is not finite and a duration that is not positive and finite. The first test below reads the onsets of two regions from such a placement.

## Deadlines

If a trial has a deadline and the person has not responded by then, the reading time is known only to be at least the deadline. `timeout` represents this as the lower bound `C.AtLeast`, which [`chronometry`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/chronometry/src/chronometry.qvr.md) scores with the probability of a longer time. The deadline is also the time for which the region was shown, and so it counts toward the onsets of the regions after it. `timeout` has no effect and no failure case.

The block below holds the imports of the module and defines `timeout`.

```qvr
import std.weights as weights
import chronometry as C
import chronometry.events as E
import chronometry.laws as Latency
import clocks as Cl
import clocks.grids as G
import observation as O
import std.data as D
import std.math as M

export define timeout(deadline : Real) : C.Duration !{} =
    return C.AtLeast(deadline)
```

## The likelihood of a trial

Let $f$ and $F$ be the density and the distribution function of a law of reading times, and let $c_i$ be the status of region $i$, which is zero when the reading time $d_i$ was observed and one when the deadline passed at $d_i$. With the regions independent under the one law, the log likelihood of the trial is

$$\sum_{i\,:\,c_i = 0} \log f(d_i) \;+ \sum_{i\,:\,c_i = 1} \log\big(1 - F(d_i)\big).$$

`trial[Region](law, times, status)` states this likelihood as a program, which observes the time of every region from the law value `law` under the censoring status of the region and returns the times that it observed. The weight of the program is thus the log likelihood above.

`trial_score[Region](L, parameters, times, status)` takes the law as a module `L` that satisfies the `LatencyLaw` signature of `chronometry`, together with a record of its parameters. It validates its arguments, builds the law value `L.law(parameters)` and returns the weight of `trial`, which the private `weighed` reads with the `weigh` handler of `std.weights`. The type checker establishes that `parameters` has the type `L.Params` and that the times and the statuses range over the same regions.

The program validates nothing. `trial_score` returns a `D.Result` whose error cases are the `O.Problem` values of [`observation`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/observation), and it has the empty effect row. It returns `D.Err(O.InvalidParameters)` unless `L.valid` accepts the parameters, and it then returns `D.Err(O.InvalidObservation)` unless every time is positive and finite and every status is 0 or 1.

```qvr
#! One trial: the reading time of each region is a draw from the law, and a
#! region whose deadline passed (`status` 1) is right-censored there. The
#! program returns the observed reading times.
export program trial[Region : Nat](
    law : Sampleable[Real], times : Real[Fin Region], status : Int[Fin Region],
) : Region -> Real 1
    observe times : Region <- law [cens=status]
    return times

#! The log likelihood of one trial under the law `L` with `parameters`.
#! The parameters are refused if `L` does not accept them, and the trial if
#! a time is not positive and finite or a status is neither 0 nor 1.
export define trial_score[Region : Nat](
    module L : C.LatencyLaw, parameters : L.Params, times : Real[Fin Region], status : Int[Fin Region],
) : D.Result[O.Problem, Real] !{} =
    let valid <- L.valid(parameters)
    let admissible <- traverse(times, time -> C.positive(time))
    let timed = sum(real(admissible)) == real(length(times))
    let coded = sum(real(status < 0) + real(status > 1)) == 0.0
    if not valid then
        return D.Err(O.InvalidParameters)
    else
        if not timed || not coded then
            return D.Err(O.InvalidObservation)
        else
            let law <- L.law(parameters)
            let run <- weighed[Region](law, times, status)
            return D.Ok(weight_value(run[1]))

define weighed[Region : Nat](
    law : Sampleable[Real], times : Real[Fin Region], status : Int[Fin Region],
) : Real[Fin Region] * LogWeight !{} =
    handle score with weights.weigh in
        trial[Region](law, times, status)
```

## Example

The first test below places two regions that were shown for 0.3 and 0.4 on a presentation clock in seconds with `G.cumulative`, from a start of zero, and reads their onsets with `G.placed`. The first appears at 0, which the test compares exactly, and the second at 0.3, which it compares to within $10^{-12}$ in double precision. The second test checks that `timeout(2.5)` is the lower bound `C.AtLeast(2.5)`.

The third test scores a trial of three regions under the standard log-normal law of [`chronometry.laws`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/chronometry/src/chronometry/laws.qvr.md), with every time equal to 1 and the last two regions at their deadline. The density of that law at 1 is $1/\sqrt{2\pi}$ and its survival probability there is $1/2$, and so the score is $-\tfrac12\log 2\pi + 2\log\tfrac12 = -2.305232894324563$, which the test requires to within $10^{-12}$.

The fourth test reads the value of `trial` through the private `weighed`. For the times 0.4 and 1.7, the second at its deadline, the program must return those two times.

The property ties the program to the score of one latency in `chronometry.events`. For the times 0.4 and 1.7 under a log-normal law with $\mu = 0.1$ and $\sigma = 0.6$, and for each of the four assignments of the statuses zero and one to the two regions, `trial_score` must equal the sum of the two scores that `E.score` gives to `C.Time` or to `timeout` of the same times, to within $10^{-12}$. The property thus supports the agreement for these two times and this law, and it does not vary them.

The last test checks the refusals for a trial of two regions. A spread of zero is reported as `InvalidParameters`, even when a time is also invalid. Under valid parameters, a time of zero, an infinite time and a status of 2 are each reported as `InvalidObservation`.

```qvr
family Presentation : Type
    constructor Presentation : Presentation

family Shown : Type
    constructor Shown : Shown

#! The onsets of two regions shown for 0.3 and 0.4, placed on a presentation
#! clock in seconds from the start of the trial.
define reveal_fixture() : Bool !{} =
    let run : Cl.Run = {session = "session", run = "trial-1"}
    let regions = Cl.OrdinalClock(Shown, run, "regions")
    let presentation = Cl.MetricClock(Presentation, run, "presentation", 1.0)
    let onsets <- G.cumulative[Shown, Presentation, 2](regions, presentation, 0.0, [0.3, 0.4])
    case onsets
        D.Ok(placed) =>
            let first <- G.placed[Shown, Presentation](placed, Cl.Tick[Shown](0))
            let second <- G.placed[Shown, Presentation](placed, Cl.Tick[Shown](1))
            case (first, second)
                (D.Ok(a), D.Ok(b)) =>
                    return a == 0.0 && abs(b - 0.3) < 1e-12
                _ =>
                    return false
        D.Err(_) =>
            return false

test "the next region becomes available after the current dwell" [numbers=float64] =
    expect reveal_fixture()

define timeout_fixture() : Bool !{} =
    let bound <- timeout(2.5)
    case bound
        C.AtLeast(deadline) =>
            return deadline == 2.5
        _ =>
            return false

test "a deadline is a lower bound on the reading time" [numbers=float64] =
    expect timeout_fixture()

define trial_fixture() : Real !{} =
    let scored <- trial_score[3](Latency.LogNormalLaw, {mu = 0.0, sigma = 1.0}, [1.0, 1.0, 1.0], [0, 1, 1])
    case scored
        D.Ok(value) =>
            return value
        D.Err(_) =>
            let never <- M.inf()
            return 0.0 - never

test "a trial whose last two regions reach the deadline scores one density and two survivals" [numbers=float64] =
    expect trial_fixture() == -2.305232894324563 within 1e-12

#! The value the trial program returns for the times 0.4 and 1.7, the second
#! at its deadline.
define trial_returns() : Bool !{} =
    let run <- weighed[2](LogNormal(loc=0.1, scale=0.6), [0.4, 1.7], [0, 1])
    let returned = run[0]
    return returned[0] == 0.4 && returned[1] == 1.7

test "the trial program returns the observed reading times" [numbers=float64] =
    expect trial_returns()

define trial_tie(first : Int, second : Int) : Bool !{} =
    let times = [0.4, 1.7]
    let status = [first, second]
    let program_score <- trial_score[2](Latency.LogNormalLaw, {mu = 0.1, sigma = 0.6}, times, status)
    let one_duration <- region_duration(times[0], first)
    let two_duration <- region_duration(times[1], second)
    let one <- E.score(Latency.LogNormalLaw, {mu = 0.1, sigma = 0.6}, one_duration)
    let two <- E.score(Latency.LogNormalLaw, {mu = 0.1, sigma = 0.6}, two_duration)
    case (program_score, one, two)
        (D.Ok(total), D.Ok(a), D.Ok(b)) =>
            return abs(total - a - b) < 1e-12
        _ =>
            return false

define region_duration(time : Real, status : Int) : C.Duration !{} =
    if status == 1 then
        timeout(time)
    else
        return C.Time(time)

property "the trial program scores each region as chronometry scores its time or its timeout" [numbers=float64] forall (first : Int in [0, 1], second : Int in [0, 1]) =
    expect trial_tie(first, second)

#! Whether a trial of two regions is refused with the given problem.
define refused_with(parameters : Latency.LogNormalLaw.Params, times : Real[Fin 2], status : Int[Fin 2], parameters_first : Bool) : Bool !{} =
    let scored <- trial_score[2](Latency.LogNormalLaw, parameters, times, status)
    case scored
        D.Err(O.InvalidParameters) =>
            return parameters_first
        D.Err(O.InvalidObservation) =>
            return not parameters_first
        _ =>
            return false

#! Refusals: a zero spread, which is refused before the observations even
#! when a time is also invalid; a nonpositive time; an infinite time; and a
#! status that is neither 0 nor 1.
define trial_refusals() : Bool !{} =
    let infinity <- M.inf()
    let spread <- refused_with({mu = 0.0, sigma = 0.0}, [-1.0, 1.0], [0, 0], true)
    let negative <- refused_with({mu = 0.0, sigma = 1.0}, [0.0, 1.0], [0, 0], false)
    let unbounded <- refused_with({mu = 0.0, sigma = 1.0}, [1.0, infinity], [0, 1], false)
    let uncoded <- refused_with({mu = 0.0, sigma = 1.0}, [1.0, 1.0], [0, 2], false)
    return spread && negative && unbounded && uncoded

test "a trial is refused for invalid parameters before invalid times or statuses" [numbers=float64] =
    expect trial_refusals()
```

## References

- Just, M. A., Carpenter, P. A., & Woolley, J. D. (1982). Paradigms and processes in reading comprehension. *Journal of Experimental Psychology: General*, 111(2), 228–238. [doi:10.1037/0096-3445.111.2.228](https://doi.org/10.1037/0096-3445.111.2.228)
