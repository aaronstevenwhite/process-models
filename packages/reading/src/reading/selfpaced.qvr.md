---
title: "Self-paced reading"
description: "Onset times of regions computed from button-press intervals, and lower-bounded reading times for trials that reach a deadline."
---

In self-paced reading ([Just et al., 1982](https://doi.org/10.1037/0096-3445.111.2.228)), a person presses a button to reveal each region of a text, and the time between presses is the measurement. The times at which the regions appear are thus determined by the person's own responses, and they must be computed from those responses.

## Onset times

If region $j$ is shown for a time $d_j$, then region $i$ appears at

$$t_i = \sum_{j < i} d_j$$

after the start of the trial, so that the first region appears at time zero. `reveal_clock` returns these times in the unit of the intervals. They are needed to relate the presentation to anything else recorded on the same clock, such as brain activity.

## Deadlines

If a trial has a deadline and the person has not responded by then, the reading time is known only to be at least the deadline. `timeout` represents this as the lower bound `C.AtLeast`, which [`chronometry`](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/src/chronometry.qvr.md) scores with the probability of a longer time. Neither function has an effect or a failure case, and `reveal_clock` accepts a trial with no regions.

```qvr
import chronometry as C
import chronometry.events as E
import chronometry.laws as Latency
import reading as R
import std.data as D
import std.math as M

export define reveal_clock[Region : Nat](intervals : Real[Fin Region]) : Real[Fin Region] !{} =
    return cumsum(intervals) - intervals

export define timeout(deadline : Real) : C.Duration !{} =
    return C.AtLeast(deadline)
```

```qvr
#! One trial: the reading time of each region is a draw from the law, and a
#! region whose deadline passed (`status` 1) is right-censored there. The
#! program returns the onset of each region.
export module Trials(L : C.LatencyLaw)
    export program trial[Region : Nat](
        parameters : L.Params, times : Real[Fin Region], status : Int[Fin Region],
    ) : Region -> Region
        let law <- L.law(parameters)
        observe times : Region <- law [cens=status]
        let onsets <- reveal_clock(times)
        return onsets

    export define trial_score[Region : Nat](
        parameters : L.Params, times : Real[Fin Region], status : Int[Fin Region],
    ) : Real !{} =
        let run <- weighed[Region](parameters, times, status)
        return run[1]

    define weighed[Region : Nat](
        parameters : L.Params, times : Real[Fin Region], status : Int[Fin Region],
    ) : Real[Fin Region] * Real !{} =
        handle score with R.weigh[Real[Fin Region]](0.0) in
            trial[Region](parameters, times, status)

export module LogNormalTrials = Trials(Latency.LogNormalLaw)
```

## Example

The test below reveals two regions that were shown for 0.3 and 0.4. The first appears at 0, which the test compares exactly, and the second at 0.3, which it compares to within $10^{-12}$ in double precision. The second test checks that `timeout(2.5)` is the lower bound `C.AtLeast(2.5)`.

```qvr
define reveal_fixture() : Bool !{} =
    let reveal <- reveal_clock[2]([0.3, 0.4])
    return reveal[0] == 0.0 && abs(reveal[1] - 0.3) < 1e-12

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
    LogNormalTrials.trial_score[3]({mu = 0.0, sigma = 1.0}, [1.0, 1.0, 1.0], [0, 1, 1])

test "a trial whose last two regions reach the deadline scores one density and two survivals" [numbers=float64] =
    expect trial_fixture() == -2.305232894324563 within 1e-12

define trial_tie(first : Int, second : Int) : Bool !{} =
    let times = [0.4, 1.7]
    let status = [first, second]
    let program_score <- LogNormalTrials.trial_score[2]({mu = 0.1, sigma = 0.6}, times, status)
    let one <- region_score(times[0], first)
    let two <- region_score(times[1], second)
    return abs(program_score - one - two) < 1e-12

define region_score(time : Real, status : Int) : Real !{} =
    let duration <- region_duration(time, status)
    let scored <- E.score(Latency.LogNormalLaw, {mu = 0.1, sigma = 0.6}, duration)
    case scored
        D.Ok(value) =>
            return value
        D.Err(_) =>
            let nothing <- M.nan()
            return nothing

define region_duration(time : Real, status : Int) : C.Duration !{} =
    if status == 1 then
        timeout(time)
    else
        return C.Time(time)

property "the trial program scores each region as chronometry scores its time or its timeout" [numbers=float64] forall (first : Int in [0, 1], second : Int in [0, 1]) =
    expect trial_tie(first, second)
```

## References

- Just, M. A., Carpenter, P. A., & Woolley, J. D. (1982). Paradigms and processes in reading comprehension. *Journal of Experimental Psychology: General*, 111(2), 228–238. [doi:10.1037/0096-3445.111.2.228](https://doi.org/10.1037/0096-3445.111.2.228)
