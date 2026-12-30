---
title: "Measures derived from fixations"
description: "First fixation, gaze duration, go-past, selective go-past, and total time for a region, with nonoverlapping increments of these measures."
---

A study of reading needs to know how long a reader spent on a region and how much of that time was rereading. A recording of eye movements gives a scanpath, that is, the sequence of fixations with their locations and durations. Analyses of reading usually summarize the scanpath by a few measures for each region (see [Rayner, 1998](https://doi.org/10.1037/0033-2909.124.3.372), for a review), which differ in how much of the rereading they include. This module computes those measures for a target region, together with a decomposition of them into parts that do not overlap.

## The measures

A `Fixation` has a region and a duration. Regions are numbered in reading order, as in [`reading`](../reading.qvr.md), so that a region with a larger number than the target $r$ lies beyond it. The durations may be in any unit, and every measure is returned in that unit.

The first pass on $r$ begins at the first fixation on $r$, provided that no region beyond $r$ has been fixated before it. If one has, the region was skipped on the first pass, and no later fixation on it starts a first pass. The table below defines the five durations in terms of the first pass.

| Measure | Includes |
|---|---|
| first fixation | the first fixation on $r$ |
| gaze duration | all fixations on $r$ until the eyes first leave it |
| go-past time | all fixations, on any region, until the eyes first move beyond $r$ |
| selective go-past time | the fixations on $r$ within the go-past interval |
| total time | all fixations on $r$ in the trial |

`measures[Step](fixations, target)` returns the first four as values of the `Duration` type of [`chronometry`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/chronometry/src/chronometry.qvr.md), which the module imports as `C`, and the total time as a real number. All four are `C.Missing` for a region that was skipped, while the total time is then the time spent on later visits, or zero when there are none.

When a trial ends before the eyes move beyond $r$, the go-past time and the selective go-past time are known only to be at least the time so far, and each is returned as the lower bound `C.AtLeast`. The gaze duration is likewise a lower bound when the trial ends before the eyes leave $r$ on the first pass, since we define it over the fixations made before the eyes move off the region. A complete measure is returned as the exact time `C.Time`.

`measures` also returns two facts about regressions. The count `regressions_in` is the number of fixations on $r$ whose preceding fixation was on a region beyond $r$, whether or not $r$ was skipped on the first pass. The flag `first_pass_regression` states whether the eyes went to an earlier region when they first left $r$.

## Increments

The measures overlap, and so models fit to each of them separately count some fixations more than once. `increments[Step](fixations, target)` gives five nonnegative parts that do not overlap and from which the measures are sums:

$$
\begin{aligned}
\text{gaze} &= \text{first} + \text{rest of gaze}\\
\text{selective} &= \text{gaze} + \text{returns to } r \text{ before advancing}\\
\text{go-past} &= \text{selective} + \text{earlier regions before advancing}\\
\text{total} &= \text{selective} + \text{returns to } r \text{ after advancing.}
\end{aligned}
$$

The fields of `Increments` hold the parts in the order `first`, `rest_of_gaze`, `target_returns_before_advance`, `earlier_before_advance` and `target_returns_after_advance`. The flag `advanced` states whether the eyes moved beyond $r$ before the trial ended. When it is false, the sum for the go-past time is the lower bound that `measures` returns.

`increments` returns `D.None` for a region that was skipped on the first pass, and so the time of later visits to a skipped region is available only as the total time of `measures`.

## Computing the measures

Every measure is a function of one pass over the fixations in temporal order. The pass keeps a small state: whether the first pass on $r$ has started, whether the eyes have moved beyond $r$, whether they have left it, the region fixated last, and the running sums. `advance` updates this state with one fixation, and `summarize` folds it along a tensor of fixations.

The region fixated last decides whether an entry into $r$ comes from a region beyond it and thus counts as a regression into $r$. A fold returns only the final state, which is all that the measures need. A scan with the same step would give the state after each fixation, for an analysis that needs the measures as the trial unfolds.

Both exported functions take the number of fixations `Step` as a static dimension, and neither has an effect or a failure case. A fixation with a negative duration is summed like any other, and so the parts are nonnegative only when the durations are.

The block below defines the three exported records, the private state and its step, and the two exported functions. The private `bounded` returns an elapsed time as `C.Time` when its measure is complete and as `C.AtLeast` otherwise, and `measures` applies it to the gaze duration and to the two go-past times.

```qvr
import chronometry as C
import std.data as D

export record Fixation {region : Int, duration : Real}
export record Measures { first_fixation : C.Duration, gaze : C.Duration, go_past : C.Duration, selective_go_past : C.Duration, total : Real, regressions_in : Int, first_pass_regression : Bool}
export record Increments { first : Real, rest_of_gaze : Real, target_returns_before_advance : Real, earlier_before_advance : Real, target_returns_after_advance : Real, advanced : Bool}

record State { started : Bool, crossed : Bool, left : Bool, earlier : D.Option[Int], first : Real, gaze : Real, past : Real, selective : Real, total : Real, regressions : Int, regression : Bool}

define enter_from_later(previous : D.Option[Int], target : Int) : Bool !{} =
    case previous
        D.None =>
            return false
        D.Some(region) =>
            return region > target

define advance(acc : State, fix : Fixation, target : Int) : State !{} =
    let here = fix.region == target
    let later = fix.region > target
    let start = here && not acc.started && not acc.crossed
    let started = start || acc.started
    let in_past = started && not acc.crossed && not later
    let left = started && (acc.left || not here)
    let regression = acc.regression || (acc.started && not acc.left && fix.region < target)
    let from_later <- enter_from_later(acc.earlier, target)
    return { started = started, crossed = acc.crossed || later, left = left, earlier = D.Some(fix.region), first = select(start, fix.duration, acc.first), gaze = acc.gaze + select(in_past && here && not left, fix.duration, 0.0), past = acc.past + select(in_past, fix.duration, 0.0), selective = acc.selective + select(in_past && here, fix.duration, 0.0), total = acc.total + select(here, fix.duration, 0.0), regressions = acc.regressions + select(here && from_later, 1, 0), regression = regression}

define bounded(complete : Bool, elapsed : Real) : C.Duration !{} =
    if complete then
        return C.Time(elapsed)
    else
        return C.AtLeast(elapsed)

define summarize[Step : Nat](fixations : Fixation[Fin Step], target : Int) : State !{} =
    let initial : State = { started = false, crossed = false, left = false, earlier = D.None, first = 0.0, gaze = 0.0, past = 0.0, selective = 0.0, total = 0.0, regressions = 0, regression = false}
    let found <- fold(fixations, initial, state -> fix -> advance(state, fix, target))
    return found

export define increments[Step : Nat](fixations : Fixation[Fin Step], target : Int) : D.Option[Increments] !{} =
    let found <- summarize[Step](fixations, target)
    if found.started then
        return D.Some({first = found.first, rest_of_gaze = found.gaze - found.first, target_returns_before_advance = found.selective - found.gaze, earlier_before_advance = found.past - found.selective, target_returns_after_advance = found.total - found.selective, advanced = found.crossed})
    else
        return D.None

export define measures[Step : Nat](fixations : Fixation[Fin Step], target : Int) : Measures !{} =
    let found <- summarize[Step](fixations, target)
    if not found.started then
        return { first_fixation = C.Missing, gaze = C.Missing, go_past = C.Missing, selective_go_past = C.Missing, total = found.total, regressions_in = found.regressions, first_pass_regression = found.regression}
    else
        let gaze <- bounded(found.left, found.gaze)
        let past <- bounded(found.crossed, found.past)
        let selective <- bounded(found.crossed, found.selective)
        return { first_fixation = C.Time(found.first), gaze = gaze, go_past = past, selective_go_past = selective, total = found.total, regressions_in = found.regressions, first_pass_regression = found.regression}
```

## Examples

The first test uses the seven fixations in the table below, with durations in milliseconds.

| Region | 1 | 2 | 2 | 4 | 3 | 2 | 4 |
|---|---|---|---|---|---|---|---|
| Duration | 200 | 250 | 100 | 300 | 150 | 120 | 200 |

Region 2 has a first fixation of 250, a gaze duration and a go-past time of 350, and a total time of 470, since its last visit occurs after the eyes moved on to region 4. That visit follows a fixation on region 3, and so it counts as one regression into region 2. Region 3 is skipped on the first pass and has a total time of 150.

The eyes leave region 4 for region 3 after one fixation, and so its gaze duration is the exact time 300. They never move beyond region 4, so its go-past time is at least $300 + 150 + 120 + 200 = 770$, of which 500 were spent on the region itself, and its selective go-past time is at least 500. Since the eyes first left region 4 for region 3, its first-pass regression flag is set.

In the second test the trial ends during the first pass, after a fixation of 200 on region 1 and one of 250 on region 2, which is the target. The first fixation is the exact time 250, while the gaze duration, the go-past time and the selective go-past time are each the lower bound 250, and the total time is 250.

The third test computes the increments of the scanpath in the table without its first fixation. For region 2 the parts are 250, 100, 0, 0 and 120, and the eyes advanced. For region 4 they are 300, 0, 200, 270 and 0, and the eyes did not advance. Region 3 is skipped, and it has no increments.

```qvr
define single(region : Int, duration : Real) : Fixation !{} =
    return {region = region, duration = duration}

define measures_fixture() : Bool !{} =
    let f1 <- single(1, 200.0)
    let f2 <- single(2, 250.0)
    let f3 <- single(2, 100.0)
    let f4 <- single(4, 300.0)
    let f5 <- single(3, 150.0)
    let f6 <- single(2, 120.0)
    let f7 <- single(4, 200.0)
    let path = [f1, f2, f3, f4, f5, f6, f7]
    let second <- measures[7](path, 2)
    let third <- measures[7](path, 3)
    let fourth <- measures[7](path, 4)
    case (second.first_fixation, second.gaze, second.go_past, third.gaze, fourth.gaze, fourth.go_past, fourth.selective_go_past)
        (C.Time(first), C.Time(gaze), C.Time(past), C.Missing, C.Time(gaze4), C.AtLeast(censored), C.AtLeast(selective)) =>
            return first == 250.0 && gaze == 350.0 && past == 350.0 && second.total == 470.0 && second.regressions_in == 1 && third.total == 150.0 && gaze4 == 300.0 && censored == 770.0 && selective == 500.0 && fourth.total == 500.0 && fourth.first_pass_regression
        _ =>
            return false

test "refixations, first-pass skipping, and trial end affect distinct measures" =
    expect measures_fixture()

define ending_fixture() : Bool !{} =
    let path : Fixation[Fin 2] = [{region = 1, duration = 200.0}, {region = 2, duration = 250.0}]
    let summary <- measures[2](path, 2)
    case (summary.first_fixation, summary.gaze, summary.go_past, summary.selective_go_past)
        (C.Time(first), C.AtLeast(gaze), C.AtLeast(past), C.AtLeast(selective)) =>
            return first == 250.0 && gaze == 250.0 && past == 250.0 && selective == 250.0 && summary.total == 250.0
        _ =>
            return false

test "a trial that ends during the first pass bounds the gaze duration from below" =
    expect ending_fixture()

define increments_fixture() : Bool !{} =
    let path : Fixation[Fin 6] = [{region = 2, duration = 250.0}, {region = 2, duration = 100.0}, {region = 4, duration = 300.0}, {region = 3, duration = 150.0}, {region = 2, duration = 120.0}, {region = 4, duration = 200.0}]
    let second <- increments[6](path, 2)
    let third <- increments[6](path, 3)
    let fourth <- increments[6](path, 4)
    case (second, third, fourth)
        (D.Some(a), D.None, D.Some(b)) =>
            return a.first == 250.0 && a.rest_of_gaze == 100.0 && a.target_returns_before_advance == 0.0 && a.earlier_before_advance == 0.0 && a.target_returns_after_advance == 120.0 && a.advanced && b.first == 300.0 && b.rest_of_gaze == 0.0 && b.target_returns_before_advance == 200.0 && b.earlier_before_advance == 270.0 && b.target_returns_after_advance == 0.0 && not b.advanced
        _ =>
            return false

test "joint increments retain the phase of refixations and incomplete advance" =
    expect increments_fixture()
```

The fourth test covers a trial with no fixations, whose measures are those of a skipped region. The test checks that the first fixation and the go-past time are missing, that the trial has no increments, and that the total time and the count of regressions are zero.

```qvr
define empty_fixture() : Bool !{} =
    let none : Fixation[Fin 0] = for i : Fin 0. {region = 0, duration = 0.0}
    let summary <- measures[0](none, 2)
    let parts <- increments[0](none, 2)
    case (summary.first_fixation, summary.go_past, parts)
        (C.Missing, C.Missing, D.None) =>
            return summary.total == 0.0 && summary.regressions_in == 0 && not summary.first_pass_regression
        _ =>
            return false

test "an empty trial leaves every first-pass measure missing" =
    expect empty_fixture()
```

All comparisons in these tests are exact, since every expected value is a sum of the listed durations. The tests support the definitions for these scanpaths and do not vary the fixations.

## References

- Rayner, K. (1998). Eye movements in reading and information processing: 20 years of research. *Psychological Bulletin*, 124(3), 372–422. [doi:10.1037/0033-2909.124.3.372](https://doi.org/10.1037/0033-2909.124.3.372)
