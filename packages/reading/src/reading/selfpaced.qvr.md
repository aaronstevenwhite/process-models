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

export define reveal_clock[Region : Nat](intervals : Real[Fin Region]) : Real[Fin Region] !{} =
    return cumsum(intervals) - intervals

export define timeout(deadline : Real) : C.Duration !{} =
    return C.AtLeast(deadline)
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
```

## References

- Just, M. A., Carpenter, P. A., & Woolley, J. D. (1982). Paradigms and processes in reading comprehension. *Journal of Experimental Psychology: General*, 111(2), 228–238. [doi:10.1037/0096-3445.111.2.228](https://doi.org/10.1037/0096-3445.111.2.228)
