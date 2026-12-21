---
title: Passage at the start of a trial
description: An accumulator that starts strictly below threshold has zero probability of finishing by time zero.
---

A linear ballistic accumulator that starts below its threshold cannot have finished by time zero, and so a passage law should assign that event a probability of exactly zero. The accumulator below has a threshold of $1$ and a starting point drawn uniformly from $[0, 0.5]$, and so it starts strictly below threshold whatever its rate. `A.ballistic_passage` accepts a decision time of zero as an observation and returns a `Passage` whose cumulative probability is exactly zero there.

The test checks that value alone. It illustrates the call and the boundary case, and it does not exercise the closed forms, which the tests of [`accumulators`](../../accumulators.qvr.md) pin at positive times.

```qvr
import accumulators as A
import std.data as D

define initial_passage() : Bool !{} =
    let clock : A.Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let passage <- A.ballistic_passage(clock, 0.0)
    case passage
        D.Ok(value) =>
            return value.cumulative == 0.0
        D.Err(_) =>
            return false

test "a trial begins before passage" =
    expect initial_passage()
```
