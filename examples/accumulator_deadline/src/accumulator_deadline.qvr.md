# Scoring two candidate accumulators

A trial that ends at a deadline without a response has no latency to score, but it still contributes to the likelihood. Under a race of linear ballistic accumulators, it contributes the probability that no accumulator had crossed its threshold by the deadline, which is the product of the survival probabilities of the accumulators at the decision time.

This client imports `accumulators` from outside the package and scores such a trial. Two accumulators share the threshold $1$, starting points in $[0, 0.5]$, and drifts with mean $1$ and standard deviation $1$. The deadline falls at $0.75$ and the nondecision delay is $0.25$, so that the decision time is $0.5$.

The test checks only that the score is an `Ok` value below zero, that is, that the probability of the deadline is less than one. It demonstrates the call through the public interface. The value itself, the square of one minus the cumulative probability at $0.5$, is pinned in the tests of the [`accumulators.race`](../../../packages/accumulators/src/accumulators/race.qvr.md) module.

```qvr
import accumulators as A
import chronometry.races as R
import std.data as D

define score() : Bool !{} =
    let clock : A.Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let a <- A.ballistic_score[2]([clock, clock], 0.25, R.Deadline(0.75))
    case a
        D.Ok(value) =>
            return value < 0.0
        D.Err(_) =>
            return false

test "the log survival score for a later deadline is negative" [numbers=float64] =
    expect score()
```
