---
title: "A race of linear ballistic accumulators"
description: "Scores and draws a race of linear ballistic accumulators: the likelihood program, the generative program, and the validated score."
---

A trial of a choice experiment ends with one response at one time, or with no response by a deadline, and a model that gives each response its own accumulator must assign a joint probability to that outcome. This module scores the outcome under a race of linear ballistic accumulators and draws outcomes from the same race. Each accumulator, or clock, has the finishing time that [`accumulators.ballistic`](ballistic.qvr.md) defines.

We keep the notation of that module. Accumulator $j$ has threshold $b_j$, range of starting points $A_j$, mean rate $v_j$, and rate standard deviation $s_j$, and its finishing time has density $f_j$ and cumulative probability $F_j$. $\Phi$ is the standard normal distribution function, $\bar\Phi$ its survival function, and $\phi$ its density, and $z_+$ is the standardized threshold of a clock at the decision time.

## The likelihood and the generative process

The responses form an [independent race](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/src/chronometry/races.qvr.md). The joint density of a response and its time is the density of the winner multiplied by the survival probabilities $1 - F_j(t)$ of the others ([Brown and Heathcote, 2008, Eq. 3](https://doi.org/10.1016/j.cogpsych.2007.12.002)), and a deadline contributes the product of all of the survival probabilities.

As $t$ grows, $F(t)$ approaches $\bar\Phi(-v/s) < 1$, the probability of a positive rate. With probability $\prod_j \Phi(-v_j/s_j)$, then, no accumulator ever finishes ([Brown and Heathcote, 2008, p. 159](https://doi.org/10.1016/j.cogpsych.2007.12.002), who give the product for a common $s$), and the joint densities of the responses integrate to less than one.

The score does not condition on a response, and so a study that discards trials without a response should divide the density by the probability that at least one accumulator finishes.

The module states the race twice, once as a likelihood and once as a generative process. `ballistic_race[Clock]` is a program that observes a finishing time for every clock from the declared distribution `BallisticFinish` under a censoring status. The winner is observed at the decision time and every other clock is right-censored there, and at a deadline every clock is right-censored. The weight of the program is thus the joint density above.

`ballistic_outcome[Clock]` samples a finishing time for every clock from the same distribution and adds the delay to the earliest. It returns `R.Finish` with the position of that clock and the resulting time when the time is finite and no later than the deadline, and `R.Deadline(deadline)` otherwise. When no clock finishes, it thus returns the deadline even if the deadline is infinite. `ballistic_score` refuses that record, since the time of a record must be positive and finite.

Both programs take the parameters as four tensors over the clocks, and neither validates them.

`ballistic_score[Clock](clocks, delay, seen)` takes the accumulators as a tensor of `Clock` records, one nondecision delay that all of them share, and a race record of [`chronometry.races`](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/src/chronometry/races.qvr.md): either `R.Finish(winner, time)`, where `winner` is the zero-based position of the winning clock, or `R.Deadline(time)`. It validates its arguments and returns the weight of `ballistic_race` at the decision time `time - delay`, which it reads with the `weigh` handler of `std.weights`.

The type checker establishes that the tensor has exactly `Clock` entries. The score checks that `winner` is one of them when it runs.

The score reports the first of the following problems that applies.

1. `O.InvalidParameters` if the delay is negative or not finite.
2. `O.NoAlternatives` if there are no clocks.
3. `O.InvalidObservation` if the observed time is not positive and finite, or if the winner's position is negative.
4. `O.InvalidParameters` if any clock fails the conditions that `ballistic_passage` imposes.
5. `O.InvalidObservation` if the winner's position is not below `Clock`.

A response no later than the delay is not an error, but it has density zero, and its score is $-\infty$. A deadline no later than the delay has a score of zero, since no accumulator can have finished by then.

```qvr
import std.weights as weights
import chronometry as C
import chronometry.races as R
import observation as O
import std.data as D
import std.math as M
import accumulators.ballistic (Ballistic, BallisticFinish, BallisticClock, ballistic_passage)

export program ballistic_race[Clock : Nat](
    thresholds : Real[Fin Clock], start_ranges : Real[Fin Clock], drifts : Real[Fin Clock], spreads : Real[Fin Clock],
    elapsed : Real[Fin Clock], status : Int[Fin Clock],
) : Clock -> Clock
    observe elapsed : Clock <- BallisticFinish(threshold=thresholds, start_range=start_ranges, drift=drifts, drift_sd=spreads) [cens=status]
    return elapsed

define race_weight[Clock : Nat](clocks : Ballistic[Fin Clock], elapsed : Real, status : Int[Fin Clock]) : Real[Fin Clock] * LogWeight !{} =
    let thresholds = map(clocks, clock -> clock.threshold)
    let start_ranges = map(clocks, clock -> clock.start_range)
    let drifts = map(clocks, clock -> clock.drift)
    let spreads = map(clocks, clock -> clock.drift_sd)
    let times = map(clocks, clock -> elapsed)
    handle score with weights.weigh in
        ballistic_race[Clock](thresholds, start_ranges, drifts, spreads, times, status)

#! Draws each clock's finishing time from `BallisticFinish`. The first to
#! arrive wins, unless the deadline comes first.
export program ballistic_outcome[Clock : Nat](
    thresholds : Real[Fin Clock], start_ranges : Real[Fin Clock], drifts : Real[Fin Clock], spreads : Real[Fin Clock],
    delay : Real, deadline : Real,
) : Clock -> Clock
    let finish : Clock <- sample BallisticFinish(threshold=thresholds, start_range=start_ranges, drift=drifts, drift_sd=spreads)
    let seen <- first_finish(finish, delay, deadline)
    return seen

define first_finish[Clock : Nat](finish : Real[Fin Clock], delay : Real, deadline : Real) : R.Record !{} =
    let time = min(finish) + delay
    let finished <- M.finite(time)
    if finished && time <= deadline then
        return R.Finish(argmin(finish), time)
    else
        return R.Deadline(deadline)

#! The winner is observed at the decision time and every other clock is
#! right-censored there; at a deadline every clock is right-censored.
define race_score[Clock : Nat](clocks : Ballistic[Fin Clock], delay : Real, seen : R.Record) : D.Result[O.Problem, Real] !{} =
    let checked <- traverse(clocks, clock -> BallisticClock.valid(clock))
    if sum(real(checked)) < real(length(clocks)) then
        return D.Err(O.InvalidParameters)
    else
        case seen
            R.Finish(winner, time) =>
                if winner >= length(clocks) then
                    return D.Err(O.InvalidObservation)
                else
                    let status = for i : Fin Clock. select(int(i) == winner, 0, 1)
                    let run <- race_weight[Clock](clocks, time - delay, status)
                    return D.Ok(weight_value(run[1]))
            R.Deadline(time) =>
                let run <- race_weight[Clock](clocks, time - delay, for i : Fin Clock. 1)
                return D.Ok(weight_value(run[1]))

export define ballistic_score[Clock : Nat](clocks : Ballistic[Fin Clock], delay : Real, seen : R.Record) : D.Result[O.Problem, Real] !{} =
    let valid_delay <- M.finite(delay)
    if valid_delay && delay >= 0.0 then
        if length(clocks) == 0 then
            return D.Err(O.NoAlternatives)
        else
            case seen
                R.Finish(winner, time) =>
                    let valid <- C.positive(time)
                    if valid && winner >= 0 then
                        race_score[Clock](clocks, delay, seen)
                    else
                        return D.Err(O.InvalidObservation)
                R.Deadline(time) =>
                    let valid <- C.positive(time)
                    if valid then
                        race_score[Clock](clocks, delay, seen)
                    else
                        return D.Err(O.InvalidObservation)
    else
        return D.Err(O.InvalidParameters)
```

## Examples

The first test pins the closed forms at one point. With $b = 1$, $A = 0.5$, $v = 1$, and $s = 1$, the density at $t = 0.5$ is $0.99663$ and the cumulative probability is $0.31563$. In a race between two such accumulators with a nondecision delay of $0.25$, the joint density of either response at $0.75$ is the first number times one minus the second, and the probability that neither has finished by a deadline of $0.75$ is the square of one minus the second. The test compares all four quantities with these values to within $10^{-12}$.

The second test races two distinct clocks, with $(b, A, v, s) = (1, 0.5, 1, 1)$ and $(1.2, 0.3, 0.6, 0.8)$, a delay of $0.25$, and a latency of $0.75$. It compares the score of each winner and of the deadline with $f_0(1 - F_1) \approx 0.96332$, $f_1(1 - F_0) \approx 0.25315$, and $(1 - F_0)(1 - F_1) \approx 0.66149$, and so a score that took the wrong clock for the winner would fail. `checks/test_reference_values.py` computes the reference values of both tests with the Python standard library, from Eqs. 1 to 3 of [Brown and Heathcote (2008)](https://doi.org/10.1016/j.cogpsych.2007.12.002).

```qvr
define ballot_fixture() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let clocks = [clock, clock]
    let passage <- ballistic_passage(clock, 0.5)
    let won <- ballistic_score[2](clocks, 0.25, R.Finish(1, 0.75))
    let deadline <- ballistic_score[2](clocks, 0.25, R.Deadline(0.75))
    case (passage, won, deadline)
        (D.Ok(value), D.Ok(log_winner), D.Ok(log_survival)) =>
            let survival = 1.0 - 0.31562680981374647
            let marginals = abs(value.density - 0.9966326039016646) < 1e-12 && abs(value.cumulative - 0.31562680981374647) < 1e-12
            let scores = abs(exp(log_winner) - 0.9966326039016646 * survival) < 1e-12 && abs(exp(log_survival) - survival * survival) < 1e-12
            return marginals && scores
        _ =>
            return false

test "ballistic passage reproduces the independent marginal and race scores" [numbers=float64] =
    expect ballot_fixture()

define distinct_race() : Bool !{} =
    let first : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let second : Ballistic = {threshold = 1.2, start_range = 0.3, drift = 0.6, drift_sd = 0.8}
    let clocks = [first, second]
    let first_wins <- ballistic_score[2](clocks, 0.25, R.Finish(0, 0.75))
    let second_wins <- ballistic_score[2](clocks, 0.25, R.Finish(1, 0.75))
    let deadline <- ballistic_score[2](clocks, 0.25, R.Deadline(0.75))
    case (first_wins, second_wins, deadline)
        (D.Ok(a), D.Ok(b), D.Ok(c)) =>
            return abs(exp(a) - 0.9633155674294724) < 1e-12 && abs(exp(b) - 0.25315418781819327) < 1e-12 && abs(exp(c) - 0.6614948632593977) < 1e-12
        _ =>
            return false

test "a race of two distinct clocks scores each winner with its own density" [numbers=float64] =
    expect distinct_race()

```

The next two tests check the problems that `ballistic_score` reports. The third test checks their order, on five cases.

A race without clocks has no alternatives, and a negative delay is an invalid parameter. A winner beyond the last clock is an invalid observation, unless one of the clocks has invalid parameters, in which case the parameters are reported. A response at the delay itself is accepted as an observation and has density zero.

The fourth test takes the remaining refusals one at a time. A clock with $A > b$ and a delay that is not finite are invalid parameters. A negative winner is an invalid observation, as is a time of zero or $+\infty$ at a finish or at a deadline. A deadline at the delay or before it is accepted, and its score is exactly zero.

```qvr
define problem_of(result : D.Result[O.Problem, Real]) : Int !{} =
    case result
        D.Ok(_) =>
            return 0
        D.Err(O.NoAlternatives) =>
            return 1
        D.Err(O.InvalidObservation) =>
            return 2
        D.Err(O.InvalidParameters) =>
            return 3

define race_problems() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let broken : Ballistic = {threshold = 0.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let none : Ballistic[Fin 0] = for i : Fin 0. clock
    let empty <- ballistic_score[0](none, 0.25, R.Finish(0, 0.75))
    let beyond <- ballistic_score[2]([clock, clock], 0.25, R.Finish(2, 0.75))
    let invalid <- ballistic_score[2]([clock, broken], 0.25, R.Finish(2, 0.75))
    let negative <- ballistic_score[1]([clock], -0.1, R.Finish(0, 0.75))
    let early <- ballistic_score[1]([clock], 0.25, R.Finish(0, 0.25))
    let a <- problem_of(empty)
    let b <- problem_of(beyond)
    let c <- problem_of(invalid)
    let d <- problem_of(negative)
    case early
        D.Ok(score) =>
            return a == 1 && b == 2 && c == 3 && d == 3 && exp(score) == 0.0
        D.Err(_) =>
            return false

test "the race reports missing clocks, invalid parameters and an absent winner in order" [numbers=float64] =
    expect race_problems()

#! The checks that `race_problems` leaves out: a start range above its
#! threshold, a negative winner, a time of zero or +inf at a finish or a
#! deadline, a delay that is not finite, and a deadline at or before the
#! delay, which no clock can have reached and whose score is exactly zero.
define race_boundaries() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let wide : Ballistic = {threshold = 1.0, start_range = 1.5, drift = 1.0, drift_sd = 1.0}
    let infinity <- M.inf()
    let too_wide <- ballistic_score[1]([wide], 0.25, R.Finish(0, 0.75))
    let negative_winner <- ballistic_score[1]([clock], 0.25, R.Finish(-1, 0.75))
    let zero_time <- ballistic_score[1]([clock], 0.25, R.Finish(0, 0.0))
    let infinite_time <- ballistic_score[1]([clock], 0.25, R.Finish(0, infinity))
    let zero_deadline <- ballistic_score[1]([clock], 0.25, R.Deadline(0.0))
    let infinite_deadline <- ballistic_score[1]([clock], 0.25, R.Deadline(infinity))
    let infinite_delay <- ballistic_score[1]([clock], infinity, R.Finish(0, 0.75))
    let at_delay <- ballistic_score[2]([clock, clock], 0.25, R.Deadline(0.25))
    let before_delay <- ballistic_score[2]([clock, clock], 0.25, R.Deadline(0.1))
    let a <- problem_of(too_wide)
    let b <- problem_of(negative_winner)
    let c <- problem_of(zero_time)
    let d <- problem_of(infinite_time)
    let e <- problem_of(zero_deadline)
    let f <- problem_of(infinite_deadline)
    let g <- problem_of(infinite_delay)
    let refused = a == 3 && b == 2 && c == 2 && d == 2 && e == 2 && f == 2 && g == 3
    case (at_delay, before_delay)
        (D.Ok(x), D.Ok(y)) =>
            return refused && x == 0.0 && y == 0.0
        _ =>
            return false

test "the race refuses each invalid clock, winner, time and delay, and scores a deadline before the delay zero" [numbers=float64] =
    expect race_boundaries()
```

A deadline can have a positive probability that is too small to express in float64. For 400 identical clocks with $v = 3$ and $s = 0.3$, the survival probability of each at a decision time of $2.5$ is near $4 \times 10^{-19}$, and the product underflows. The race returns its finite log score, which the test pins at $-16971.349$ to within $10^{-8}$.

```qvr
define small_survival() : Bool !{} =
    let clock : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 3.0, drift_sd = 0.3}
    let clocks = for i : Fin 400. clock
    let deadline <- ballistic_score[400](clocks, 0.25, R.Deadline(2.75))
    case deadline
        D.Ok(score) =>
            return abs(score + 16971.34927187623) < 1e-8
        _ =>
            return false

test "a rare deadline retains a finite log survival for 400 clocks" [numbers=float64] =
    expect small_survival()
```

For a fixed or nearly fixed starting point, the race keeps the log survival finite even when the survival probability of one clock rounds to zero. With $b = 1$, $v = 41$, $s = 1$, and a deadline at decision time $1$, the fixed-start clock has $z_+ = -40$, and the test pins its score at $\log\Phi(-40) \approx -804.608$. It also requires the score for $A = 10^{-8}$ to be lower, by less than $3 \times 10^{-7}$. A clock that starts higher is more likely to have finished, and so this ordering would fail if the quadrature placed its nodes on the wrong side of $z_+$.

```qvr
define far_tail() : Bool !{} =
    let fixed : Ballistic = {threshold = 1.0, start_range = 0.0, drift = 41.0, drift_sd = 1.0}
    let narrow : Ballistic = {threshold = 1.0, start_range = 1e-8, drift = 41.0, drift_sd = 1.0}
    let a <- ballistic_score[1]([fixed], 0.0, R.Deadline(1.0))
    let b <- ballistic_score[1]([narrow], 0.0, R.Deadline(1.0))
    case (a, b)
        (D.Ok(x), D.Ok(y)) =>
            return abs(x + 804.6084420137538) < 1e-10 && y < x && x - y < 3e-7
        _ =>
            return false

test "fixed and narrow starts retain the log of an underflowing normal tail" [numbers=float64] =
    expect far_tail()
```

The next test uses finite clock parameters whose standardized thresholds overflow or underflow, one for each of the four limits that [`accumulators.ballistic`](ballistic.qvr.md) lists under numerical evaluation. A mean rate of $10^{100}$ with a rate standard deviation of $10^{-220}$ leaves no chance of survival, and the score is $-\infty$. A clock with $A = b = 1$, $v = 0.5$, and a negligible rate standard deviation survives a deadline at decision time $1$ exactly when it starts below $0.5$, and the score is $\log 0.5$.

A clock whose mean rate reaches the threshold exactly at the deadline, from the lowest starting point, has $z_+ = 0$ and an infinite standardized range, and its score is $\log(s/A) + \log\phi(0)$. A clock with threshold, mean rate, and rate standard deviation all at $10^{308}$ has $z_+ = 1$ once the division is rearranged, and its score is $\log\Phi(1)$.

```qvr
define overflowed_standardization() : Bool !{} =
    let below : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1e100, drift_sd = 1e-220}
    let straddle : Ballistic = {threshold = 1.0, start_range = 1.0, drift = 0.5, drift_sd = 1e-310}
    let at_upper : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1e-310}
    let finite_z : Ballistic = {threshold = 1e308, start_range = 0.0, drift = 1e308, drift_sd = 1e308}
    let a <- ballistic_score[1]([below], 0.0, R.Deadline(1.0))
    let b <- ballistic_score[1]([straddle], 0.0, R.Deadline(1.0))
    let c <- ballistic_score[1]([at_upper], 0.0, R.Deadline(1.0))
    let d <- ballistic_score[1]([finite_z], 0.0, R.Deadline(0.5))
    let infinity <- M.inf()
    case (a, b, c, d)
        (D.Ok(x), D.Ok(y), D.Ok(z), D.Ok(w)) =>
            let endpoint = log(1e-310) - log(0.5) - 0.9189385332046727
            return x == -infinity && abs(y - log(0.5)) < 1e-12 && abs(z - endpoint) < 1e-10 && abs(w + 0.1727537790234499) < 1e-12
        _ =>
            return false

test "finite clock parameters with overflowed standardized bounds retain their limiting survival" [numbers=float64] =
    expect overflowed_standardization()
```

The remaining tests concern the two programs. The first of them compares the likelihood with the passage law. For the two distinct clocks above, the weight of `ballistic_race` must equal the log density of the winner plus the log survival of the other clock, both taken from `ballistic_passage`, to within $10^{-12}$. At a deadline, it must equal the sum of the two log survivals.

The others compare the generative race with the likelihood. A scan draws `ballistic_outcome` 4000 times for the two distinct clocks, with no delay and a deadline of $0.5$. The fraction of races won by each clock and the fraction that reach the deadline must lie within $0.03$ of their probabilities under the likelihood. The probability of each winner is the integral of the weight of `ballistic_race` over the winning time, by 20-point Gauss–Legendre quadrature, and that of the deadline is the pinned $0.66149$.

Two further draws use clocks with nearly fixed rates of $2$ and $1$ and a delay of $0.25$. The faster clock must win at $0.75$ under a deadline of $10$, and a deadline of $0.6$ must be reported in its place. A last draw takes one clock with a rate nearly fixed at $-2$ and an infinite deadline. No clock finishes there, and so the race must report the deadline and must not report a finish at an infinite time.

```qvr
define race_factors() : Bool !{} =
    let first : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let second : Ballistic = {threshold = 1.2, start_range = 0.3, drift = 0.6, drift_sd = 0.8}
    let a <- ballistic_passage(first, 0.5)
    let b <- ballistic_passage(second, 0.5)
    let won <- ballistic_score[2]([first, second], 0.25, R.Finish(1, 0.75))
    let deadline <- ballistic_score[2]([first, second], 0.25, R.Deadline(0.75))
    case (a, b, won, deadline)
        (D.Ok(x), D.Ok(y), D.Ok(w), D.Ok(d)) =>
            let winner = log(y.density) + log1p(-x.cumulative)
            let censored = log1p(-x.cumulative) + log1p(-y.cumulative)
            return abs(w - winner) < 1e-12 && abs(d - censored) < 1e-12
        _ =>
            return false

test "the race program's weight is the winner's passage density times the others' survival" [numbers=float64] =
    expect race_factors()

object Tick : FinSet 1
object Tally : Real 3
object Fraction : Real 1

#! A scan whose cell draws `ballistic_outcome` itself once per position, a
#! race of two clocks with the deadline at `cutoff`, and counts the races
#! won by each clock and the races that reach the deadline. Over 4000
#! positions each count is divided by 4000.
program race_cell(tick, tally_prev) : Tick * Tally -> Tally
    let seen <- program ballistic_outcome[2]([1.0, 1.2], [0.5, 0.3], [1.0, 0.6], [1.0, 0.8], 0.0, cutoff)
    let add <- outcome_tally(seen)
    let tally = tally_prev + add
    return tally

define race_run = scan(race_cell, init=t0)

#! The fraction of 4000 drawn races, at deadline 0.5, won by each clock and
#! reaching the deadline.
program race_fractions() : Tick -> Tally
    let t0 = [0.0, 0.0, 0.0]
    let tallies <- apply race_run [cutoff = 0.5, t0]
    let fractions = tallies / 4000.0
    return fractions

#! The largest distance between the fractions and their probabilities under
#! the race likelihood: `finish_mass` for each winner, and
#! 0.6614948632593977 for the deadline.
define race_gap(fractions : Real[Fin 3]) : Real !{} =
    let first <- finish_mass(0, 0.5)
    let second <- finish_mass(1, 0.5)
    let expected = [first, second, 0.6614948632593977]
    return max(abs(fractions - expected))

define outcome_tally(seen : R.Record) : Real[Fin 3] !{} =
    case seen
        R.Finish(winner, time) =>
            return [real(winner == 0), real(winner == 1), 0.0]
        R.Deadline(time) =>
            return [0.0, 0.0, 1.0]

define race_ticks() : Int[Fin 4000] !{} =
    return for i : Fin 4000. 0

#! The probability that `winner` finishes first by `cut`, the integral of the
#! race program's weight over the winning time by 20-point Gauss-Legendre
#! quadrature.
define finish_mass(winner : Int, cut : Real) : Real !{} =
    let first : Ballistic = {threshold = 1.0, start_range = 0.5, drift = 1.0, drift_sd = 1.0}
    let second : Ballistic = {threshold = 1.2, start_range = 0.3, drift = 0.6, drift_sd = 0.8}
    let rule = gauss_legendre(size=20)
    let times = 0.5 * cut * (1.0 + rule.nodes)
    let densities <- traverse(times, time -> race_density(first, second, winner, time))
    return 0.5 * cut * sum(rule.weights * densities)

define race_density(first : Ballistic, second : Ballistic, winner : Int, time : Real) : Real !{} =
    let status = for i : Fin 2. select(int(i) == winner, 0, 1)
    let run <- race_weight[2]([first, second], time, status)
    return exp(weight_value(run[1]))

test "the generative race's winners and deadlines occur as often as the likelihood says" [numbers=float64, seed=17, fuel=40000000] =
    expect race_gap(race_fractions(race_ticks())) == 0.0 within 0.03

#! Two clocks that start at zero with nearly fixed rates 2 and 1 reach the
#! threshold 1 at 0.5 and 1, so the first wins at 0.5 plus the delay 0.25,
#! and a deadline at 0.6 comes first.
define outcome_known(seen : R.Record, deadline : Real) : Bool !{} =
    case seen
        R.Finish(winner, time) =>
            return deadline > 0.75 && winner == 0 && abs(time - 0.75) < 1e-6
        R.Deadline(time) =>
            return deadline < 0.75 && time == deadline

test "a generative race with nearly fixed rates is won by the faster clock" [numbers=float64, seed=29] =
    expect outcome_known(ballistic_outcome([1.0, 1.0], [0.0, 0.0], [2.0, 1.0], [1e-9, 1e-9], 0.25, 10.0), 10.0)

test "a generative race with nearly fixed rates reports a deadline that comes first" [numbers=float64, seed=29] =
    expect outcome_known(ballistic_outcome([1.0, 1.0], [0.0, 0.0], [2.0, 1.0], [1e-9, 1e-9], 0.25, 0.6), 0.6)

#! A clock whose rate is nearly fixed at -2 never finishes. Under an
#! infinite deadline the race then reports the deadline, not a finish at an
#! infinite time.
define never_finished(seen : R.Record) : Bool !{} =
    case seen
        R.Finish(_, _) =>
            return false
        R.Deadline(time) =>
            let bounded <- M.finite(time)
            return time > 0.0 && not bounded

test "a generative race in which no clock finishes reports an infinite deadline" [numbers=float64, seed=29] =
    expect never_finished(ballistic_outcome([1.0], [0.0], [-2.0], [1e-9], 0.0, M.inf()))
```

## References

- Brown, S. D., & Heathcote, A. (2008). The simplest complete model of choice response time: Linear ballistic accumulation. *Cognitive Psychology*, 57(3), 153–178. [doi:10.1016/j.cogpsych.2007.12.002](https://doi.org/10.1016/j.cogpsych.2007.12.002)
