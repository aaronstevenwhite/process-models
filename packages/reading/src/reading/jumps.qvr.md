---
title: "Sequences of random events"
description: "Samples and scores continuous-time event sequences whose rates change after each event, including the final interval without an event."
---

Some models of eye movements consist of discrete events at random times: the processing of a word advances one step, or a saccade is triggered. Each possible event has a rate, and the rates change whenever an event occurs. This module samples the next event of such a sequence and scores a sequence that is fully observed.

## One event

While the rates $r_1, \ldots, r_K$ stay fixed, the waiting time $u$ until the next event is exponential with rate $R = \sum_k r_k$, and the event is $j$ with probability $r_j/R$, independently of $u$. The joint log density is

$$\log\big(R e^{-Ru}\big) + \log \frac{r_j}{R} = \log r_j - uR.$$

`next_jump` samples a waiting time and an event with the `random` effect, at the sites `jump.wait` and `jump.event`. It returns `D.Ok(D.None)` if every rate is zero, since no event will then occur, and `D.Err(InvalidRates)` if a rate is negative or the total is not finite.

`jump_score` gives the log density of an observed `Jump`, and `wait_score` gives the log probability $-uR$ that nothing happens for a time $u$. Events are numbered from zero. Neither scoring function has an effect or returns an error. Each returns $-\infty$ for rates that `next_jump` would refuse and for a time that is negative or not finite, and `jump_score` also returns $-\infty$ for an event whose rate is zero or whose number is out of range. A score of $-\infty$ thus does not distinguish an invalid argument from an impossible observation.

## A path

For a sequence of events, where the rates before event $i$ are $r^{(i)}$, followed by a final interval of length $u^{*}$ without an event at rates with total $R^{*}$,

$$\log p = \sum_i \Big(\log r^{(i)}_{j_i} - u_i R^{(i)}\Big) - u^{*} R^{*}.$$

`path_score` computes this from a tensor of steps, each a `PathStep` that holds the rates in force and the observed jump. It folds the jump scores along the steps and adds the score of the final interval once. The caller supplies the rates of every step, which usually depend on the events so far, and `path_score` does not check that they do.

The final term is needed whenever observation ends at a fixed time, since the absence of further events is also informative. With no steps, only the final interval is scored, and a step whose event is impossible makes the whole path impossible.

[`chronometry.races`](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/src/chronometry/races.qvr.md) scores a race among processes with other distributions of finishing times.

```qvr
import std.weights as weights
import reading as R
import std.data as D
import std.math as M

define valid_rates[Event : Nat](rates : Real[Fin Event], total : Real) : Bool !{} =
    let finite <- M.finite(total)
    return finite && sum(real(rates < 0.0)) == 0.0

#! Why a jump cannot be scored: the rates are negative or not finite, or
#! the jump names no event or has a negative or infinite wait. An event of
#! rate zero is a valid jump that is impossible, of log density -inf.
export family JumpProblem : Type
    constructor InvalidRates : JumpProblem
    constructor InvalidJump : JumpProblem

define jump_problem[Event : Nat](rates : Real[Fin Event], elapsed : Real, event : Int) : D.Option[JumpProblem] !{} =
    let total = sum(rates)
    let valid <- valid_rates[Event](rates, total)
    let timed <- M.finite(elapsed)
    if valid == false then
        return D.Some(InvalidRates)
    else
        if event < 0 || event >= length(rates) || elapsed < 0.0 || timed == false then
            return D.Some(InvalidJump)
        else
            return D.None

export define jump_score[Event : Nat](
    rates : Real[Fin Event], elapsed : Real, event : Int,
) : D.Result[JumpProblem, Real] !{} =
    let problem <- jump_problem[Event](rates, elapsed, event)
    case problem
        D.Some(refused) =>
            return D.Err(refused)
        D.None =>
            if rates[event] > 0.0 then
                let run <- steps_weight[Event, 1]([rates], [elapsed], [event])
                return D.Ok(weight_value(run[1]))
            else
                let infinity <- M.inf()
                return D.Ok(-infinity)

export record Jump {elapsed : Real, event : Int}

export family PathStep[Event : Nat] : Type = {rates : Real[Fin Event], jump : Jump}

#! The next jump as a race of exponential clocks, one per event: `clocks`
#! holds unit-rate exponential times, and the clock of event k rings at its
#! time over the rate r_k. The first to ring is the event, with probability
#! r_k / R, and its time is the wait, exponential with rate R.
export define jump_from[Event : Nat](rates : Real[Fin Event], clocks : Real[Fin Event]) : D.Result[JumpProblem, D.Option[Jump]] !{} =
    let total = sum(rates)
    let valid <- valid_rates[Event](rates, total)
    if valid == false then
        return D.Err(InvalidRates)
    else
        if total == 0.0 then
            return D.Ok(D.None)
        else
            let never <- M.inf()
            let possible = rates > 0.0
            let times = select(possible, clocks / select(possible, rates, 1.0), never)
            let jump : Jump = {elapsed = min(times), event = argmin(times)}
            return D.Ok(D.Some(jump))

export define wait_score[Event : Nat](rates : Real[Fin Event], elapsed : Real) : D.Result[JumpProblem, Real] !{} =
    let total = sum(rates)
    let valid <- valid_rates[Event](rates, total)
    let timed <- M.finite(elapsed)
    if valid == false then
        return D.Err(InvalidRates)
    else
        if timed && elapsed >= 0.0 then
            let run <- path_weight[Event, 0](for i : Fin 0, k : Fin Event. 0.0, for i : Fin 0. 0.0, for i : Fin 0. 0, rates, elapsed)
            return D.Ok(weight_value(run[1]))
        else
            return D.Err(InvalidJump)

#! A step as a code: 0 a possible jump, 1 invalid rates, 2 an invalid
#! jump, 3 a valid jump to an event of rate zero.
define step_code[Event : Nat](step : PathStep[Event]) : Int !{} =
    let problem <- jump_problem[Event](step.rates, step.jump.elapsed, step.jump.event)
    case problem
        D.Some(InvalidRates) =>
            return 1
        D.Some(InvalidJump) =>
            return 2
        D.None =>
            return select(step.rates[step.jump.event] > 0.0, 0, 3)

#! The first refusal along the path, the steps before the final interval.
export define path_score[Event : Nat, Step : Nat](
    steps : (PathStep[Event])[Fin Step], terminal_rates : Real[Fin Event], terminal_elapsed : Real,
) : D.Result[JumpProblem, Real] !{} =
    let codes <- traverse(steps, step -> step_code(step))
    let terminal_total = sum(terminal_rates)
    let terminal_valid <- valid_rates[Event](terminal_rates, terminal_total)
    let terminal_timed <- M.finite(terminal_elapsed)
    let refused = codes == 1 || codes == 2
    if sum(real(refused)) > 0.0 then
        let first = min(select(refused, for k : Fin Step. k, length(steps)))
        if codes[first] == 1 then
            return D.Err(InvalidRates)
        else
            return D.Err(InvalidJump)
    else
        if terminal_valid == false then
            return D.Err(InvalidRates)
        else
            if terminal_timed == false || terminal_elapsed < 0.0 then
                return D.Err(InvalidJump)
            else
                if sum(real(codes == 3)) > 0.0 then
                    let infinity <- M.inf()
                    return D.Ok(-infinity)
                else
                    let rates = map(steps, step -> step.rates)
                    let waits = map(steps, step -> step.jump.elapsed)
                    let events = map(steps, step -> step.jump.event)
                    let run <- path_weight[Event, Step](rates, waits, events, terminal_rates, terminal_elapsed)
                    return D.Ok(weight_value(run[1]))
```

```qvr
object Interval : FinSet 1

export program next_jump[Event : Nat](rates : Real[Fin Event]) : Interval -> Interval
    let clocks : Event <- sample Exponential(rate=1.0)
    let jump <- jump_from(rates, clocks)
    return jump

export program jump_steps[Event : Nat, Step : Nat](
    rates : Real[Fin Step, Fin Event], waits : Real[Fin Step], events : Int[Fin Step],
) : Step -> Step
    let totals = sum(rates, axis=1)
    let chances = normalize(rates, axis=1)
    observe waits : Step <- Exponential(rate=totals)
    observe events : Step <- Categorical(probs=chances)
    return waits

#! The final interval ends without an event, so its wait is right-censored.
#! A clock of total rate R outlasts w exactly when a clock of unit rate
#! outlasts R w, so the wait is observed on that scale, where R may be zero.
export program jump_path[Event : Nat, Step : Nat](
    rates : Real[Fin Step, Fin Event], waits : Real[Fin Step], events : Int[Fin Step],
    terminal_rates : Real[Fin Event], final_wait : Real,
) : Interval -> Interval
    let steps <- program jump_steps[Event, Step](rates, waits, events)
    let terminal_total = sum(terminal_rates)
    let exposure = terminal_total * final_wait
    observe exposure <- Exponential(rate=1.0) [cens=1]
    return final_wait

define steps_weight[Event : Nat, Step : Nat](
    rates : Real[Fin Step, Fin Event], waits : Real[Fin Step], events : Int[Fin Step],
) : Real[Fin Step] * LogWeight !{} =
    handle score with weights.weigh in
        jump_steps[Event, Step](rates, waits, events)

define path_weight[Event : Nat, Step : Nat](
    rates : Real[Fin Step, Fin Event], waits : Real[Fin Step], events : Int[Fin Step],
    terminal_rates : Real[Fin Event], final_wait : Real,
) : Real * LogWeight !{} =
    handle score with weights.weigh in
        jump_path[Event, Step](rates, waits, events, terminal_rates, final_wait)
```

## Examples

The test below covers three boundary cases. Without any jump, a path observed for 2 units at total rate 1 has log probability $-2$, which the test compares exactly. A step whose event has rate zero, and a step whose event is not one of the possible events, each give a path of probability zero, whatever the final interval.

```qvr
define edge_paths() : Bool !{} =
    let disabled : PathStep[2] = {rates = [0.0, 4.0], jump = {elapsed = 0.25, event = 0}}
    let unknown : PathStep[2] = {rates = [1.0, 4.0], jump = {elapsed = 0.25, event = 2}}
    let negative : PathStep[2] = {rates = [-1.0, 4.0], jump = {elapsed = 0.25, event = 1}}
    let quiet <- path_score[2, 0](for i : Fin 0. disabled, [1.0, 0.0], 2.0)
    let blocked <- path_score[2, 1]([disabled], [0.0, 0.0], 2.0)
    let invalid <- path_score[2, 1]([unknown], [0.0, 0.0], 2.0)
    let rates <- path_score[2, 2]([unknown, negative], [0.0, 0.0], 2.0)
    let terminal <- path_score[2, 0](for i : Fin 0. disabled, [1.0, 0.0], -1.0)
    case (quiet, blocked, invalid, rates, terminal)
        (D.Ok(a), D.Ok(b), D.Err(InvalidJump), D.Err(InvalidJump), D.Err(InvalidJump)) =>
            return a == -2.0 && exp(b) == 0.0
        _ =>
            return false

test "an empty path scores only the final interval and an impossible step excludes the path" [numbers=float64] =
    expect edge_paths()

define jump_refusals() : Bool !{} =
    let infinity <- M.inf()
    let negative <- jump_from[2]([-1.0, 2.0], [1.0, 1.0])
    let unbounded <- jump_from[2]([infinity, 1.0], [1.0, 1.0])
    let silent <- jump_from[2]([0.0, 0.0], [1.0, 1.0])
    case (negative, unbounded, silent)
        (D.Err(InvalidRates), D.Err(InvalidRates), D.Ok(D.None)) =>
            return true
        _ =>
            return false

test "the sampler refuses invalid rates and stops when no event can occur" [numbers=float64] =
    expect jump_refusals()

#! Invalid rates and an invalid jump are refused, by the score and by the
#! wait; an event of rate zero is scored as impossible.
define score_refusals() : Bool !{} =
    let negative <- jump_score[2]([-1.0, 2.0], 0.5, 1)
    let unknown <- jump_score[2]([1.0, 2.0], 0.5, 2)
    let backwards <- jump_score[2]([1.0, 2.0], -0.5, 1)
    let disabled <- jump_score[2]([0.0, 2.0], 0.5, 0)
    let wait_rates <- wait_score[2]([-1.0, 2.0], 0.5)
    let wait_time <- wait_score[2]([1.0, 2.0], -0.5)
    case (negative, unknown, backwards, disabled, wait_rates, wait_time)
        (D.Err(InvalidRates), D.Err(InvalidJump), D.Err(InvalidJump), D.Ok(impossible), D.Err(InvalidRates), D.Err(InvalidJump)) =>
            return exp(impossible) == 0.0
        _ =>
            return false

test "the scores refuse invalid rates and jumps and score an event of rate zero as impossible" [numbers=float64] =
    expect score_refusals()

#! Clocks at unit times 1 and 1 ring at 1/2 and 2 under rates 2 and 1/2, and
#! an event of rate zero never rings, however early its unit time.
define jump_known() : Bool !{} =
    let faster <- jump_from[2]([2.0, 0.5], [1.0, 1.0])
    let disabled <- jump_from[2]([0.0, 4.0], [0.001, 1.0])
    case (faster, disabled)
        (D.Ok(D.Some(first)), D.Ok(D.Some(second))) =>
            return first.elapsed == 0.5 && first.event == 0 && second.elapsed == 0.25 && second.event == 1
        _ =>
            return false

test "the first clock to ring is the event and its time is the wait" [numbers=float64] =
    expect jump_known()

object Tick : FinSet 1
object Count : Real 2
object Fraction : Real 1

#! A scan whose cell draws `next_jump` itself once per position, at rates 1
#! and 3, and counts the jumps that wait at most 0.25, whose probability is
#! 1 - exp(-1), and the jumps to the second event, whose probability is 3/4.
#! Over 4000 positions each frequency must lie within four binomial
#! standard deviations of its probability, 0.031 and 0.028.
program jump_cell(tick, counts_prev) : Tick * Count -> Count
    let jump <- program next_jump[2](rates)
    let add <- jump_tally(jump)
    let counts = counts_prev + add
    return counts

define jump_run = scan(jump_cell, init=c0)

program jump_frequency(rates : Real[Fin 2], which : Int) : Tick -> Fraction
    let c0 = [0.0, 0.0]
    let counts <- apply jump_run [rates, c0]
    let fraction = counts[which] / 4000.0
    return fraction

define jump_tally(drawn : D.Result[JumpProblem, D.Option[Jump]]) : Real[Fin 2] !{} =
    case drawn
        D.Ok(D.Some(jump)) =>
            return [real(jump.elapsed <= 0.25), real(jump.event == 1)]
        _ =>
            return [0.0, 0.0]

define draw_ticks() : Int[Fin 4000] !{} =
    return for i : Fin 4000. 0

test "seeded jumps wait at most 0.25 as often as an exponential clock of the total rate" [numbers=float64, seed=41] =
    expect jump_frequency(draw_ticks(), [1.0, 3.0], 0) == 0.6321205588285577 within 0.031

test "seeded jumps choose each event in proportion to its rate" [numbers=float64, seed=43] =
    expect jump_frequency(draw_ticks(), [1.0, 3.0], 1) == 0.75 within 0.028
```

The second test checks the sampler. A negative or infinite rate is refused as `InvalidRates`, and rates that are all zero end the sequence with `Ok(None)`. The test makes no draw, since `qvr test` installs no handler for the `Random` effect, and so it does not check which event the sampler returns or how long it waits. This module does not score a path with possible events. [The SWIFT example](examples/swift.qvr.md) checks `jump_score` for one event against the score of an exponential race in `chronometry.races`, and `path_score` for a path of two events and a final interval.

```qvr
define jump_law(r0 : Int, r1 : Int, wait : Int, event : Int) : Bool !{} =
    let rates = [1.0 + real(r0), real(r1)]
    let elapsed = 0.25 * real(wait)
    let total = sum(rates)
    let scored <- jump_score[2](rates, elapsed, event)
    let rate = rates[event]
    case scored
        D.Ok(score) =>
            if rate > 0.0 then
                return abs(score - (log(rate) - elapsed * total)) < 1e-12
            else
                return exp(score) == 0.0
        D.Err(_) =>
            return false

property "the jump program's weight is the log rate of the event minus the total rate times the wait" [numbers=float64] forall (r0 : Int in [0, 1, 3], r1 : Int in [0, 2], wait : Int in [0, 1, 4], event : Int in [0, 1]) =
    expect jump_law(r0, r1, wait, event)

define path_law() : Bool !{} =
    let first : PathStep[2] = {rates = [2.0, 3.0], jump = {elapsed = 0.5, event = 0}}
    let second : PathStep[2] = {rates = [0.0, 4.0], jump = {elapsed = 0.25, event = 1}}
    let scored <- path_score[2, 2]([first, second], [1.0, 0.0], 2.0)
    let faster <- path_score[2, 2]([first, second], [1.5, 2.0], 2.0)
    let expected = (log(2.0) - 0.5 * 5.0) + (log(4.0) - 0.25 * 4.0) - 2.0 * 1.0
    let censored = (log(2.0) - 0.5 * 5.0) + (log(4.0) - 0.25 * 4.0) - 2.0 * 3.5
    case (scored, faster)
        (D.Ok(path), D.Ok(other)) =>
            return abs(path - expected) < 1e-12 && abs(other - censored) < 1e-12
        _ =>
            return false

test "the path program's weight is the sum of the jump scores and the censored final wait" [numbers=float64] =
    expect path_law()
```
