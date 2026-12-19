---
title: "Sequences of random events"
description: "Samples and scores continuous-time event sequences whose rates change after each event, including the final interval without an event."
---

Some models of eye movements consist of discrete events at random times: a word's processing advances one step, or a saccade is triggered. Each possible event has a rate, and the rates change whenever an event occurs. This module samples such sequences and scores them when they are fully observed.

## One event

While the rates $r_1, \ldots, r_K$ stay fixed, the waiting time $u$ until the next event is exponential with rate $R = \sum_k r_k$, and the event is $j$ with probability $r_j/R$, independently of $u$. The joint log density is

$$\log\big(R e^{-Ru}\big) + \log \frac{r_j}{R} = \log r_j - uR.$$

`next_jump` samples a waiting time and an event, and it returns no event if every rate is zero. `jump_score` gives the log density, which is $-\infty$ for an event whose rate is zero. `wait_score` gives the log probability $-uR$ that nothing happens for a time $u$.

## A path

For a sequence of events, where the rates before event $i$ are $r^{(i)}$, followed by a final interval of length $u^{*}$ without an event,

$$\log p = \sum_i \Big(\log r^{(i)}_{j_i} - u_i R^{(i)}\Big) - u^{*} R^{*}.$$

`path_score` computes this from a tensor of steps, each holding the rates in force and the observed jump. It folds the jump scores along the steps and adds the score of the final interval once. The caller supplies the rates, which usually depend on the events so far. The final term matters whenever observation ends at a fixed time, since the absence of further events is also informative. With no steps, only the final interval is scored, and a step whose event is impossible makes the whole path impossible.

[`chronometry.races`](https://github.com/quivers-dev/timeseries/blob/main/packages/chronometry/chronometry/races.qvr.md) scores a race among processes with other distributions of finishing times.

```qvr
import std.data as D
import std.math as M

instance random : Random

define valid_rates[Event : Nat](rates : Real[Fin Event], total : Real) : Bool !{} =
    let finite <- M.finite(total)
    return finite && sum(real(rates < 0.0)) == 0.0

export define jump_score[Event : Nat](
    rates : Real[Fin Event], elapsed : Real, event : Int,
) : Real !{} =
    let infinity <- M.inf()
    let impossible = -infinity
    let total = sum(rates)
    let valid <- valid_rates[Event](rates, total)
    let timed <- M.finite(elapsed)
    if event < 0 || event >= length(rates) || elapsed < 0.0 || timed == false || valid == false then
        return impossible
    else
        let rate = rates[event]
        if rate <= 0.0 then
            return impossible
        else
            return log(rate) - elapsed * total

export record Jump {elapsed : Real, event : Int}

export family JumpProblem : Type
    constructor InvalidRates : JumpProblem

export family PathStep[Event : Nat] : Type = {rates : Real[Fin Event], jump : Jump}

export define next_jump[Event : Nat](rates : Real[Fin Event]) : D.Result[JumpProblem, D.Option[Jump]] !{random} =
    let total = sum(rates)
    let valid <- valid_rates[Event](rates, total)
    if valid == false then
        return D.Err(InvalidRates)
    else
        if total == 0.0 then
            return D.Ok(D.None)
        else
            let elapsed <- perform random.sample[Real](site("jump.wait"), Exponential(rate=total))
            let event <- perform random.sample[Int](site("jump.event"), Categorical(probs=rates / total))
            let jump : Jump = {elapsed = elapsed, event = event}
            return D.Ok(D.Some(jump))

export define wait_score[Event : Nat](rates : Real[Fin Event], elapsed : Real) : Real !{} =
    let total = sum(rates)
    let valid <- valid_rates[Event](rates, total)
    let timed <- M.finite(elapsed)
    if valid && timed && elapsed >= 0.0 then
        return -elapsed * total
    else
        let infinity <- M.inf()
        return -infinity

define add_jump[Event : Nat](total : Real, step : PathStep[Event]) : Real !{} =
    let score <- jump_score[Event](step.rates, step.jump.elapsed, step.jump.event)
    return total + score

export define path_score[Event : Nat, Step : Nat](
    steps : (PathStep[Event])[Fin Step], terminal_rates : Real[Fin Event], terminal_elapsed : Real,
) : Real !{} =
    let jumps <- fold(steps, 0.0, total -> step -> add_jump(total, step))
    let terminal <- wait_score[Event](terminal_rates, terminal_elapsed)
    return jumps + terminal
```

## Examples

Without any jump, a path observed for 2 units at total rate 1 has log probability $-2$. A step whose event has rate zero, or whose event is not one of the possible events, gives a path of probability zero, whatever the final interval.

```qvr
define edge_paths() : Bool !{} =
    let disabled : PathStep[2] = {rates = [0.0, 4.0], jump = {elapsed = 0.25, event = 0}}
    let unknown : PathStep[2] = {rates = [1.0, 4.0], jump = {elapsed = 0.25, event = 2}}
    let quiet <- path_score[2, 0](for i : Fin 0. disabled, [1.0, 0.0], 2.0)
    let blocked <- path_score[2, 1]([disabled], [0.0, 0.0], 2.0)
    let invalid <- path_score[2, 1]([unknown], [0.0, 0.0], 2.0)
    return quiet == -2.0 && exp(blocked) == 0.0 && exp(invalid) == 0.0

test "an empty path scores only the final interval and an impossible step excludes the path" [numbers=float64] =
    expect edge_paths()
```
