---
title: "The SWIFT counters"
description: "States the parameters, counters, transitions and rates of the SWIFT model, and scores a segment of a history as a path of its jump process."
---

A likelihood for SWIFT needs the probability of any stretch of the model's history, and that probability depends on the state of the model after each transition of the stretch and on the rates that held before it. It thus needs a statement of the state, of the change that each transition makes to it, and of the rate of every transition.

We follow the formulation of SWIFT by [Seelig et al. (2020, §2)](https://doi.org/10.1016/j.jmp.2019.102313), in which the state of the model is a vector of counters: one each for the timer, the labile and the nonlabile stage of saccade programming and the execution of the saccade, and one for the processing of each word. A transition moves one counter by one step, and the rate of each counter depends on the whole state. The section, equation and table numbers that we cite are those of the preprint of that paper ([arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)).

This example states the parameters of the model, the line of text, the counters, the change that each transition makes to them, and their rates. It then scores a segment of a history, run from a given starting state, as a [path](../jumps.qvr.md#a-path) of timed events. [The SWIFT likelihood of a history](swift_likelihood.qvr.md) sums these scores over the unobserved targets of the saccades, and [The SWIFT model](swift.qvr.md) checks the functions of the package that the rates call.

The imports below bring in the three modules of the package that provide the rates, the target weights and the program for a path, together with `std.data`, which provides the option type of a stage counter, and `std.weights`, whose `weigh` handler reads the weight of a path.

```qvr
import reading.activation as A
import reading.jumps as J
import reading.targeting as T
import std.data as D
import std.weights as weights
```

## Parameters and the line of text

`SwiftParams` holds the parameters of the restricted model that [Seelig et al. (2020, §2.6)](https://doi.org/10.1016/j.jmp.2019.102313) use for their simulations. Table 2 of that paper lists eleven of them: $\alpha$, $\beta$, $\delta_0$, $\eta$, $t_{\mathrm{sac}}$, $h$, $\tau_l$, $\tau_n$, $\tau_x$, $R$ and $M$. The numbers of steps of the counters are those of §2.6, the target power is the exponent $\gamma$ of the selection rule (§2.1, Eq. 6), and the landing law is that of §2.5.

The record gives each of the timer, the labile stage, the nonlabile stage and the execution of the saccade a number of steps and a mean duration, and it gives the activation of a word a number of steps. Its remaining fields are the inhibition $h$ of the timer, the intercept $\alpha$ and the frequency slope $\beta$ of the activation ceilings, the half-width `span` of the processing span, which the example takes to be the same on both sides of the gaze, the length exponent $\eta$, the target power, the refixation factor $R$, the mislocation factor $M$, and a `T.LinearLanding` record for the landing law.

Table 2 lists no decay constant $\omega$. We infer from its absence that the global decay of activation of §2.4 is not part of the restricted model, and the example has none.

A `Line[Word, Letter]` holds the text: the letter positions of each word, padded to a common length with a mask `present`, the center and the log frequency of each word, and the largest log frequency of the corpus.

## Counters, transitions and rates

A `Transition` holds the time `elapsed` since the previous transition and the number `event` of the counter that moved, which is 0 for the timer, 1, 2 and 3 for the labile stage, the nonlabile stage and the execution of the saccade, and $4 + j$ for word $j$. A line of `Word` words thus has `Word + 4` counters. The declarations below take this number as the static extent `Event`, and `chain` of [The SWIFT likelihood of a history](swift_likelihood.qvr.md#the-programs-and-the-score) supplies it as `nat_add(Word, 4)`.

A `Counters` record holds the state after a transition. Beside the counters, the gaze and the fixated word, it holds the factor by which the mean duration of the running labile stage is multiplied, the target weights at the last selection, the launch site of the last saccade program, and the rates that governed the transition.

The counters move as follows.

- The timer advances one step at a time. At its last step it returns to zero and starts a labile stage at its first step, in place of any labile stage that is running.
- When the labile stage ends, the target is selected, with the log weights that `T.target_log_weights` gives the activations at that moment, and the nonlabile stage starts.
- When the nonlabile stage ends, the saccade starts, and its launch site is the gaze at that moment.
- The last step of the execution counter ends the saccade. The eyes are then at the observed landing position, and the fixated word is the word whose center is nearest to it, which `nearest_word` finds.
- The counter of a word rises one step at a time to the number of activation steps and then falls one step at a time to zero, after which the word is done. The activation of the word is its ceiling, from `A.activation_ceiling`, times the fraction of the steps that its counter has reached.

`counter_rates` gives the rate of every counter in a state ([Seelig et al., 2020, Table 1](https://doi.org/10.1016/j.jmp.2019.102313)). The rate of the timer is `A.timer_rate` at the activation of the fixated word. The rate of a running stage is its number of steps divided by its mean duration, where the mean of a labile stage is first multiplied by its factor, and the rate of an unfinished word is its processing rate, from `A.word_rates`, times the number of activation steps divided by the intercept. The factor of a labile stage is one unless a refixation or a mislocated fixation started the stage ([Seelig et al., 2020, §3.2, Eq. 25](https://doi.org/10.1016/j.jmp.2019.102313)), and [The SWIFT likelihood of a history](swift_likelihood.qvr.md#refixations-and-mislocated-fixations) sets it.

Two of these rates are zero for part of the time. A labile stage at its last step pauses while a nonlabile stage or a saccade runs ([Seelig et al., 2020, §3.2, case 1](https://doi.org/10.1016/j.jmp.2019.102313)), so that a history in which it ends during that time has probability zero. A word whose activation is still rising pauses during a saccade, while a word whose activation is falling continues ([Seelig et al., 2020, §2.4](https://doi.org/10.1016/j.jmp.2019.102313)).

## The score of a segment

`segment_run` runs the transitions from position `first` to position `last` of a history from the counters `start`, followed by an interval of `final_wait` without a transition. It returns a `Run`, which holds the log probability of the segment, the counters at its end and their timer step. The log probability is the weight of the program `J.jump_path` on the waits and the events of the segment, at the rates that `counter_rates` gives in the state before each transition and, for the final interval, in the state at the end.

The segment is padded to the length of the history. A padded position is a jump at a unit rate after no time, which has probability one, and it leaves the counters unchanged.

Every definition on this page has the empty effect row, and none validates its arguments. `history_score` of [The SWIFT likelihood of a history](swift_likelihood.qvr.md#the-programs-and-the-score) validates the parameters and the history before any segment is run.

The block below defines the records `SwiftParams` and `Transition`, the families `Line`, `Counters` and `Run`, `nearest_word`, `counter_rates`, the private rules for the five kinds of transition, and `segment_run`.

```qvr
#! The parameters of the restricted model of Seelig et al. (2020, Section
#! 2.6): the eleven of its Table 2 (the mean durations of the timer, the two
#! saccade stages and the execution; the foveal inhibition of the timer; the
#! intercept and frequency slope of the ceilings; the half-width of the
#! processing span; the length exponent; the refixation factor R; and the
#! mislocation factor M), the numbers of steps of Section 2.6, the target
#! power of Section 2.1 and the landing law of Section 2.5. Table 2 lists no
#! decay constant, so the model is taken to have no global decay.
export record SwiftParams {timer_steps : Int, timer_mean : Real, inhibition : Real, labile_steps : Int, labile_mean : Real, nonlabile_steps : Int, nonlabile_mean : Real, execution_steps : Int, execution_mean : Real, activation_steps : Int, intercept : Real, slope : Real, span : Real, length_exponent : Real, power : Real, refixation : Real, mislocation : Real, landing : T.LinearLanding}

#! A line of text: each word's letter positions, padded to a common length
#! with `present` marking the letters, its center, its log frequency, and
#! the largest log frequency of the corpus.
export family Line[Word : Nat, Letter : Nat] : Type = {characters : Real[Fin Word, Fin Letter], present : Bool[Fin Word, Fin Letter], centers : Real[Fin Word], log_frequency : Real[Fin Word], max_log_frequency : Real}

#! One observed transition: the time since the previous one and the counter
#! that moved, 0 the timer, 1 to 3 the labile, nonlabile and execution
#! stages, and 4 + j word j.
export record Transition {elapsed : Real, event : Int}

#! The counters after a transition, with the factor f by which the mean
#! duration of the running labile stage is multiplied, the target weights
#! at the last selection, the launch site of the last saccade program, and
#! the rates that governed the transition.
export family Counters[Word : Nat, Event : Nat] : Type = {timer : Int, labile : D.Option[Int], nonlabile : D.Option[Int], execution : D.Option[Int], words : Int[Fin Word], falling : Bool[Fin Word], done : Bool[Fin Word], gaze : Real, fixated : Int, labile_factor : Real, launch : Real, aim : Real[Fin Word], applied : Real[Fin Event]}

#! A stage counter after one step: running one step further, or ended at
#! its last step. A stage that is not running does not move.
define stepped(counter : D.Option[Int], last : Int) : D.Option[Int] !{} =
    case counter
        D.Some(n) =>
            if n + 1 >= last then
                return D.None
            else
                return D.Some(n + 1)
        D.None =>
            return D.None

define ends(counter : D.Option[Int], last : Int) : Bool !{} =
    case counter
        D.Some(n) =>
            return n + 1 >= last
        D.None =>
            return false

export define nearest_word[Word : Nat](centers : Real[Fin Word], gaze : Real) : Int !{} =
    return int(argmin(abs(centers - gaze)))

#! The activations: each word's ceiling times the fraction of its counter.
define activations[Word : Nat, Event : Nat](p : SwiftParams, ceilings : Real[Fin Word], s : Counters[Word, Event]) : Real[Fin Word] !{} =
    return ceilings * real(s.words) / real(p.activation_steps)

#! The rate of every counter in a state (Seelig et al., 2020, Table 1): the
#! timer slowed by the activation of the fixated word, each running stage at
#! its number of steps over its mean duration, and each unfinished word at
#! its processing rate scaled by the number of activation steps over the
#! intercept. The mean duration of a labile stage is multiplied by its
#! factor f, which is f^r = 1/R for a stage a refixation started, f^m = 1/M
#! for one a mislocated fixation started, and 1 otherwise (Section 3.2, case
#! 3, Eq. 25). A labile stage at its last step pauses while a nonlabile
#! stage or a saccade runs (Section 3.2, case 1), and a word still rising
#! pauses during a saccade (Section 2.4).
export define counter_rates[Word : Nat, Letter : Nat, Event : Nat](
    p : SwiftParams, line : Line[Word, Letter], ceilings : Real[Fin Word], s : Counters[Word, Event],
) : Real[Fin Event] !{} =
    let activation <- activations[Word, Event](p, ceilings, s)
    let timer <- A.timer_rate(p.timer_steps, p.timer_mean, activation[s.fixated], p.intercept, p.inhibition)
    let labile_on <- D.is_some(s.labile)
    let nonlabile_on <- D.is_some(s.nonlabile)
    let executing <- D.is_some(s.execution)
    let last_step <- ends(s.labile, p.labile_steps)
    let paused = last_step && (nonlabile_on || executing)
    let labile = select(labile_on && not paused, real(p.labile_steps) / (p.labile_mean * s.labile_factor), 0.0)
    let nonlabile = select(nonlabile_on, real(p.nonlabile_steps) / p.nonlabile_mean, 0.0)
    let execution = select(executing, real(p.execution_steps) / p.execution_mean, 0.0)
    let processing <- A.word_rates[Word, Letter](line.characters, line.present, s.gaze, p.span, p.span, p.length_exponent)
    let moving = (1.0 - real(s.done)) * (1.0 - real(executing) * (1.0 - real(s.falling)))
    let words = real(p.activation_steps) / p.intercept * processing * moving
    let stages = [timer, labile, nonlabile, execution]
    return for k : Fin Event. select(int(k) < 4, stages[min(int(k), 3)], words[max(int(k) - 4, 0)])

define timer_event[Word : Nat, Event : Nat](p : SwiftParams, s : Counters[Word, Event]) : Counters[Word, Event] !{} =
    let next = s.timer + 1
    if next >= p.timer_steps then
        let fresh : D.Option[Int] = D.Some(0)
        return (((s \ timer) \ labile) \ labile_factor) ++ {timer = 0, labile = fresh, labile_factor = 1.0}
    else
        return (s \ timer) ++ {timer = next}

define labile_event[Word : Nat, Event : Nat](p : SwiftParams, ceilings : Real[Fin Word], s : Counters[Word, Event]) : Counters[Word, Event] !{} =
    let ending <- ends(s.labile, p.labile_steps)
    let labile <- stepped(s.labile, p.labile_steps)
    if ending then
        let activation <- activations[Word, Event](p, ceilings, s)
        let aim <- T.target_log_weights[Word](activation, p.power)
        let fresh : D.Option[Int] = D.Some(0)
        return (((s \ labile) \ nonlabile) \ aim) ++ {labile = labile, nonlabile = fresh, aim = aim}
    else
        return (s \ labile) ++ {labile = labile}

define nonlabile_event[Word : Nat, Event : Nat](p : SwiftParams, s : Counters[Word, Event]) : Counters[Word, Event] !{} =
    let ending <- ends(s.nonlabile, p.nonlabile_steps)
    let nonlabile <- stepped(s.nonlabile, p.nonlabile_steps)
    if ending then
        let fresh : D.Option[Int] = D.Some(0)
        return (((s \ nonlabile) \ execution) \ launch) ++ {nonlabile = nonlabile, execution = fresh, launch = s.gaze}
    else
        return (s \ nonlabile) ++ {nonlabile = nonlabile}

#! A step of the saccade. The end of a saccade is the last transition of a
#! segment, and its landing is applied where the next segment starts.
define execution_event[Word : Nat, Event : Nat](p : SwiftParams, s : Counters[Word, Event]) : Counters[Word, Event] !{} =
    let execution <- stepped(s.execution, p.execution_steps)
    return (s \ execution) ++ {execution = execution}

define word_event[Word : Nat, Event : Nat](p : SwiftParams, s : Counters[Word, Event], word : Int) : Counters[Word, Event] !{} =
    let chosen = for i : Fin Word. int(i) == word
    let step = select(s.falling, -1, 1)
    let words = select(chosen, s.words + step, s.words)
    let peaked = chosen && words >= p.activation_steps
    let emptied = chosen && s.falling && words <= 0
    return (((s \ words) \ falling) \ done) ++ {words = words, falling = s.falling || peaked, done = s.done || emptied}

#! The counters after one observed transition, recording the rates that
#! governed it.
define advance[Word : Nat, Letter : Nat, Event : Nat](
    p : SwiftParams, line : Line[Word, Letter], ceilings : Real[Fin Word], s : Counters[Word, Event], t : Transition,
) : Counters[Word, Event] !{} =
    let applied <- counter_rates[Word, Letter, Event](p, line, ceilings, s)
    let fresh = (s \ applied) ++ {applied = applied}
    if t.event == 0 then
        timer_event[Word, Event](p, fresh)
    else
        if t.event == 1 then
            labile_event[Word, Event](p, ceilings, fresh)
        else
            if t.event == 2 then
                nonlabile_event[Word, Event](p, fresh)
            else
                if t.event == 3 then
                    execution_event[Word, Event](p, fresh)
                else
                    word_event[Word, Event](p, fresh, t.event - 4)

#! The counters after a padded position: advanced by its transition if it
#! holds one, and unchanged otherwise.
define held_advance[Word : Nat, Letter : Nat, Event : Nat](
    p : SwiftParams, line : Line[Word, Letter], ceilings : Real[Fin Word], s : Counters[Word, Event], t : Transition, present : Bool,
) : Counters[Word, Event] !{} =
    if present then
        advance[Word, Letter, Event](p, line, ceilings, s, t)
    else
        return s

#! The counters after the last position, or the starting counters if there
#! is none.
define final_counters[Word : Nat, Event : Nat, Step : Nat](start : Counters[Word, Event], states : (Counters[Word, Event])[Fin Step]) : Counters[Word, Event] !{} =
    if length(states) == 0 then
        return start
    else
        return states[length(states) - 1]

define path_weight[Event : Nat, Step : Nat](
    rates : Real[Fin Step, Fin Event], waits : Real[Fin Step], events : Int[Fin Step], terminal : Real[Fin Event], final_wait : Real,
) : Int * LogWeight !{} =
    handle score with weights.weigh in
        J.jump_path[Event, Step](rates, waits, from_int[Fin Event](events), terminal, final_wait)

#! A segment of a history run from one starting state: the log probability
#! of its transitions and final interval as a path of the counters' jump
#! process, the counters at its end, and their timer step. The labile
#! stage it ends with is that of the counters, `last.labile`.
export family Run[Word : Nat, Event : Nat] : Type = {score : Real, last : Counters[Word, Event], timer : Int}

#! The segment of the transitions from `first` to `last` of a history, run
#! from `start`, followed by a final interval of `final_wait`. The segment
#! is padded to the length of the history, and a padded position is a jump
#! of a unit rate after no time, of probability one.
export define segment_run[Word : Nat, Letter : Nat, Event : Nat, Step : Nat](
    p : SwiftParams, line : Line[Word, Letter], ceilings : Real[Fin Word], start : Counters[Word, Event],
    transitions : Transition[Fin Step], first : Int, last : Int, final_wait : Real,
) : Run[Word, Event] !{} =
    let elapsed = map(transitions, t -> t.elapsed)
    let counters = map(transitions, t -> t.event)
    let source = for j : Fin Step. min(first + int(j), length(transitions) - 1)
    let present = for j : Fin Step. first + int(j) <= last
    let waits = for j : Fin Step. select(present[j], elapsed[source[j]], 0.0)
    let events = for j : Fin Step. select(present[j], counters[source[j]], 0)
    let padded : Transition[Fin Step] = for j : Fin Step. {elapsed = waits[j], event = events[j]}
    let states <- scan(for j : Fin Step. int(j), start, s -> j -> held_advance(p, line, ceilings, s, padded[j], present[j]))
    let unit_rate = for k : Fin Event. select(int(k) == 0, 1.0, 0.0)
    let applied = map(states, s -> s.applied)
    let rates = for j : Fin Step. select(present[j], applied[j], unit_rate)
    let end <- final_counters[Word, Event, Step](start, states)
    let terminal <- counter_rates[Word, Letter, Event](p, line, ceilings, end)
    let path <- path_weight[Event, Step](rates, waits, events, terminal, final_wait)
    return {score = weight_value(path[1]), last = end, timer = end.timer}
```

## Examples

The test evaluates `counter_rates` at three states of a line of three words whose ceilings are 50, 40 and 30. The timer has 3 steps, the labile, nonlabile and execution stages have 2, 3 and 2 steps, and the activation has 4 steps, so that a rate computed from the steps of the wrong stage would differ from the expected one. In each state the gaze is at 1, word 0 is rising at step 2, word 1 is falling at step 3, and word 2 is at step 1.

In the first state a labile stage at its first step runs with the factor $1/R$ of a refixation, where $R = 0.9$, and word 2 is done. In the second the labile stage is at its last step and pauses while the saccade runs, and the rising word 0 pauses with it while the falling word 1 does not. In the third the same stage pauses while the nonlabile stage runs, no word is done, and word 1 is fixated, so that its activation slows the timer.

The test requires the seven rates of each state to agree with reference values, with the absolute differences summing to less than $10^{-15}$. `swift_rates` in `checks/test_reference_values.py` recomputes the reference values from Table 1 with the Python standard library.

```qvr
#! The parameters of the direct test of `counter_rates`: a timer of 3
#! steps, labile, nonlabile and execution stages of 2, 3 and 2 steps, and 4
#! activation steps, so that a stage taken for another shows in its rate.
define rates_params() : SwiftParams !{} =
    return {timer_steps = 3, timer_mean = 250.0, inhibition = 0.6, labile_steps = 2, labile_mean = 100.0, nonlabile_steps = 3, nonlabile_mean = 50.0, execution_steps = 2, execution_mean = 20.0, activation_steps = 4, intercept = 50.0, slope = 0.0, span = 8.0, length_exponent = 0.5, power = 1.0, refixation = 0.9, mislocation = 1.5, landing = {shift_intercept = 0.5, shift_slope = 0.25, spread_intercept = 1.0, spread_slope = 0.5}}

#! Three words: letters at 0 and 2, a letter at 5 beside a padded slot, and
#! a letter at 7.
define rates_line() : Line[3, 2] !{} =
    return {characters = [[0.0, 2.0], [5.0, 0.0], [7.0, 0.0]], present = [[true, true], [true, false], [true, false]], centers = [1.0, 5.0, 7.0], log_frequency = [0.0, 0.0, 0.0], max_log_frequency = 1.0}

#! A state at gaze 1 in which word 0 is rising at step 2, word 1 is falling
#! at step 3, and word 2 is at step 1.
define rates_state(labile : D.Option[Int], nonlabile : D.Option[Int], execution : D.Option[Int], stretch : Real, done : Bool[Fin 3], fixated : Int) : Counters[3, 7] !{} =
    return {timer = 0, labile = labile, nonlabile = nonlabile, execution = execution, words = [2, 3, 1], falling = [false, true, false], done = done, gaze = 1.0, fixated = fixated, labile_factor = stretch, launch = 0.0, aim = [0.0, 0.0, 0.0], applied = for k : Fin 7. 0.0}

define rates_close(rates : Real[Fin 7], expected : Real[Fin 7]) : Bool !{} =
    return sum(abs(rates - expected)) < 1e-15

#! The rates of three states with ceilings 50, 40 and 30, recomputed by
#! `swift_rates` in checks/test_reference_values.py. In the first, a labile
#! stage at its first step runs with factor 1/R and word 2 is done. In the
#! second, the labile stage at its last step pauses while the saccade runs,
#! and the rising word 0 pauses with it while the falling word 1 does not.
#! In the third, the same stage pauses while the nonlabile stage runs, no
#! word is done, and word 1 is fixated, so that its activation slows the
#! timer.
define counter_rates_fixture() : Bool !{} =
    let p <- rates_params()
    let line <- rates_line()
    let ceilings = [50.0, 40.0, 30.0]
    let none : D.Option[Int] = D.None
    let first : D.Option[Int] = D.Some(0)
    let last : D.Option[Int] = D.Some(1)
    let labile <- rates_state(first, none, none, 1.0 / 0.9, [false, false, true], 0)
    let saccade <- rates_state(last, none, first, 1.0, [false, false, true], 0)
    let program <- rates_state(last, first, none, 1.0, [false, false, false], 1)
    let a <- counter_rates[3, 2, 7](p, line, ceilings, labile)
    let b <- counter_rates[3, 2, 7](p, line, ceilings, saccade)
    let c <- counter_rates[3, 2, 7](p, line, ceilings, program)
    let x <- rates_close(a, [0.00923076923076923, 0.018, 0.0, 0.0, 0.010440873565957616, 0.005625, 0.0])
    let y <- rates_close(b, [0.00923076923076923, 0.0, 0.0, 0.1, 0.0, 0.005625, 0.0])
    let z <- rates_close(c, [0.008823529411764707, 0.0, 0.06, 0.0, 0.010440873565957616, 0.005625, 0.00328125])
    return x && y && z

test "each counter's rate follows Table 1, with a labile stage at its last step paused during a saccade program" [numbers=float64] =
    expect counter_rates_fixture()
```

## References

- Seelig, S. A., Rabe, M. M., Malem-Shinitski, N., Risse, S., Reich, S., & Engbert, R. (2020). Bayesian parameter estimation for the SWIFT model of eye-movement control during reading. *Journal of Mathematical Psychology*, 95, 102313. [doi:10.1016/j.jmp.2019.102313](https://doi.org/10.1016/j.jmp.2019.102313) Preprint: [arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)
