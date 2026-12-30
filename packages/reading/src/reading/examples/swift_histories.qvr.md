---
title: "SWIFT histories with enumerated likelihoods"
description: "Scores twelve SWIFT histories whose likelihoods are known by enumeration over the targets of their saccades, and checks the refusals of the score and the rule that reads the labile stage at a landing."
---

[The SWIFT likelihood of a history](swift_likelihood.qvr.md) sums over the unobserved targets of the saccades with a chain over the saccades. An error in that chain would change the value of the likelihood without making the computation fail, and so the value must be compared with one that is computed in another way. This example scores twelve histories whose likelihoods are also computed by enumerating every sequence of targets.

We first state the line of text and the parameters that the histories share, and then the twelve histories. We then check what the score refuses, how the chain reads the labile stage at a landing, and the assumption on which that reading depends.

The imports bring in the parameters, the line of text and the transitions of [The SWIFT counters](swift_counters.qvr.md), the activation ceilings of [`reading.activation`](../activation.qvr.md), and the record of a linear landing law of [`reading.targeting`](../targeting.qvr.md). From the page of the likelihood they bring in `history_score` and its two problems, the family `Starts`, and the functions `first_starts`, `segment_runs`, `next_starts`, `landing_flags`, and `landing_labile`, which the tests of the labile stage call directly.

```qvr
import reading.activation as A
import reading.examples.swift_counters (Line, SwiftParams, Transition)
import reading.examples.swift_likelihood (InvalidHistory, InvalidParameters, Starts, first_starts, history_score, landing_flags, landing_labile, next_starts, segment_runs)
import reading.targeting as T
import std.data as D
import std.math as M
```

## The line of text and the parameters

Unless a history states otherwise, it reads a line of two one-letter words centered at 0 and 6, both of log frequency 0, so that both ceilings are 50. In `fixture_params` the timer, each stage and the activation have one step, and the mean durations of the timer, the labile stage, the nonlabile stage and the execution are 250, 100, 50 and 20.

The remaining parameters, in the notation of [The SWIFT counters](swift_counters.qvr.md#parameters-and-the-line-of-text), are $h = 0.6$, $\alpha = 50$, $\beta = 0.75$, a span of 8, $\eta = 0.5$, $\gamma = 1$, $R = 0.9$ and $M = 1.5$, with a landing shift of $0.5 - 0.25d$ and a landing spread of $1 + 0.5d$ at launch distance $d$. Every likelihood is compared to within $10^{-12}$.

## Twelve histories

Eight tests score histories of these two words, and `checks/test_reference_values.py` recomputes each value with `swift_enumerated`, which runs the counters once for every sequence of targets and sums the probabilities.

- In the first history both words rise, the timer and the three stages end in turn, the saccade lands at $5.5$ on the second word, and nothing happens for 12 more units. Each word is the target with probability one half, and the landing is mislocated if the saccade was aimed at the first word. The log likelihood is $-35.232006694391124$.
- A landing at $0.5$ on the first word, which was fixated before, is a refixation. The labile stage that it starts ends after 25 units, and the second word, still rising, pauses during the saccade. The value is $-31.179700202426066$.
- A labile stage that the timer starts while the previous program is in its nonlabile stage pauses at its last step through that stage and the saccade, and ends after the landing. The value is $-38.1672103393766$.
- A landing on the first word that was aimed at the second is both a refixation and mislocated, and it takes the factor of the refixation. The value is $-38.8761515234922$.
- With three timer steps, a mislocated landing resets the timer, which changes the later timer transition that is its last. The value is $-63.19252500951385$.
- With two timer steps and two labile steps, two saccades carry the timer step and the labile stage from one landing to the next. The value is $-90.88929800982311$.
- With two execution steps, only the second transition of the execution counter ends the saccade. The value is $-37.24144460682522$.
- A history without a saccade scores its three transitions and its final interval, with the value $-17.060101665155834$.

Four tests use a second enumeration, `swift_counted`, which takes any line of text and any numbers of steps. The same check file confirms that it reproduces four of the values above.

- With two steps for every counter and a target power of 2, a word peaks and falls, and two saccades are launched from where the eyes are. The value is $-103.73725148614558$.
- With three words and a target power of $0.5$, a word falls to zero during the second saccade. The value is $-137.4932923315287$.
- With words of two and three letters, unequal frequencies and an initial gaze on the second word, the value is $-97.57346357791947$. The check file shows that this value changes by more than $0.1$ when the frequency slope or the length exponent is set to zero.
- With three saccades and a labile stage of two steps, the second landing is read only through the run from the reset counters, which leaves the labile stage past its first step. The value is $-73.69232602531902$.

The block below defines the shared inputs, the twelve histories and their tests. It also defines the functions that state a refusal and the test of the six parameters, which the next section describes.

```qvr
#! The parameters and line of the hand-valued histories: two one-letter
#! words at 0 and 6, both of log frequency 0, and one step for the timer,
#! each saccade stage and each activation.
define fixture_params() : SwiftParams !{} =
    let landing : T.LinearLanding = {shift_intercept = 0.5, shift_slope = 0.25, spread_intercept = 1.0, spread_slope = 0.5}
    return {timer_steps = 1, timer_mean = 250.0, inhibition = 0.6, labile_steps = 1, labile_mean = 100.0, nonlabile_steps = 1, nonlabile_mean = 50.0, execution_steps = 1, execution_mean = 20.0, activation_steps = 1, intercept = 50.0, slope = 0.75, span = 8.0, length_exponent = 0.5, power = 1.0, refixation = 0.9, mislocation = 1.5, landing = landing}

define fixture_line() : Line[2, 1] !{} =
    return {characters = [[0.0], [6.0]], present = [[true], [true]], centers = [0.0, 6.0], log_frequency = [0.0, 0.0], max_log_frequency = 1.0}

#! The fixture parameters with `timer` timer steps, `labile` labile steps
#! and `execution` saccade steps.
define stepped_params(timer : Int, labile : Int, execution : Int) : SwiftParams !{} =
    let p <- fixture_params()
    return (((p \ timer_steps) \ labile_steps) \ execution_steps) ++ {timer_steps = timer, labile_steps = labile, execution_steps = execution}

#! The score of a history from gaze 0, or negative infinity if it is
#! refused.
define scored_or_never[Step : Nat, Saccade : Nat, Timer : Nat](p : SwiftParams, history : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade]) : Real !{} =
    let line <- fixture_line()
    let scored <- history_score[2, 1, Step, Saccade, Timer](p, line, 0.0, history, final_wait, landings)
    case scored
        D.Ok(value) =>
            return value
        D.Err(_) =>
            let never <- M.inf()
            return 0.0 - never

#! Word 0 rises after 10 units and word 1 after 15, the timer ends after 20,
#! the labile stage after 30, the nonlabile stage after 5 and the saccade
#! after 8, landing at 5.5, and nothing happens for 12 more.
define first_history() : Transition[Fin 6] !{} =
    return [{elapsed = 10.0, event = 4}, {elapsed = 15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]

define history_fixture() : Real !{} =
    let p <- fixture_params()
    let history <- first_history()
    scored_or_never[6, 1, 1](p, history, 12.0, [5.5])

#! Word 0 rises after 5 units, so that it is the only target; the timer ends
#! after 20, the labile stage after 30, the nonlabile stage after 5 and the
#! saccade after 8, landing at 0.5 on word 0 again while word 1, still
#! rising, pauses. The refixation starts a labile stage whose mean duration
#! is multiplied by 1/0.9, which ends after 25, and nothing happens for 10
#! more.
define refixation_fixture() : Real !{} =
    let p <- fixture_params()
    let history : Transition[Fin 6] = [{elapsed = 5.0, event = 4}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}, {elapsed = 25.0, event = 1}]
    scored_or_never[6, 1, 1](p, history, 10.0, [0.5])

#! Word 1 rises after 5 units, so that it is the only target; the timer
#! ends after 20 and the labile stage after 30; the timer ends again after
#! 5, and the new labile stage, at its last step, pauses through the
#! nonlabile stage, which ends after 5, and the saccade, which ends after 8,
#! landing at 5.5 on word 1; the labile stage then ends after 4, and
#! nothing happens for 6 more.
define pausing_history() : Transition[Fin 7] !{} =
    return [{elapsed = 5.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 0}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}, {elapsed = 4.0, event = 1}]

define pausing_fixture() : Real !{} =
    let p <- fixture_params()
    let history <- pausing_history()
    scored_or_never[7, 1, 1](p, history, 6.0, [5.5])

#! Both words rise, after 5 and 3 units, so that each is a target with
#! weight one half; the timer ends after 20, the labile stage after 30, the
#! nonlabile stage after 5 and the saccade after 8, landing at 0.5 on word
#! 0 again. Aimed at word 1, the fixation is both a refixation and
#! mislocated, and the labile stage it starts has the refixation's factor;
#! it ends after 25, and nothing happens for 10 more.
define refixated_and_mislocated() : Real !{} =
    let p <- fixture_params()
    let history : Transition[Fin 7] = [{elapsed = 5.0, event = 4}, {elapsed = 3.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}, {elapsed = 25.0, event = 1}]
    scored_or_never[7, 1, 1](p, history, 10.0, [0.5])

#! With three timer steps, both words rise, the timer ends after its third
#! step, the labile stage ends, the timer steps once during the nonlabile
#! stage and the saccade, and the saccade lands at 3.1 on word 1. Aimed at
#! word 0 the landing is mislocated and resets the timer, so the next two
#! timer steps do not end it; aimed at word 1 the timer goes on from its
#! first step and the second of them ends it. A labile stage then ends
#! after 7, and nothing happens for 3 more.
define reset_timer() : Real !{} =
    let p <- stepped_params(3, 1, 1)
    let history : Transition[Fin 12] = [{elapsed = 2.0, event = 4}, {elapsed = 3.0, event = 5}, {elapsed = 4.0, event = 0}, {elapsed = 4.0, event = 0}, {elapsed = 4.0, event = 0}, {elapsed = 10.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 3.0, event = 0}, {elapsed = 6.0, event = 3}, {elapsed = 4.0, event = 0}, {elapsed = 4.0, event = 0}, {elapsed = 7.0, event = 1}]
    scored_or_never[12, 1, 3](p, history, 3.0, [3.1])

#! Two saccades with two timer steps and two labile steps. The first lands
#! at 3.1 on word 1 while a labile stage the timer started after the
#! selection has taken one step; aimed at word 1 that stage carries over,
#! aimed at word 0 the landing restarts it. The second lands at 0.5 on word
#! 0, mislocated if aimed at word 1, and a labile stage then ends after 7,
#! with nothing for 3 more.
define two_saccades_history() : Transition[Fin 18] !{} =
    return [{elapsed = 2.0, event = 4}, {elapsed = 3.0, event = 5}, {elapsed = 4.0, event = 0}, {elapsed = 4.0, event = 0}, {elapsed = 10.0, event = 1}, {elapsed = 6.0, event = 1}, {elapsed = 4.0, event = 0}, {elapsed = 4.0, event = 0}, {elapsed = 5.0, event = 1}, {elapsed = 3.0, event = 0}, {elapsed = 5.0, event = 2}, {elapsed = 6.0, event = 3}, {elapsed = 7.0, event = 1}, {elapsed = 4.0, event = 0}, {elapsed = 5.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 6.0, event = 3}, {elapsed = 7.0, event = 1}]

define two_saccades() : Real !{} =
    let p <- stepped_params(2, 2, 1)
    let history <- two_saccades_history()
    scored_or_never[18, 2, 2](p, history, 3.0, [3.1, 0.5])

#! The first history with a saccade of two steps, each after 4: only the
#! second step of the saccade counter ends the saccade.
define two_step_saccade() : Real !{} =
    let p <- stepped_params(1, 1, 2)
    let history : Transition[Fin 7] = [{elapsed = 10.0, event = 4}, {elapsed = 15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 4.0, event = 3}, {elapsed = 4.0, event = 3}]
    scored_or_never[7, 1, 1](p, history, 12.0, [5.5])

#! No saccade: word 0 rises after 4, the timer ends after 6 and the labile
#! stage after 5, and nothing happens for 2 more.
define no_saccade() : Real !{} =
    let p <- fixture_params()
    let history : Transition[Fin 3] = [{elapsed = 4.0, event = 4}, {elapsed = 6.0, event = 0}, {elapsed = 5.0, event = 1}]
    scored_or_never[3, 0, 1](p, history, 2.0, [])

#! The fixture parameters with the given numbers of steps for the timer,
#! the three saccade stages and the activation, and the given target power.
define counted_params(timer : Int, labile : Int, nonlabile : Int, execution : Int, activation : Int, power : Real) : SwiftParams !{} =
    let p <- fixture_params()
    return ((((((p \ timer_steps) \ labile_steps) \ nonlabile_steps) \ execution_steps) \ activation_steps) \ power) ++ {timer_steps = timer, labile_steps = labile, nonlabile_steps = nonlabile, execution_steps = execution, activation_steps = activation, power = power}

#! The score of a history, or negative infinity if it is refused.
define scored_from[Word : Nat, Letter : Nat, Step : Nat, Saccade : Nat, Timer : Nat](p : SwiftParams, line : Line[Word, Letter], gaze : Real, history : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade]) : Real !{} =
    let scored <- history_score[Word, Letter, Step, Saccade, Timer](p, line, gaze, history, final_wait, landings)
    case scored
        D.Ok(value) =>
            return value
        D.Err(_) =>
            let never <- M.inf()
            return 0.0 - never

#! Two steps for every counter and target power 2, from gaze 1 on the
#! fixture line. Word 0 rises twice and word 1 once, so that word 0 peaks
#! and starts to fall; the timer ends after two steps, and the labile stage
#! ends after two, when the activations 50 and 25 make word 0 the target
#! with weight 0.8. The nonlabile stage takes two steps; word 0 falls once
#! during the saccade, which takes two steps and lands at 5 on word 1,
#! launched from 1. Word 0 falls to zero and is done, word 1 peaks, and a
#! second program, aimed at word 1 alone, is launched from 5 and lands at
#! 6.5 on word 1 again, a refixation; nothing happens for 7 more.
define stepped_fixture() : Real !{} =
    let p <- counted_params(2, 2, 2, 2, 2, 2.0)
    let line <- fixture_line()
    let history : Transition[Fin 22] = [{elapsed = 4.0, event = 4}, {elapsed = 6.0, event = 5}, {elapsed = 5.0, event = 4}, {elapsed = 10.0, event = 0}, {elapsed = 12.0, event = 0}, {elapsed = 15.0, event = 1}, {elapsed = 14.0, event = 1}, {elapsed = 3.0, event = 2}, {elapsed = 4.0, event = 2}, {elapsed = 2.0, event = 4}, {elapsed = 5.0, event = 3}, {elapsed = 4.0, event = 3}, {elapsed = 3.0, event = 4}, {elapsed = 6.0, event = 5}, {elapsed = 9.0, event = 0}, {elapsed = 8.0, event = 0}, {elapsed = 11.0, event = 1}, {elapsed = 10.0, event = 1}, {elapsed = 3.0, event = 2}, {elapsed = 2.0, event = 2}, {elapsed = 4.0, event = 3}, {elapsed = 5.0, event = 3}]
    scored_from[2, 1, 22, 2, 2](p, line, 1.0, history, 7.0, [5.0, 6.5])

#! Three one-letter words at 0, 5 and 10, from gaze 2, with three timer
#! steps, two labile steps, one nonlabile step, three execution steps,
#! three activation steps and target power 0.5. The first program is aimed
#! at words 0 and 1 with activations in the ratio 2 to 1 and lands at 4 on
#! word 1; while the second is prepared, words 0 and 1 peak and word 0
#! starts to fall, so that it is aimed at words 0 and 1 in the ratio 2 to
#! 3; word 0 falls to zero during the saccade, which is launched from 4 and
#! lands at 9 on word 2; word 1 then falls once, and nothing happens for 5
#! more.
define three_word_fixture() : Real !{} =
    let p <- counted_params(3, 2, 1, 3, 3, 0.5)
    let line : Line[3, 1] = {characters = [[0.0], [5.0], [10.0]], present = [[true], [true], [true]], centers = [0.0, 5.0, 10.0], log_frequency = [0.0, 0.0, 0.0], max_log_frequency = 1.0}
    let history : Transition[Fin 29] = [{elapsed = 4.0, event = 4}, {elapsed = 5.0, event = 5}, {elapsed = 3.0, event = 4}, {elapsed = 8.0, event = 0}, {elapsed = 9.0, event = 0}, {elapsed = 7.0, event = 0}, {elapsed = 12.0, event = 1}, {elapsed = 6.0, event = 0}, {elapsed = 10.0, event = 1}, {elapsed = 3.0, event = 2}, {elapsed = 2.0, event = 3}, {elapsed = 3.0, event = 3}, {elapsed = 2.0, event = 3}, {elapsed = 4.0, event = 5}, {elapsed = 3.0, event = 4}, {elapsed = 5.0, event = 5}, {elapsed = 6.0, event = 0}, {elapsed = 7.0, event = 0}, {elapsed = 4.0, event = 4}, {elapsed = 9.0, event = 1}, {elapsed = 8.0, event = 0}, {elapsed = 11.0, event = 1}, {elapsed = 4.0, event = 2}, {elapsed = 3.0, event = 4}, {elapsed = 2.0, event = 3}, {elapsed = 3.0, event = 4}, {elapsed = 3.0, event = 3}, {elapsed = 2.0, event = 3}, {elapsed = 5.0, event = 5}]
    scored_from[3, 1, 29, 2, 3](p, line, 2.0, history, 5.0, [4.0, 9.0])

#! Three words of two or three present letters, centered between them and
#! padded to three, with log frequencies 1, 0 and 2 of a largest 2, two
#! activation steps and target power 1.5, read from gaze 5 on word 1. The
#! first saccade lands on word 2 and the second on word 0, so the
#! frequency slope of the ceilings, the length exponent of the processing
#! rates and the word read at the initial gaze each change the value.
define lettered_fixture() : Real !{} =
    let p <- counted_params(2, 2, 1, 1, 2, 1.5)
    let line : Line[3, 3] = {characters = [[0.0, 1.0, 50.0], [5.0, 6.0, 7.0], [10.0, 11.0, 60.0]], present = [[true, true, false], [true, true, true], [true, true, false]], centers = [0.5, 6.0, 10.5], log_frequency = [1.0, 0.0, 2.0], max_log_frequency = 2.0}
    let history : Transition[Fin 19] = [{elapsed = 3.0, event = 5}, {elapsed = 2.0, event = 4}, {elapsed = 4.0, event = 6}, {elapsed = 5.0, event = 0}, {elapsed = 5.0, event = 0}, {elapsed = 6.0, event = 1}, {elapsed = 4.0, event = 5}, {elapsed = 7.0, event = 1}, {elapsed = 3.0, event = 2}, {elapsed = 4.0, event = 3}, {elapsed = 5.0, event = 0}, {elapsed = 4.0, event = 6}, {elapsed = 5.0, event = 0}, {elapsed = 6.0, event = 1}, {elapsed = 3.0, event = 6}, {elapsed = 7.0, event = 1}, {elapsed = 3.0, event = 2}, {elapsed = 4.0, event = 3}, {elapsed = 6.0, event = 0}]
    scored_from[3, 3, 19, 2, 2](p, line, 5.0, history, 4.0, [10.2, 0.7])

#! Three saccades with a labile stage of two steps and no word activity. The
#! second landing is read only through the restart run, which leaves a
#! labile stage past its first step, so the segment after it takes that
#! step from the restart.
define restart_step_fixture() : Real !{} =
    let p <- counted_params(1, 2, 1, 1, 1, 1.0)
    let line <- fixture_line()
    let history : Transition[Fin 16] = [{elapsed = 4.0, event = 0}, {elapsed = 5.0, event = 1}, {elapsed = 6.0, event = 1}, {elapsed = 3.0, event = 0}, {elapsed = 4.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 6.0, event = 3}, {elapsed = 5.0, event = 1}, {elapsed = 6.0, event = 1}, {elapsed = 3.0, event = 0}, {elapsed = 4.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 6.0, event = 3}, {elapsed = 5.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 6.0, event = 3}]
    scored_from[2, 1, 16, 3, 1](p, line, 0.0, history, 3.0, [0.4, 6.1, 6.3])

#! A labile stage that ends while the nonlabile stage of the previous
#! program runs, which the pause makes impossible.
define overlapping_history() : Transition[Fin 6] !{} =
    return [{elapsed = 10.0, event = 0}, {elapsed = 20.0, event = 1}, {elapsed = 5.0, event = 0}, {elapsed = 5.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]

#! Whether a history of six transitions and one saccade from gaze 0 is
#! refused.
define refused(p : SwiftParams, history : Transition[Fin 6], final_wait : Real, landing : Real) : Bool !{} =
    let line <- fixture_line()
    let scored <- history_score[2, 1, 6, 1, 1](p, line, 0.0, history, final_wait, [landing])
    case scored
        D.Ok(_) =>
            return false
        D.Err(_) =>
            return true

#! Whether a history of six transitions and one saccade from gaze 0 is
#! refused at the extent `Timer`.
define refused_at[Timer : Nat](p : SwiftParams, history : Transition[Fin 6], final_wait : Real, landing : Real) : Bool !{} =
    let line <- fixture_line()
    let scored <- history_score[2, 1, 6, 1, Timer](p, line, 0.0, history, final_wait, [landing])
    case scored
        D.Ok(_) =>
            return false
        D.Err(_) =>
            return true

#! Refusals: a refixation factor of zero; a negative wait; a history that
#! ends fewer saccades than it has landing positions; a mislocation factor
#! of zero; a `Timer` other than the number of timer steps; and a negative
#! final wait. The counters and the chain's states have no binders of
#! their own: their extents `Word + 4` and `2 Timer Word` are stated in the
#! types, and `checks/test_static_extents.py` shows that a chain of any
#! other number of states is refused before it runs.
define refusals() : Bool !{} =
    let p <- fixture_params()
    let wide = (p \ refixation) ++ {refixation = 0.0}
    let base : Transition[Fin 6] = [{elapsed = 10.0, event = 4}, {elapsed = 15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let accepted <- refused(p, base, 12.0, 5.5)
    let parameters <- refused(wide, base, 12.0, 5.5)
    let backwards : Transition[Fin 6] = [{elapsed = 10.0, event = 4}, {elapsed = -15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let negative <- refused(p, backwards, 12.0, 5.5)
    let unlanded : Transition[Fin 6] = [{elapsed = 10.0, event = 4}, {elapsed = 15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 5}]
    let surplus <- refused(p, unlanded, 12.0, 5.5)
    let unmoved = (p \ mislocation) ++ {mislocation = 0.0}
    let mislocation <- refused(unmoved, base, 12.0, 5.5)
    let timer <- refused_at[2](p, base, 12.0, 5.5)
    let unended <- refused(p, base, -1.0, 5.5)
    return not accepted && parameters && negative && surplus && mislocation && timer && unended

#! Whether the history of `refusals` is refused for its parameters.
define parameters_refused(p : SwiftParams) : Bool !{} =
    let line <- fixture_line()
    let base : Transition[Fin 6] = [{elapsed = 10.0, event = 4}, {elapsed = 15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let scored <- history_score[2, 1, 6, 1, 1](p, line, 0.0, base, 12.0, [5.5])
    case scored
        D.Err(InvalidParameters) =>
            return true
        _ =>
            return false

#! Each range check refuses on its own: a negative spread slope, an
#! infinite timer mean, a timer of no steps, a spread intercept of zero, a
#! negative target power and a negative inhibition.
define parameter_refusals() : Bool !{} =
    let p <- fixture_params()
    let landing = p.landing
    let infinity <- M.inf()
    let sloped = (p \ landing) ++ {landing = (landing \ spread_slope) ++ {spread_slope = -0.1}}
    let unbounded = (p \ timer_mean) ++ {timer_mean = infinity}
    let stepless = (p \ timer_steps) ++ {timer_steps = 0}
    let flat = (p \ landing) ++ {landing = (landing \ spread_intercept) ++ {spread_intercept = 0.0}}
    let inverted = (p \ power) ++ {power = -1.0}
    let disinhibited = (p \ inhibition) ++ {inhibition = -0.1}
    let accepted <- parameters_refused(p)
    let a <- parameters_refused(sloped)
    let b <- parameters_refused(unbounded)
    let c <- parameters_refused(stepless)
    let d <- parameters_refused(flat)
    let e <- parameters_refused(inverted)
    let f <- parameters_refused(disinhibited)
    return not accepted && a && b && c && d && e && f

test "each parameter outside its range is refused on its own" [numbers=float64] =
    expect parameter_refusals()

test "a fully observed history scores its transitions, final interval and landing" [numbers=float64] =
    expect history_fixture() == -35.232006694391124 within 1e-12

test "a refixation starts a labile stage at once and a rising word pauses during the saccade" [numbers=float64] =
    expect refixation_fixture() == -31.179700202426066 within 1e-12

test "a labile stage at its last step pauses through the nonlabile stage and the saccade" [numbers=float64] =
    expect pausing_fixture() == -38.1672103393766 within 1e-12

test "a fixation both a refixation and mislocated takes the refixation's factor" [numbers=float64] =
    expect refixated_and_mislocated() == -38.8761515234922 within 1e-12

test "a mislocated landing resets the timer, which changes the timer step that ends it later" [numbers=float64] =
    expect reset_timer() == -63.19252500951385 within 1e-12

test "the chain carries the timer and labile stage across two saccades" [numbers=float64] =
    expect two_saccades() == -90.88929800982311 within 1e-12

test "only the last step of a saccade ends it" [numbers=float64] =
    expect two_step_saccade() == -37.24144460682522 within 1e-12

test "counters of several steps, target power 2, a falling word and two saccades launched from where the eyes are" [numbers=float64] =
    expect stepped_fixture() == -103.73725148614558 within 1e-12

test "three words, target power one half, and a word that falls to done during the second saccade" [numbers=float64] =
    expect three_word_fixture() == -137.4932923315287 within 1e-12

test "multi-letter words with frequencies and an initial gaze on word 1 score as the sum over targets" [numbers=float64] =
    expect lettered_fixture() == -97.57346357791947 within 1e-12

test "a labile stage left past its first step by a restart is carried into the next segment" [numbers=float64] =
    expect restart_step_fixture() == -73.69232602531902 within 1e-12

test "a history without a saccade scores its transitions and final interval" [numbers=float64] =
    expect no_saccade() == -17.060101665155834 within 1e-12
```

## Refusals

Four tests check what `history_score` refuses and what it accepts. The first checks that each of six parameters outside its range is refused by itself as `InvalidParameters`: a negative spread slope, an infinite timer mean, a timer of no steps, a spread intercept of zero, a negative target power and a negative inhibition. The second checks that a history is refused for a refixation factor of zero, a mislocation factor of zero, a negative wait, a negative final wait, transitions that end no saccade where one landing is given, and a `Timer` of 2 where the timer has one step.

The third checks that a history is refused as `InvalidHistory` when a transition names counter 6 of six or counter $-1$, and when a wait, the final wait, a landing position or the gaze is infinite or not a number. The fourth checks that a history in which a labile stage ends while the nonlabile stage of the previous program runs is accepted and has probability zero.

The first of these tests is in the block above, and the block below holds the other three.

```qvr
#! The history is accepted and scored at probability zero.
define overlap_impossible() : Bool !{} =
    let p <- fixture_params()
    let history <- overlapping_history()
    let rejected <- refused(p, history, 12.0, 5.5)
    let scored <- scored_or_never[6, 1, 1](p, history, 12.0, [5.5])
    let never <- M.inf()
    return not rejected && scored == 0.0 - never

test "a labile stage cannot end while a nonlabile stage runs" [numbers=float64] =
    expect overlap_impossible()

test "out-of-range parameters and impossible histories are refused" [numbers=float64] =
    expect refusals()

#! Whether a history of six transitions and one saccade from `gaze` is
#! refused as a history, not for its parameters.
define history_refused(p : SwiftParams, history : Transition[Fin 6], final_wait : Real, landing : Real, gaze : Real) : Bool !{} =
    let line <- fixture_line()
    let scored <- history_score[2, 1, 6, 1, 1](p, line, gaze, history, final_wait, [landing])
    case scored
        D.Err(InvalidHistory) =>
            return true
        _ =>
            return false

#! A transition that names no counter is refused: event 6 of the six
#! counters, and event -1. So is a wait, a final wait, a landing position
#! or a gaze that is not finite: an infinite wait, a wait that is not a
#! number, an infinite final wait, a landing position that is not a number
#! and an infinite gaze. The history otherwise is `first_history`, which
#! is accepted.
define named_and_finite_refusals() : Bool !{} =
    let p <- fixture_params()
    let base <- first_history()
    let infinity <- M.inf()
    let undefined <- M.nan()
    let beyond : Transition[Fin 6] = [{elapsed = 10.0, event = 6}, {elapsed = 15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let below : Transition[Fin 6] = [{elapsed = 10.0, event = -1}, {elapsed = 15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let unbounded : Transition[Fin 6] = [{elapsed = 10.0, event = 4}, {elapsed = infinity, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let missing : Transition[Fin 6] = [{elapsed = 10.0, event = 4}, {elapsed = 15.0, event = 5}, {elapsed = undefined, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let accepted <- history_refused(p, base, 12.0, 5.5, 0.0)
    let a <- history_refused(p, beyond, 12.0, 5.5, 0.0)
    let b <- history_refused(p, below, 12.0, 5.5, 0.0)
    let c <- history_refused(p, unbounded, 12.0, 5.5, 0.0)
    let d <- history_refused(p, missing, 12.0, 5.5, 0.0)
    let e <- history_refused(p, base, infinity, 5.5, 0.0)
    let f <- history_refused(p, base, 12.0, undefined, 0.0)
    let g <- history_refused(p, base, 12.0, 5.5, infinity)
    return not accepted && a && b && c && d && e && f && g

test "a transition naming no counter and a quantity that is not finite are refused" [numbers=float64] =
    expect named_and_finite_refusals()
```

## The labile stage at a landing

Two tests read `landing_labile`, which gives the labile stage at a landing for each timer step ([The sum over targets](swift_likelihood.qvr.md#the-sum-over-targets)). The first reads it at the first landing of three of the histories above. In the first history no labile stage runs at the landing, and the result is `D.None` at the one timer step. In the history with the paused stage the result is step 0. In the history with two saccades, which has two timer steps, the result is `D.None` at timer step 0 and step 1 at timer step 1.

The second reads it at the second landing of three histories with one timer step. In the first of these, the timer ends twice in the second segment, and the labile stage that it starts the second time pauses through the landing, so that the result is step 0. In the second, that segment opens with a nonlabile transition while no nonlabile stage runs, every run thus has probability zero, and the result is `D.None`.

The third history has two labile steps and no timer transition in its second segment. The run from the carried labile stage ends that stage and has positive probability, while the run from the reset counters, whose labile stage is still at step 1, has probability zero. The result is `D.None`, and so the test checks that a run of probability zero is not read.

The block below holds these two tests and the functions that they call.

```qvr
#! The step of the labile stage at the first landing of a history from
#! gaze 0 on the fixture line, for each timer step, or -1 at a timer step
#! where `landing_labile` finds no labile stage running.
define first_landing_steps[Step : Nat, Timer : Nat](p : SwiftParams, history : Transition[Fin Step]) : Int[Fin Timer] !{} =
    let line <- fixture_line()
    let ceilings <- A.activation_ceiling[2](line.log_frequency, line.max_log_frequency, p.intercept, p.slope)
    let flags <- landing_flags[Step](p, history)
    let found = compact(flags, for i : Fin Step. int(i), capacity=Step)
    let opening <- first_starts[2, 1, 6, Timer](line, 0.0)
    let runs <- segment_runs[2, 1, 6, Step, Timer](p, line, ceilings, opening, history, 0, found.values[0], 0.0)
    let steps <- landing_labile[2, 6, Timer](runs)
    traverse(steps, s -> step_or_none(s))

define step_or_none(step : D.Option[Int]) : Int !{} =
    case step
        D.Some(k) =>
            return k
        D.None =>
            return -1

#! Which timer steps a labile stage runs at, at the first landing. In
#! `first_history` the labile stage ended before the saccade and the timer
#! did not end again, so no labile stage runs at the landing and its one
#! timer step is reached by no running run. In `pausing_history` the timer
#! ended again and the new labile stage, at its last step 0, pauses through
#! the landing. In `two_saccades_history`, with two timer steps, the timer
#! ended twice more before the landing and stepped once since, so the
#! landing finds timer step 1 with the labile stage at step 1 and timer
#! step 0 with none.
define landing_steps() : Bool !{} =
    let p <- fixture_params()
    let first <- first_history()
    let pausing <- pausing_history()
    let stepped <- stepped_params(2, 2, 1)
    let two <- two_saccades_history()
    let a <- first_landing_steps[6, 1](p, first)
    let b <- first_landing_steps[7, 1](p, pausing)
    let c <- first_landing_steps[18, 2](stepped, two)
    return a[0] == -1 && b[0] == 0 && c[0] == -1 && c[1] == 1

test "a landing finds a labile stage only at the timer steps its runs end at" [numbers=float64] =
    expect landing_steps()

#! The step of the labile stage at the second landing of a history from
#! gaze 0 on the fixture line whose first saccade lands at `landing`, for
#! each timer step, or -1 where `landing_labile` finds none.
define second_landing_steps[Step : Nat, Timer : Nat](p : SwiftParams, history : Transition[Fin Step], landing : Real) : Int[Fin Timer] !{} =
    let line <- fixture_line()
    let ceilings <- A.activation_ceiling[2](line.log_frequency, line.max_log_frequency, p.intercept, p.slope)
    let flags <- landing_flags[Step](p, history)
    let found = compact(flags, for i : Fin Step. int(i), capacity=Step)
    let ends = found.values
    let opening <- first_starts[2, 1, 6, Timer](line, 0.0)
    let runs <- segment_runs[2, 1, 6, Step, Timer](p, line, ceilings, opening, history, 0, ends[0], 0.0)
    let starts <- next_starts[2, 6, Timer](p, line.centers, runs, landing)
    let later <- segment_runs[2, 1, 6, Step, Timer](p, line, ceilings, starts, history, ends[0] + 1, ends[1], 0.0)
    let steps <- landing_labile[2, 6, Timer](later)
    traverse(steps, s -> step_or_none(s))

#! Second landings, each after `first_history`'s landing at 5.5 except the
#! last. In `again` the timer ends twice in the second segment, and the
#! labile stage it starts the second time pauses at step 0 through the
#! landing. In `blocked` the same segment opens with a nonlabile transition
#! while no nonlabile stage runs, so every run ends at that step 0 with
#! probability zero. In `split`, with two labile steps, the first landing
#! carries the labile stage at step 1 and the second segment has no timer
#! transition: the run from that carried stage ends it and has positive
#! probability, while the restart's stage, still at step 1, has probability
#! zero.
define later_landing_steps() : Bool !{} =
    let p <- fixture_params()
    let first <- first_history()
    let again_tail : Transition[Fin 5] = [{elapsed = 10.0, event = 0}, {elapsed = 20.0, event = 1}, {elapsed = 5.0, event = 0}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let blocked_tail : Transition[Fin 6] = [{elapsed = 7.0, event = 2}, {elapsed = 10.0, event = 0}, {elapsed = 20.0, event = 1}, {elapsed = 5.0, event = 0}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let again = reindex_axis[Fin 11](concat(first, again_tail))
    let blocked = reindex_axis[Fin 12](concat(first, blocked_tail))
    let stepped <- stepped_params(1, 2, 1)
    let split : Transition[Fin 12] = [{elapsed = 10.0, event = 4}, {elapsed = 15.0, event = 5}, {elapsed = 10.0, event = 0}, {elapsed = 20.0, event = 1}, {elapsed = 20.0, event = 1}, {elapsed = 15.0, event = 0}, {elapsed = 10.0, event = 1}, {elapsed = 8.0, event = 2}, {elapsed = 5.0, event = 3}, {elapsed = 12.0, event = 1}, {elapsed = 9.0, event = 2}, {elapsed = 4.0, event = 3}]
    let a <- second_landing_steps[11, 1](p, again, 5.5)
    let b <- second_landing_steps[12, 1](p, blocked, 5.5)
    let c <- second_landing_steps[12, 1](stepped, split, 5.5)
    return a[0] == 0 && b[0] == -1 && c[0] == -1

test "a later landing reads the labile stage only from runs of positive probability" [numbers=float64] =
    expect later_landing_steps()
```

## The assumption that the runs agree

`landing_labile` reads the labile stage from the first run of positive probability that ends at a timer step, on the assumption that all such runs agree on it. The function does not check this assumption when it runs. The last block tests it for one model size, with two timer steps and two labile steps.

From the starts after the first landing of the history with two saccades, it runs all 363 segments of one to five transitions of the timer, the labile stage, or the nonlabile stage, each followed by the end of the saccade. In each segment the test counts the pairs of runs of positive probability that end at the same timer step, and the pairs among them that end with different labile stages. Exactly eight pairs must occur, and none may differ. A second test checks that the count finds a difference where one exists and ignores a run of probability zero.

```qvr
#! How many pairs of runs of positive probability end at one timer step,
#! and how many of those end with different labile stages.
record Agreement {pairs : Int, differing : Int}

define agreement[Run : Nat](live : Bool[Fin Run], timers : Int[Fin Run], steps : Int[Fin Run]) : Agreement !{} =
    let paired = for i : Fin Run. for j : Fin Run. int(i) < int(j) && live[i] && live[j] && timers[i] == timers[j]
    let apart = for i : Fin Run. for j : Fin Run. paired[i, j] && steps[i] != steps[j]
    return {pairs = int(sum(sum(real(paired)))), differing = int(sum(sum(real(apart))))}

#! The starts after the first landing of `two_saccades_history`.
define carried_starts() : Starts[2, 6, 2] !{} =
    let p <- stepped_params(2, 2, 1)
    let line <- fixture_line()
    let history <- two_saccades_history()
    let ceilings <- A.activation_ceiling[2](line.log_frequency, line.max_log_frequency, p.intercept, p.slope)
    let opening <- first_starts[2, 1, 6, 2](line, 0.0)
    let runs <- segment_runs[2, 1, 6, 18, 2](p, line, ceilings, opening, history, 0, 11, 0.0)
    next_starts[2, 6, 2](p, line.centers, runs, 3.1)

#! The agreement of the five runs of one segment: `length` transitions,
#! the base-3 digits of `code` with 0 the timer, 1 the labile stage and 2
#! the nonlabile stage, and then the end of the saccade.
define segment_agreement(starts : Starts[2, 6, 2], length : Int, code : Int) : Agreement !{} =
    let p <- stepped_params(2, 2, 1)
    let line <- fixture_line()
    let infinity <- M.inf()
    let ceilings <- A.activation_ceiling[2](line.log_frequency, line.max_log_frequency, p.intercept, p.slope)
    let digits = [code / 81, code / 27, code / 9, code / 3, code]
    let events = for j : Fin 6. select(int(j) == 5, 3, digits[min(int(j), 4)] - (digits[min(int(j), 4)] / 3) * 3)
    let transitions : Transition[Fin 6] = for j : Fin 6. {elapsed = 1.0, event = events[j]}
    let runs <- segment_runs[2, 1, 6, 6, 2](p, line, ceilings, starts, transitions, 5 - length, 5, 0.0)
    let idle <- traverse(runs.idle, r -> step_or_none(r.last.labile))
    let running <- traverse(runs.running, r -> step_or_none(r.last.labile))
    let restart <- step_or_none(runs.restart.last.labile)
    let scores = [runs.idle[0].score, runs.idle[1].score, runs.running[0].score, runs.running[1].score, runs.restart.score]
    let timers = [runs.idle[0].timer, runs.idle[1].timer, runs.running[0].timer, runs.running[1].timer, runs.restart.timer]
    let steps = [idle[0], idle[1], running[0], running[1], restart]
    agreement(scores > 0.0 - infinity, timers, steps)

#! The agreement summed over the `Case` segments of `length` transitions.
define swept[Case : Nat](starts : Starts[2, 6, 2], length : Int) : Agreement !{} =
    let found <- traverse(for c : Fin Case. int(c), c -> segment_agreement(starts, length, c))
    return {pairs = sum(map(found, a -> a.pairs)), differing = sum(map(found, a -> a.differing))}

define every_short_segment() : Bool !{} =
    let starts <- carried_starts()
    let one <- swept[3](starts, 1)
    let two <- swept[9](starts, 2)
    let three <- swept[27](starts, 3)
    let four <- swept[81](starts, 4)
    let five <- swept[243](starts, 5)
    let pairs = one.pairs + two.pairs + three.pairs + four.pairs + five.pairs
    let differing = one.differing + two.differing + three.differing + four.differing + five.differing
    return pairs == 8 && differing == 0

test "runs of positive probability that end at one timer step end with one labile stage" [numbers=float64, fuel=20000000] =
    expect every_short_segment()

define agreement_counts() : Bool !{} =
    let apart <- agreement([true, true, true], [0, 0, 1], [1, -1, 0])
    let dead <- agreement([true, false, true], [0, 0, 1], [1, -1, 0])
    return apart.pairs == 1 && apart.differing == 1 && dead.pairs == 0 && dead.differing == 0

test "the count of differing labile stages finds a difference and ignores a run of probability zero" [numbers=float64] =
    expect agreement_counts()
```
