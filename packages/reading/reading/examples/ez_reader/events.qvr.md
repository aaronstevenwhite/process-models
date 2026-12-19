---
title: "Events of the E-Z Reader model"
description: "The timers, integration failures, regressions and saccades of E-Z Reader as events that each update one state, checked with fixed draws."
---

[E-Z Reader](../ez_reader.qvr.md) runs several processes at once: the lexical stages of the attended word, the integration of the word before it, the labile and nonlabile stages of a saccade program, and a saccade in flight. Each process ends at a time that was drawn when it began. This page states the state of the model and what happens when each process ends. [The simulation](simulation.qvr.md) repeatedly takes the process that ends first.

## Integration failure and regressions

Integration of a word can fail in two ways. It may end in failure, or the next word may complete $L_2$ before the integration is finished. In both cases, attention and the eyes are directed back to the word or to the one before it. Any saccade program in $M_1$ is replaced, but one that has reached $M_2$ is still executed. Programs for saccades to earlier words take longer by a fixed delay.

## Simulation choices

The published description leaves some details open, and the simulator settles them as follows.

- The distance $\bar d$ is measured when $L_1$ begins and does not change if the eyes move during the stage.
- A landing position belongs to the word with the nearest center.
- A program that completes $M_1$ waits if another saccade is in $M_2$ or in flight.
- If several events are due at the same time, a saccade's launch or landing comes first, followed by the end of $M_1$, integration, and recognition.
- Integration can end in failure only the first time through a word. On rereading, it can still be overtaken by recognition of the next word.
- $D$ is at least one millisecond in the equation for the error.

The simulation ends when the last word has been integrated.

## The state

The state holds the current time, the gaze and the word it falls on, the onset of the current fixation, the lexical phase of the attended word, one timer for each process, and the saccade in flight. A timer names its word and its deadline. An idle timer names no word, with index $-1$, and has an infinite deadline, so it is never the first to end. `repairing_through` is the last word whose integration has failed, which prevents a second failure on rereading.

Each event also states whether it ended a fixation. A launch ends the fixation in progress, and so does the integration of the last word, unless a saccade is in flight. `emitted` marks such an event and `last` holds the fixation that it ended. The simulation collects these fixations in order.

Each event uses one packet of six random numbers: three gamma multipliers for the lexical, integration and motor stages, two uniform numbers, one for guessing, refixation and the target of a regression and one for the failure of integration, and one standard normal for the landing error. An event that does not need a number leaves it unused.

```qvr
import reading.examples.ez_reader as Z
import std.data as D
import std.math as M

export instance random : Random

export record Fixation {word : Int, location : Real, onset : Real, duration : Real}
export record Timer {word : Int, deadline : Real}
export record Flight {active : Bool, destination : Real, deadline : Real}

export family Phase : Type
    constructor Attention : Phase
    constructor Familiarity : Phase
    constructor Access : Phase

export record State {time : Real, gaze : Real, viewed : Int, onset : Real, phase : Phase, lexical : Timer, integration : Timer, labile : Timer, committed : Timer, flight : Flight, repairing_through : Int, finished : Bool, emitted : Bool, last : Fixation}

export record Noise {lexical : Real, integration : Real, motor : Real, choice : Real, failure : Real, landing : Real}

export define draw_noise() : Noise !{random} =
    let shape <- Z.gamma_shape()
    let lexical <- perform random.sample[Real](site("ez.lexical"), Gamma(concentration=shape, rate=shape))
    let integration <- perform random.sample[Real](site("ez.integration"), Gamma(concentration=shape, rate=shape))
    let motor <- perform random.sample[Real](site("ez.motor"), Gamma(concentration=shape, rate=shape))
    let choice <- perform random.sample[Real](site("ez.choice"), Uniform(low=0.0, high=1.0))
    let failure <- perform random.sample[Real](site("ez.failure"), Uniform(low=0.0, high=1.0))
    let landing <- perform random.sample[Real](site("ez.landing"), Normal(loc=0.0, scale=1.0))
    return {lexical = lexical, integration = integration, motor = motor, choice = choice, failure = failure, landing = landing}

export define timer(word : Int, deadline : Real) : Timer !{} =
    return {word = word, deadline = deadline}

export define idle() : Timer !{} =
    let infinity <- M.inf()
    return {word = -1, deadline = infinity}

export define initial(p : Z.Params, gaze : Real, viewed : Int) : State !{} =
    let off <- idle()
    let lexical <- timer(0, p.visual_delay)
    let flight : Flight = {active = false, destination = gaze, deadline = off.deadline}
    let none : Fixation = {word = viewed, location = gaze, onset = 0.0, duration = 0.0}
    return {time = 0.0, gaze = gaze, viewed = viewed, onset = 0.0, phase = Attention, lexical = lexical, integration = off, labile = off, committed = off, flight = flight, repairing_through = -1, finished = false, emitted = false, last = none}

export define current_fixation(s : State) : Fixation !{} =
    return {word = s.viewed, location = s.gaze, onset = s.onset, duration = s.time - s.onset}

define ended(s : State) : State !{} =
    let fixation <- current_fixation(s)
    return ((s \ emitted) \ last) ++ {emitted = true, last = fixation}

define word_at[Count : Nat, Letter : Nat](words : (Z.Word[Letter])[Fin Count], ordinal : Int) : D.Option[Z.Word[Letter]] !{} =
    if ordinal >= 0 && ordinal < length(words) then
        return D.Some(words[ordinal])
    else
        return D.None

define start_motor(p : Z.Params, s : State, target : Int, multiplier : Real) : Timer !{} =
    let extra = select(target < s.viewed, p.regression_delay, 0.0)
    return {word = target, deadline = s.time + p.labile_mean * multiplier + extra}

define recover[Letter : Nat](
    p : Z.Params, s : State, failed : Z.Word[Letter], ordinal : Int, draws : Noise,
) : State !{} =
    let target = select(draws.choice < failed.return_to_source || ordinal == 0, ordinal, ordinal - 1)
    let off <- idle()
    let lexical <- timer(target, s.time + p.attention_mean * draws.lexical)
    let labile <- start_motor(p, s, target, draws.motor)
    return ((((((s \ phase) \ lexical) \ labile) \ integration) \ repairing_through) ++ {phase = Attention, lexical = lexical, labile = labile, integration = off, repairing_through = max(ordinal, s.repairing_through)})

define lexical_event[Count : Nat, Letter : Nat](
    p : Z.Params, words : (Z.Word[Letter])[Fin Count], s : State, draws : Noise,
) : State !{} =
    let entry <- word_at[Count, Letter](words, s.lexical.word)
    case entry
        D.None =>
            return s
        D.Some(word) =>
            let ordinal = s.lexical.word
            let upcoming = ordinal + 1
            let predicted = select(s.integration.word < 0, word.predictability, 0.0)
            case s.phase
                Attention =>
                    let mean <- Z.familiarity_mean[Letter](p, word, s.gaze, predicted)
                    let duration = select(draws.choice < predicted, 0.0, mean * draws.lexical)
                    let lexical <- timer(ordinal, s.time + duration)
                    return (((s \ phase) \ lexical) ++ {phase = Familiarity, lexical = lexical})
                Familiarity =>
                    let mean <- Z.access_mean[Letter](p, word, predicted)
                    let lexical <- timer(ordinal, s.time + mean * draws.lexical)
                    if upcoming < length(words) then
                        let labile <- start_motor(p, s, upcoming, draws.motor)
                        return ((((s \ phase) \ lexical) \ labile) ++ {phase = Access, lexical = lexical, labile = labile})
                    else
                        return (((s \ phase) \ lexical) ++ {phase = Access, lexical = lexical})
                Access =>
                    let previous <- word_at[Count, Letter](words, s.integration.word)
                    case previous
                        D.Some(failed) =>
                            recover[Letter](p, s, failed, s.integration.word, draws)
                        D.None =>
                            let integration <- timer(ordinal, s.time + word.integration_mean * draws.integration)
                            if upcoming < length(words) then
                                let lexical <- timer(upcoming, s.time + p.attention_mean * draws.lexical)
                                return ((((s \ phase) \ lexical) \ integration) ++ {phase = Attention, lexical = lexical, integration = integration})
                            else
                                let off <- idle()
                                return (((s \ lexical) \ integration) ++ {lexical = off, integration = integration})

define integration_event[Count : Nat, Letter : Nat](
    p : Z.Params, words : (Z.Word[Letter])[Fin Count], s : State, draws : Noise,
) : State !{} =
    let ordinal = s.integration.word
    let entry <- word_at[Count, Letter](words, ordinal)
    case entry
        D.None =>
            return s
        D.Some(word) =>
            if ordinal > s.repairing_through && draws.failure < word.rapid_failure then
                let result <- recover[Letter](p, s, word, ordinal, draws)
                return result
            else
                let off <- idle()
                let last = ordinal + 1 == length(words)
                let integrated = ((s \ integration) \ finished) ++ {integration = off, finished = last}
                if last && not s.flight.active then
                    let result <- ended(integrated)
                    return result
                else
                    return integrated

define launch_event[Count : Nat, Letter : Nat](p : Z.Params, words : (Z.Word[Letter])[Fin Count], s : State, draws : Noise) : State !{} =
    let target <- word_at[Count, Letter](words, s.committed.word)
    case target
        D.None =>
            return s
        D.Some(word) =>
            let off <- idle()
            let landing_point <- Z.landing(p, s.gaze, word.center, max(1.0, s.time - s.onset), draws.landing)
            let launched <- ended(s)
            return (((launched \ committed) \ flight) ++ {committed = off, flight = {active = true, destination = landing_point, deadline = s.time + p.flight_time}})

define landing_event[Count : Nat, Letter : Nat](p : Z.Params, words : (Z.Word[Letter])[Fin Count], s : State, draws : Noise) : State !{} =
    let off <- idle()
    let gaze = s.flight.destination
    let viewed <- Z.nearest[Count, Letter](words, gaze)
    let now = (((((s \ gaze) \ viewed) \ onset) \ flight) ++ {gaze = gaze, viewed = viewed, onset = s.time, flight = {active = false, destination = gaze, deadline = off.deadline}})
    let word = words[viewed]
    let chance = min(1.0, abs(word.center - gaze) * p.refixation_slope)
    if draws.choice < chance then
        let labile <- start_motor(p, now, viewed, draws.motor)
        return ((now \ labile) ++ {labile = labile})
    else
        return now

export define next_event[Count : Nat, Letter : Nat](p : Z.Params, words : (Z.Word[Letter])[Fin Count], state : State, draws : Noise) : State !{} =
    let s = (state \ emitted) ++ {emitted = false}
    let integration = s.integration.deadline
    let lexical = s.lexical.deadline
    let launch = s.committed.deadline
    let landing_time = s.flight.deadline
    let labile = max(s.labile.deadline, s.time)
    let motor_free = s.committed.word < 0 && not s.flight.active
    let next_motor = min(launch, landing_time)
    let next_language = min(integration, lexical)
    if next_motor <= next_language then
        if launch <= landing_time then
            let result <- launch_event[Count, Letter](p, words, ((s \ time) ++ {time = launch}), draws)
            return result
        else
            let result <- landing_event[Count, Letter](p, words, ((s \ time) ++ {time = landing_time}), draws)
            return result
    else
        if motor_free && labile <= next_language then
            let off <- idle()
            let committed <- timer(s.labile.word, labile + p.committed_mean * draws.motor)
            return ((((s \ time) \ labile) \ committed) ++ {time = labile, labile = off, committed = committed})
        else
            if integration <= lexical then
                let result <- integration_event[Count, Letter](p, words, ((s \ time) ++ {time = integration}), draws)
                return result
            else
                lexical_event[Count, Letter](p, words, ((s \ time) ++ {time = lexical}), draws)
```

## Examples

The examples replace the random draws with fixed values, so that every gamma multiplier is one, both uniform numbers are $0.5$, and the landing error is zero. They check that a failure of integration replaces a program in $M_1$ but not one in $M_2$, that a guessed word is skipped unless the preceding word is still being integrated, and that recognizing a word before the preceding one is integrated leads to a regression.

```qvr
export define unit_draws() : Noise !{} =
    return {lexical = 1.0, integration = 1.0, motor = 1.0, choice = 0.5, failure = 0.5, landing = 0.0}

define failure_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- Z.fixture_word(0.0, 0.0, 1.0)
    let second <- Z.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- unit_draws()
    let s <- initial(p, 0.0, 0)
    let lexical <- timer(1, 222.5)
    let integration <- timer(0, 197.5)
    let labile <- timer(1, 273.0)
    let early <- next_event[2, 1](p, words, (((((s \ time) \ lexical) \ integration) \ labile) ++ {time = 172.5, lexical = lexical, integration = integration, labile = labile}), draws)
    let off <- idle()
    let committed <- timer(1, 298.0)
    let late_integration <- timer(0, 290.0)
    let late_lexical <- timer(1, 300.0)
    let late <- next_event[2, 1](p, words, ((((((s \ time) \ lexical) \ integration) \ labile) \ committed) ++ {time = 273.0, lexical = late_lexical, integration = late_integration, labile = off, committed = committed}), draws)
    return early.time == 197.5 && early.labile.word == 0 && early.labile.deadline == 322.5 && early.lexical.word == 0 && early.committed.word == -1 && late.time == 290.0 && late.labile.word == 0 && late.committed.word == 1 && late.committed.deadline == 298.0 && late.lexical.word == 0

define skip_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- Z.fixture_word(0.0, 0.0, 0.0)
    let second <- Z.fixture_word(7.0, 1.0, 0.0)
    let third <- Z.fixture_word(14.0, 0.0, 0.0)
    let words = [first, second, third]
    let draws <- unit_draws()
    let s <- initial(p, 0.0, 0)
    let lexical <- timer(1, 222.5)
    let labile <- timer(1, 273.0)
    let arriving = (((s \ time) \ lexical) \ labile) ++ {time = 197.5, lexical = lexical, labile = labile}
    let guessed <- next_event[3, 1](p, words, arriving, draws)
    let skipped <- next_event[3, 1](p, words, guessed, draws)
    let integration <- timer(0, 240.0)
    let blocked = (arriving \ integration) ++ {integration = integration}
    let unguessed <- next_event[3, 1](p, words, blocked, draws)
    return guessed.lexical.deadline == 222.5 && skipped.labile.word == 2 && skipped.time == 222.5 && unguessed.lexical.deadline > 240.0

define stalled_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- Z.fixture_word(0.0, 0.0, 0.0)
    let second <- Z.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- unit_draws()
    let s <- initial(p, 7.0, 1)
    let lexical <- timer(1, 230.0)
    let integration <- timer(0, 240.0)
    let waiting = (((s \ phase) \ lexical) \ integration) ++ {phase = Access, lexical = lexical, integration = integration}
    let regressed <- next_event[2, 1](p, words, waiting, draws)
    return regressed.time == 230.0 && regressed.lexical.word == 0 && regressed.integration.word == -1 && regressed.labile.deadline == 385.0

test "integration failure cancels a labile command and preserves a committed command" [numbers=float64] =
    expect failure_fixture()

test "integration gates the prediction that permits a labile skip" [numbers=float64] =
    expect skip_fixture()

test "a successor identified before integration initiates a regression" [numbers=float64] =
    expect stalled_fixture()
```
