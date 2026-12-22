---
title: "Simulating E-Z Reader"
description: "Validates the inputs of E-Z Reader 10, runs its events within a budget of events and returns the fixations in temporal order, with the stage timing checked at fixed draws."
---

This page computes the fixations that [E-Z Reader](ez_reader.qvr.md) produces on a line of words. A run applies the earliest of [its events](ez_reader_events.qvr.md) repeatedly until the last word has been integrated. This page validates the inputs, runs the events within a fixed budget, and collects the fixations that they end.

## Running the simulation

`simulate` takes the parameters, a tensor of words, and the initial gaze position, and its static argument `Event` is the largest number of events that the run may take. The run is a `scan` along `Event` steps. Each step draws one packet of random numbers through the `Random` effect and applies the next event, unless the last word has already been integrated, in which case the step leaves the state unchanged and draws nothing. The function can thus be used within a larger probabilistic program, and a run that ends early makes no further draws.

An event ends at most one fixation, and so a run ends at most `Event` fixations. `collect` folds over the scanned states and writes each completed fixation into the next slot of a zero-filled buffer, in temporal order, so that the first `recorded` slots of the result hold the fixations and the remaining slots hold zeros. Each fixation ends at the launch of the ensuing saccade, except for the last fixation of a completed run, which ends when the last word is integrated.

The `status` of the result is one of three values. `Completed` means that the last word was integrated, and `end_time` is then the time of that event. `EventLimit` means that the run took `Event` events without integrating the last word, in which case the fixation in progress is omitted and `end_time` is the time of the last event taken. `InvalidInput` means that the input was refused before any draw, and the result then records no fixation.

The input is invalid if there are no words, if the gaze or a parameter is not finite, or if a parameter lies outside its range: $\alpha_1$, $\Delta$, $\Omega_2$ and the mean or fixed durations of the attention shift, the two motor stages and the flight must be positive, $\varepsilon$ must be at least one, and the remaining parameters other than $\Omega_1$ must be nonnegative. A word is invalid if it has no present letter, a present letter that is not finite, a center, log frequency or mean integration time that is not finite, a lexical mean or mean integration time that is not positive, or a probability outside $[0, 1]$.

The block below defines the result, the checks, `collect`, and `simulate`.

```qvr
import reading.examples.ez_reader as Z
import reading.examples.ez_reader_events as E
import std.math as M

export family Status : Type
    constructor Completed : Status
    constructor EventLimit : Status
    constructor InvalidInput : Status

export family Scanpath[Event : Nat] : Type = {fixations : E.Fixation[Fin Event], recorded : Int, end_time : Real, status : Status}

define check_word[Letter : Nat](p : Z.Params, word : Z.Word[Letter]) : Bool !{} =
    let finite <- M.finite(word.center + word.log_frequency + word.integration_mean)
    let infinity <- M.inf()
    let letters = sum(real(word.present))
    let unbounded = sum(real(word.present) * (1.0 - real(abs(word.letters) < infinity)))
    let mean <- Z.lexical_mean(p, word.log_frequency, word.predictability)
    return finite && letters > 0.0 && unbounded == 0.0 && mean > 0.0 && word.integration_mean > 0.0 && word.predictability >= 0.0 && word.predictability <= 1.0 && word.rapid_failure >= 0.0 && word.rapid_failure <= 1.0 && word.return_to_source >= 0.0 && word.return_to_source <= 1.0

define valid_params(p : Z.Params) : Bool !{} =
    let finite <- M.finite(p.alpha1 + p.alpha2 + p.alpha3 + p.acuity + p.delta + p.visual_delay + p.attention_mean + p.labile_mean + p.committed_mean + p.flight_time + p.regression_delay + p.preferred_length + p.bias_intercept + p.bias_divisor + p.error_intercept + p.error_slope + p.refixation_slope)
    return finite && p.alpha1 > 0.0 && p.alpha2 >= 0.0 && p.alpha3 >= 0.0 && p.acuity >= 1.0 && p.delta > 0.0 && p.visual_delay >= 0.0 && p.attention_mean > 0.0 && p.labile_mean > 0.0 && p.committed_mean > 0.0 && p.flight_time > 0.0 && p.regression_delay >= 0.0 && p.preferred_length >= 0.0 && p.bias_divisor > 0.0 && p.error_intercept >= 0.0 && p.error_slope >= 0.0 && p.refixation_slope >= 0.0

export define collect[Event : Nat](start : E.State, states : E.State[Fin Event]) : Scanpath[Event] !{} =
    let emitted = map(states, state -> state.emitted)
    let rows = map(states, state -> [state.last.location, state.last.onset, state.last.duration])
    let fixated = map(states, state -> state.last.word)
    let kept = compact(emitted, rows, capacity=Event)
    let kept_words = compact(emitted, fixated, capacity=Event)
    let measures = kept.values
    let words = kept_words.values
    let packed : E.Fixation[Fin Event] = for i : Fin Event. {word = words[i], location = measures[i, 0], onset = measures[i, 1], duration = measures[i, 2]}
    if length(states) == 0 then
        return {fixations = packed, recorded = kept.count, end_time = start.time, status = EventLimit}
    else
        let last = states[length(states) - 1]
        if last.finished then
            return {fixations = packed, recorded = kept.count, end_time = last.time, status = Completed}
        else
            return {fixations = packed, recorded = kept.count, end_time = last.time, status = EventLimit}

#! One step of the run: the next event under one packet of noise, or no
#! change once the last word has been integrated.
export define advance[Count : Nat, Letter : Nat](p : Z.Params, words : (Z.Word[Letter])[Fin Count], state : E.State, draws : E.Noise) : E.State !{} =
    if state.finished then
        return (state \ emitted) ++ {emitted = false}
    else
        E.next_event[Count, Letter](p, words, state, draws)

#! The run under given packets of noise, one packet for each event.
export define run_with[Event : Nat, Count : Nat, Letter : Nat](p : Z.Params, words : (Z.Word[Letter])[Fin Count], initial_gaze : Real, packets : E.Noise[Fin Event]) : Scanpath[Event] !{} =
    let params_ok <- valid_params(p)
    let checked <- traverse(words, word -> check_word(p, word))
    let words_ok = sum(real(checked)) == real(length(words))
    let gaze_ok <- M.finite(initial_gaze)
    if length(words) == 0 || not params_ok || not words_ok || not gaze_ok then
        let blank : E.Fixation = {word = 0, location = 0.0, onset = 0.0, duration = 0.0}
        return {fixations = for i : Fin Event. blank, recorded = 0, end_time = 0.0, status = InvalidInput}
    else
        let viewed <- Z.nearest[Count, Letter](words, initial_gaze)
        let start <- E.initial(p, initial_gaze, viewed)
        let states <- scan(packets, start, state -> draws -> advance(p, words, state, draws))
        collect[Event](start, states)

object Run : FinSet 1

#! E-Z Reader as a program: each of the six components of the noise is
#! drawn independently on the plate of `Event` events (three gamma
#! multipliers with mean one, two uniform numbers and a standard normal
#! landing error), and the events run under the drawn packets.
export program simulate[Event : Nat, Count : Nat, Letter : Nat](p : Z.Params, words : (Z.Word[Letter])[Fin Count], initial_gaze : Real) : Run -> Run
    let shape <- Z.gamma_shape()
    let lexical : Event <- sample Gamma(concentration=shape, rate=shape)
    let integration : Event <- sample Gamma(concentration=shape, rate=shape)
    let motor : Event <- sample Gamma(concentration=shape, rate=shape)
    let choice : Event <- sample Uniform(low=0.0, high=1.0)
    let failure : Event <- sample Uniform(low=0.0, high=1.0)
    let landing : Event <- sample Normal(loc=0.0, scale=1.0)
    let packets <- E.packed(lexical, integration, motor, choice, failure, landing)
    let path <- run_with(p, words, initial_gaze, packets)
    return path
```

## Using the result

The [measures of `reading.fixations`](../fixations.qvr.md) can be computed from the first `recorded` fixations by assigning each word to a region. The sequence gives the landing positions but not which saccades were intended or cancelled, and a likelihood for observed data would need to sum over these.

To combine a simulated scanpath with other recordings, each fixation can be represented as a `Held` interval of a timed stream in [`timecourse`](https://github.com/quivers-dev/timeseries/blob/main/packages/timecourse/src/timecourse.qvr.md), on a clock of 0.001 seconds per unit.

## Examples

The first two tests replace the random draws with the fixed packet of [the events](ez_reader_events.qvr.md#examples), so that every duration equals its mean and no word is guessed or refixated and no integration fails. The line has two one-letter words seven characters apart, and the gaze starts on the first.

The first saccade is launched after 50 ms of delay, 98 ms for $L_1$, 125 ms for $M_1$ and 25 ms for $M_2$, that is, at $50 + 98 + 125 + 25 = 298$ ms, and the second fixation begins 25 ms later at the center of the second word. This launch is the seventh event. A run of six events thus ends at 273 ms and records no fixation, a run of seven records the first fixation and stops at the limit, and a run of forty is completed with two fixations. For the second fixation the test checks the word, the onset and the location. It also checks the duration, $98 \cdot 1.15^7 - 51 \approx 209.68$ ms, and the time at which the run ends, $222.5 + 98 \cdot 1.15^7 + 49.5$ ms, each to within $10^{-9}$.

```qvr
define fixed_path[Event : Nat]() : Scanpath[Event] !{} =
    let p <- Z.default_params()
    let first <- Z.fixture_word(0.0, 0.0, 0.0)
    let second <- Z.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- E.unit_draws()
    run_with[Event, 2, 1](p, words, 0.0, for i : Fin Event. draws)

define default_fixture() : Bool !{} =
    let path <- fixed_path[40]()
    let a = path.fixations[0]
    let b = path.fixations[1]
    case path.status
        Completed =>
            return path.recorded == 2 && a.word == 0 && a.onset == 0.0 && a.duration == 298.0 && b.word == 1 && b.onset == 323.0 && b.location == 7.0 && b.duration > 0.0 && abs(b.duration - (98.0 * pow(1.15, 7.0) + 49.5 - 100.5)) < 1e-9 && abs(path.end_time - (222.5 + 98.0 * pow(1.15, 7.0) + 49.5)) < 1e-9 && path.fixations[2].duration == 0.0
        _ =>
            return false

define budget_fixture() : Bool !{} =
    let none <- fixed_path[0]()
    let before <- fixed_path[6]()
    let launched <- fixed_path[7]()
    case (none.status, before.status, launched.status)
        (EventLimit, EventLimit, EventLimit) =>
            return none.recorded == 0 && none.end_time == 0.0 && before.recorded == 0 && before.end_time == 273.0 && launched.recorded == 1 && launched.end_time == 298.0 && launched.fixations[0].duration == 298.0
        _ =>
            return false

test "independent lexical and motor clocks produce the expected two fixations" [numbers=float64] =
    expect default_fixture()

test "a run that reaches its largest number of events omits the fixation in progress" [numbers=float64] =
    expect budget_fixture()
```

The third test passes four inputs to `simulate`: an empty line, a word whose only present letter is infinite, an infinite gaze, and a word with one finite letter and an infinite padded letter. The first three are refused, and the fourth is accepted, which a budget of zero events reports as `EventLimit`.

```qvr
define invalid_fixture() : Bool !{} =
    let p <- Z.default_params()
    let word <- Z.fixture_word(0.0, 0.0, 0.0)
    let infinity <- M.inf()
    let broken : Z.Word[1] = {center = 0.0, letters = [infinity], present = [true], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 0.0, return_to_source = 1.0}
    let padded : Z.Word[2] = {center = 0.0, letters = [0.0, infinity], present = [true, false], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 0.0, return_to_source = 1.0}
    let none : (Z.Word[1])[Fin 0] = for i : Fin 0. word
    let draws <- E.unit_draws()
    let packets = for i : Fin 4. draws
    let empty <- run_with[4, 0, 1](p, none, 0.0, packets)
    let unbounded <- run_with[4, 1, 1](p, [broken], 0.0, packets)
    let away <- run_with[4, 1, 1](p, [word], infinity, packets)
    let accepted <- run_with[0, 1, 2](p, [padded], 0.0, for i : Fin 0. draws)
    case (empty.status, unbounded.status, away.status, accepted.status)
        (InvalidInput, InvalidInput, InvalidInput, EventLimit) =>
            return empty.recorded == 0
        _ =>
            return false

test "invalid words, gaze and an empty line are refused and padding is ignored" [numbers=float64] =
    expect invalid_fixture()

#! On two one-letter words seven characters apart, the first fixation ends
#! at the first launch, after the fixed delay of 50 ms and the stages L1, M1
#! and M2, whose gamma multipliers come from three different packets. Its
#! duration thus has mean 50 + 98 + 125 + 25 = 298 ms and standard deviation
#! 0.22 * sqrt(98^2 + 125^2 + 25^2) = 35.37 ms; a seeded run must complete
#! with a first fixation within four standard deviations of the mean.
define first_duration[Event : Nat](path : Scanpath[Event]) : Real !{} =
    case path.status
        Completed =>
            return path.fixations[0].duration
        _ =>
            let never <- M.inf()
            return never

#! A program runs `simulate` as a call, which keeps it one checked
#! program rather than inlining its body (code-fixes c14).
program seeded_first() : Run -> Run
    let p <- Z.default_params()
    let first <- Z.fixture_word(0.0, 0.0, 0.0)
    let second <- Z.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let path <- simulate[60, 2, 1](p, words, 0.0)
    let duration <- first_duration(path)
    return duration

test "a seeded run of the drawn simulation completes with a first fixation near its mean of 298 ms" [numbers=float64, seed=5] =
    expect seeded_first() == 298.0 within 141.5

object Tick : FinSet 1
object Sums : Real 4
object Moment : Real 1

#! A scan whose cell runs `simulate` itself once per position, on the line
#! of two one-letter words seven characters apart with the gaze on the
#! first, and adds four summaries of the run.
program run_cell(tick, sums_prev) : Tick * Sums -> Sums
    let p <- Z.default_params()
    let first <- Z.fixture_word(0.0, 0.0, 0.0)
    let second <- Z.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let path <- program simulate[40, 2, 1](p, words, 0.0)
    let add <- run_summary(path)
    let sums = sums_prev + add
    return sums

#! The first fixation's duration and its squared deviation from 298 ms; the
#! squared deviation of the second fixation's location from the second
#! word's center; and whether the run completes with two fixations.
define run_summary(path : Scanpath[40]) : Real[Fin 4] !{} =
    let duration = path.fixations[0].duration
    let location = path.fixations[1].location
    case path.status
        Completed =>
            return [duration, (duration - 298.0) * (duration - 298.0), (location - 7.0) * (location - 7.0), real(path.recorded == 2)]
        _ =>
            return [duration, (duration - 298.0) * (duration - 298.0), (location - 7.0) * (location - 7.0), 0.0]

define run_all = scan(run_cell, init=s0)

#! The mean of summary `which` over 200 runs.
program run_mean(which : Int) : Tick -> Moment
    let s0 = [0.0, 0.0, 0.0, 0.0]
    let sums <- apply run_all [s0]
    let average = sums[which] / 200.0
    return average

define run_ticks() : Int[Fin 200] !{} =
    return for i : Fin 200. 0

#! Unless the second word is integrated before the first launch, which a
#! normal approximation puts near probability 2e-4, the first fixation
#! ends at the first launch, after the fixed delay of 50
#! ms and the stages L1, M1 and M2, whose gamma multipliers have mean one
#! and variance 0.22^2, so that its duration has mean 298 ms and variance
#! 0.0484 (98^2 + 125^2 + 25^2) = 1251.3336. A saccade of seven characters,
#! the preferred length, has no systematic error and the spread 0.5 + 0.15
#! * 7 = 1.55, so that the second fixation's squared distance from the
#! second word's center has mean 1.55^2 = 2.4025. The landing site is
#! refixated with probability 0.05 times its distance from the center of
#! the nearest word, so that the run ends with two fixations with
#! probability 0.9388050867337576, computed by quadrature over the normal
#! landing site. Over 200 runs, each mean must lie within four standard
#! errors of its value: 10.006, 518.5, 0.961 and 0.0678, from the standard
#! deviations of a single run, 35.374, 1833.24 (from the fourth central
#! moment of the sum of gamma variables), 1.55^2 sqrt(2) and 0.2397.
test "repeated runs give the first fixation its mean duration" [numbers=float64, seed=61] =
    expect run_mean(run_ticks(), 0) == 298.0 within 10.006

test "repeated runs give the first fixation the variance of three gamma stages" [numbers=float64, seed=67] =
    expect run_mean(run_ticks(), 1) == 1251.3336 within 518.5

test "repeated runs land with the spread of a seven-character saccade" [numbers=float64, seed=71] =
    expect run_mean(run_ticks(), 2) == 2.4025 within 0.961

test "repeated runs refixate the landing site as often as its distance from the center says" [numbers=float64, seed=73] =
    expect run_mean(run_ticks(), 3) == 0.9388050867337576 within 0.0678
```

## References

- Reichle, E. D., Warren, T., & McConnell, K. (2009). Using E-Z Reader to model the effects of higher level language processing on eye movements during reading. *Psychonomic Bulletin & Review*, 16(1), 1–21. [doi:10.3758/PBR.16.1.1](https://doi.org/10.3758/PBR.16.1.1)
