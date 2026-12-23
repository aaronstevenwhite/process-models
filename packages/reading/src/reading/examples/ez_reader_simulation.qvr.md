---
title: "Simulating E-Z Reader"
description: "Validates the inputs of E-Z Reader 10, runs its events within a budget of events, and returns the fixations in temporal order, with the stage timing checked at fixed draws."
---

The fixations that [E-Z Reader](ez_reader.qvr.md), the model of [Reichle et al. (2009)](https://doi.org/10.3758/PBR.16.1.1), produces on a line of words follow from applying the earliest of [its events](ez_reader_events.qvr.md) repeatedly until the last word has been integrated. This module validates the inputs, runs the events within a fixed budget, and collects the fixations that they end.

## Running the simulation

`simulate` is a program that takes the parameters, a tensor of words, and the initial gaze position, and its static argument `Event` is the largest number of events that the run may take. It draws the six components of the noise independently on the plate of `Event` events: three gamma multipliers with the shape of [`gamma_shape`](ez_reader.qvr.md#durations) and mean one, two uniform numbers on the unit interval, and a standard normal landing error. It then assembles the draws into packets with `packed` of [the events](ez_reader_events.qvr.md#the-next-event) and passes them to `run_with`. Since `simulate` is a program, it can be called within a larger probabilistic program.

`run_with` has the empty effect row, and the tests below also call it with fixed packets. Its run is a `scan` of the step `advance` along the packets, one packet for each step. `advance` applies the next event, unless the last word has already been integrated, in which case it resets `emitted`, leaves the rest of the state unchanged, and does not use its packet. A run that is finished before its budget is spent thus still consumes the remaining packets.

An event ends at most one fixation, and so a run ends at most `Event` fixations. `collect` compacts the fixations that the scanned states ended into the leading slots of a zero-filled tensor, in temporal order, so that the first `recorded` slots of the result hold the fixations and the remaining slots hold zeros. Each fixation ends at the launch of the next saccade, except for the last fixation of a completed run, which ends when the last word is integrated.

The `status` of the result is one of three values. `Completed` means that the last word was integrated, and `end_time` is then the time of that event. `EventLimit` means that the run took `Event` events without integrating the last word, in which case the fixation in progress is omitted and `end_time` is the time of the last event taken.

`InvalidInput` covers two cases. In the first, `run_with` refused the input before any event, and the result then records no fixation and has an `end_time` of zero. In the second, the last state of the run records an event that [the events](ez_reader_events.qvr.md#the-next-event) refused because a timer named no word. `collect` then keeps the fixations that ended before the refusal, and `end_time` is the time of the refused event.

The input is invalid if there are no words, if the gaze or a parameter is not finite, or if a parameter lies outside its range. In the notation of [E-Z Reader](ez_reader.qvr.md), $\alpha_1$, $\Delta$, $\Omega_2$, and the mean or fixed durations of the attention shift, the two motor stages, and the flight must be positive, $\varepsilon$ must be at least one, and the remaining parameters other than $\Omega_1$ must be nonnegative. A word is invalid if it has no present letter, a present letter that is not finite, a center, log frequency, or mean integration time that is not finite, a lexical mean or mean integration time that is not positive, or a probability outside $[0, 1]$.

The block below defines the result, the checks, `collect`, the step `advance`, `run_with`, and `simulate`. `check_word` and `valid_params` are private, and each of the exported definitions other than `simulate` has the empty effect row.

```qvr
import reading.examples.ez_reader as Z
import reading.examples.ez_reader_events as E
import reading.examples.ez_reader_fixtures as F
import std.data as D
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
        case last.refused
            D.Some(_) =>
                return {fixations = packed, recorded = kept.count, end_time = last.time, status = InvalidInput}
            D.None =>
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
object FirstDuration : Real 1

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

The first three tests call `run_with` with the fixed packet `unit_draws` of [the fixtures](ez_reader_fixtures.qvr.md), which the tests of [the events](ez_reader_events.qvr.md#examples) also use, so that every duration equals its mean, no word is guessed or refixated, and no integration fails. In the first two, the line has two one-letter words seven characters apart, and the gaze starts on the first.

The first saccade is launched after 50 ms of delay, 98 ms for the familiarity check $L_1$, 125 ms for the labile stage $M_1$, and 25 ms for the nonlabile stage $M_2$, that is, at $50 + 98 + 125 + 25 = 298$ ms, and the second fixation begins 25 ms later at the center of the second word. This launch is the seventh event.

A run of six events thus ends at 273 ms and records no fixation, a run of seven records the first fixation and stops at the limit, and a run of forty is completed with two fixations. For the second fixation the test checks the word, the onset, and the location. It also checks the duration, $98 \cdot 1.15^7 - 51 \approx 209.68$ ms, and the time at which the run ends, $222.5 + 98 \cdot 1.15^7 + 49.5$ ms, each to within $10^{-9}$.

The third test reads three one-letter words five characters apart. Each saccade is shorter than the preferred length of seven characters, and so it lands beyond its target by a systematic error that shrinks with the duration of the fixation from which it is launched. The test compares the locations of the second and third fixations, to within $10^{-9}$, with the [landing position](ez_reader.qvr.md#saccades) that those durations give when the random error is zero, and the second saccade is launched from a fixation that begins after time zero.

```qvr
define fixed_path[Event : Nat]() : Scanpath[Event] !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- F.unit_draws()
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

#! Three one-letter words five characters apart, read under the fixed
#! packet. Each saccade is shorter than the preferred length, so each lands
#! beyond its target by a systematic error that shrinks with the duration of
#! the fixation it is launched from, and the second is launched from a
#! fixation that begins after time zero.
define short_saccades_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(5.0, 0.0, 0.0)
    let third <- F.fixture_word(10.0, 0.0, 0.0)
    let draws <- F.unit_draws()
    let path <- run_with[60, 3, 1](p, [first, second, third], 0.0, for i : Fin 60. draws)
    let a = path.fixations[0]
    let b = path.fixations[1]
    let c = path.fixations[2]
    let first_landing = 5.0 + (7.0 - 5.0) * (7.3 - log(a.duration)) / 3.0
    let second_landing = 10.0 + (7.0 - (10.0 - b.location)) * (7.3 - log(b.duration)) / 3.0
    return a.duration == 298.0 && b.word == 1 && c.word == 2 && b.onset > 0.0 && abs(b.location - first_landing) < 1e-9 && abs(c.location - second_landing) < 1e-9

test "a saccade's systematic error depends on the duration of the fixation it is launched from" [numbers=float64] =
    expect short_saccades_fixture()
```

The fourth, fifth, and sixth tests check the validation of `run_with`. The fourth test passes it four inputs: an empty line, a word whose only present letter is infinite, an infinite gaze, and a word with one finite letter and an infinite padded letter. The first three are refused, and the fourth is accepted, with the status `EventLimit` under a budget of zero events.

The fifth test refuses a word whose probability of failure is $1.5$ or $-0.5$. The sixth accepts the default parameters with a `return_to_source` of one, and it refuses a labile mean of zero, an acuity of $0.5$, an infinite flight time, and a `return_to_source` of $1.5$ or $-0.5$.

The next four tests draw `simulate` itself on the line of the first two tests. The first fixation ends at the first launch, after the fixed delay of 50 ms and the stages $L_1$, $M_1$, and $M_2$, unless the second word is integrated before that launch, which a normal approximation gives a probability near $2 \times 10^{-4}$. The gamma multipliers of the three stages have mean one and variance $0.22^2$, and so the duration has mean 298 ms and variance $0.0484\,(98^2 + 125^2 + 25^2) = 1251.3336$, that is, a standard deviation of $35.374$ ms. The seventh test requires one seeded run of at most 60 events to be completed with a first fixation within $141.5$ ms, or four standard deviations, of that mean.

The eighth, ninth, and tenth tests each average one summary over 200 runs of at most 40 events, which a scan makes one at a time under a fixed seed. The summaries are the duration of the first fixation, its squared deviation from 298 ms, and the squared distance of the second fixation from the center of the second word. A saccade of seven characters, the preferred length, has no systematic error and a random error with standard deviation $0.5 + 0.15 \cdot 7 = 1.55$, and so the third summary has mean $1.55^2 = 2.4025$.

Each average must lie within four standard errors of its mean, that is, within $10.006$, $518.5$, and $0.961$. The comment above the three tests derives these tolerances from the standard deviations of a single run, and `test_simulation_moments` of `checks/test_reference_values.py` recomputes the variance and the three tolerances with the Python standard library.

The eleventh test repeats the run of the first two tests with two numbers of the packets changed. The first launch, which is the seventh event, takes a landing error of 2, and so the eyes land at $7 + 2 \cdot 1.55 = 10.1$ at 323 ms, $3.1$ characters from the center of the second word, where the probability of a refixation is $0.05 \cdot 3.1 = 0.155$. With a uniform number of $0.16$ at the landing, which is the eighth event, no refixation is programmed, and the run is completed with two fixations. With $0.15$, $M_1$ of a refixation ends at $323 + 125 = 448$ ms and $M_2$ at 473 ms, where the second fixation ends after 150 ms, and a third fixation on the second word begins at 498 ms.

`test_refixation_brackets` of the same checks file recomputes the probability and confirms that a doubled or a halved slope would put it outside the interval between the two numbers.

The last test passes `collect` a single state whose `refused` holds `UnnamedWord(3)`, and it checks that the result has the status `InvalidInput`.

```qvr
define invalid_fixture() : Bool !{} =
    let p <- Z.default_params()
    let word <- F.fixture_word(0.0, 0.0, 0.0)
    let infinity <- M.inf()
    let broken : Z.Word[1] = {center = 0.0, letters = [infinity], present = [true], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 0.0, return_to_source = 1.0}
    let padded : Z.Word[2] = {center = 0.0, letters = [0.0, infinity], present = [true, false], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 0.0, return_to_source = 1.0}
    let none : (Z.Word[1])[Fin 0] = for i : Fin 0. word
    let draws <- F.unit_draws()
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

#! A word whose failure probability is above one or below zero is refused.
define failure_range_fixture() : Bool !{} =
    let p <- Z.default_params()
    let draws <- F.unit_draws()
    let above : Z.Word[1] = {center = 0.0, letters = [0.0], present = [true], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 1.5, return_to_source = 1.0}
    let below : Z.Word[1] = {center = 0.0, letters = [0.0], present = [true], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = -0.5, return_to_source = 1.0}
    let high <- run_with[0, 1, 1](p, [above], 0.0, for i : Fin 0. draws)
    let low <- run_with[0, 1, 1](p, [below], 0.0, for i : Fin 0. draws)
    case (high.status, low.status)
        (InvalidInput, InvalidInput) =>
            return true
        _ =>
            return false

test "a failure probability outside the unit interval is refused" [numbers=float64] =
    expect failure_range_fixture()

#! Whether one word at 0 is refused under the parameters `p` with the
#! probability `source` of returning to a failed word.
define refused_input(p : Z.Params, source : Real) : Bool !{} =
    let draws <- F.unit_draws()
    let word : Z.Word[1] = {center = 0.0, letters = [0.0], present = [true], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 0.0, return_to_source = source}
    let path <- run_with[0, 1, 1](p, [word], 0.0, for i : Fin 0. draws)
    case path.status
        InvalidInput =>
            return true
        _ =>
            return false

#! The default parameters and a return probability of one are accepted. A
#! labile mean of zero, an acuity below one, an infinite flight time, and a
#! return probability above one or below zero are each refused.
define input_ranges_fixture() : Bool !{} =
    let p <- Z.default_params()
    let infinity <- M.inf()
    let accepted <- refused_input(p, 1.0)
    let instant <- refused_input((p \ labile_mean) ++ {labile_mean = 0.0}, 1.0)
    let blurred <- refused_input((p \ acuity) ++ {acuity = 0.5}, 1.0)
    let unending <- refused_input((p \ flight_time) ++ {flight_time = infinity}, 1.0)
    let above <- refused_input(p, 1.5)
    let below <- refused_input(p, -0.5)
    return not accepted && instant && blurred && unending && above && below

test "parameters and return probabilities out of range are refused" [numbers=float64] =
    expect input_ranges_fixture()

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

program seeded_first() : Run -> FirstDuration
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let path <- program simulate[60, 2, 1](p, words, 0.0)
    let duration <- first_duration(path)
    return duration

test "a seeded run of the drawn simulation completes with a first fixation near its mean of 298 ms" [numbers=float64, seed=5] =
    expect seeded_first() == 298.0 within 141.5

object Tick : FinSet 1
object Sums : Real 3
object Moment : Real 1

#! A scan whose cell runs `simulate` itself once per position, on the line
#! of two one-letter words seven characters apart with the gaze on the
#! first, and adds three summaries of the run.
program run_cell(tick, sums_prev) : Tick * Sums -> Sums
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let path <- program simulate[40, 2, 1](p, words, 0.0)
    let add <- run_summary(path)
    let sums = sums_prev + add
    return sums

#! The first fixation's duration and its squared deviation from 298 ms, and
#! the squared deviation of the second fixation's location from the second
#! word's center.
define run_summary(path : Scanpath[40]) : Real[Fin 3] !{} =
    let duration = path.fixations[0].duration
    let location = path.fixations[1].location
    return [duration, (duration - 298.0) * (duration - 298.0), (location - 7.0) * (location - 7.0)]

define run_all = scan(run_cell, init=s0)

#! The mean of summary `which` over 200 runs.
program run_mean(which : Int) : Tick -> Moment
    let s0 = [0.0, 0.0, 0.0]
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
#! second word's center has mean 1.55^2 = 2.4025. Over 200 runs, each mean
#! must lie within four standard errors of its value: 10.006, 518.5 and
#! 0.961, from the standard deviations of a single run, 35.374, 1833.24
#! (from the fourth central moment of the sum of gamma variables) and
#! 1.55^2 sqrt(2).
test "repeated runs give the first fixation its mean duration" [numbers=float64, seed=61] =
    expect run_mean(run_ticks(), 0) == 298.0 within 10.006

test "repeated runs give the first fixation the variance of three gamma stages" [numbers=float64, seed=67] =
    expect run_mean(run_ticks(), 1) == 1251.3336 within 518.5

test "repeated runs land with the spread of a seven-character saccade" [numbers=float64, seed=71] =
    expect run_mean(run_ticks(), 2) == 2.4025 within 0.961


#! The run of the first two tests, except that the first launch, the
#! seventh event, draws the landing error 2, and the landing, the eighth
#! event, draws `choice`. The eyes land at 7 + 2 * 1.55 = 10.1 at 323 ms,
#! 3.1 characters from the second word's center, so that a refixation is
#! programmed with probability 0.05 * 3.1 = 0.155.
define landed_path(choice : Real) : Scanpath[40] !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let ones = for i : Fin 40. 1.0
    let choices = for i : Fin 40. select(int(i) == 7, choice, 0.5)
    let errors = for i : Fin 40. select(int(i) == 6, 2.0, 0.0)
    let packets <- E.packed(ones, ones, ones, choices, for i : Fin 40. 0.5, errors)
    run_with[40, 2, 1](p, [first, second], 0.0, packets)

#! A draw of 0.16 programs no refixation, and the run completes with two
#! fixations. A draw of 0.15 programs one: its labile stage ends at 323 +
#! 125 = 448 ms and M2 at 473 ms, when the second fixation ends, and the
#! third fixation, on the second word, begins 25 ms later at 498 ms, before
#! the second word is integrated.
define refixation_fixture() : Bool !{} =
    let stays <- landed_path(0.16)
    let returns <- landed_path(0.15)
    let a = stays.fixations[1]
    let b = returns.fixations[1]
    let c = returns.fixations[2]
    case (stays.status, returns.status)
        (Completed, Completed) =>
            return stays.recorded == 2 && a.word == 1 && a.onset == 323.0 && abs(a.location - 10.1) < 1e-9 && returns.recorded == 3 && b.word == 1 && b.onset == 323.0 && b.duration == 150.0 && c.word == 1 && c.onset == 498.0
        _ =>
            return false

test "a landing 3.1 characters from the center refixates for a draw below 0.155 and not above it" [numbers=float64] =
    expect refixation_fixture()

#! A run whose last state records a refused event, here a timer that named
#! position 3, is collected with the status `InvalidInput`.
define refused_run() : Bool !{} =
    let p <- Z.default_params()
    let s <- E.initial(p, 0.0, 0)
    let reason : D.Option[E.EventProblem] = D.Some(E.UnnamedWord(3))
    let stopped = (s \ refused) ++ {refused = reason}
    let path <- collect[1](s, [stopped])
    case path.status
        InvalidInput =>
            return true
        _ =>
            return false

test "a run that ends in a refused event is collected as invalid input" [numbers=float64] =
    expect refused_run()
```

## References

- Reichle, E. D., Warren, T., & McConnell, K. (2009). Using E-Z Reader to model the effects of higher level language processing on eye movements during reading. *Psychonomic Bulletin & Review*, 16(1), 1–21. [doi:10.3758/PBR.16.1.1](https://doi.org/10.3758/PBR.16.1.1)
