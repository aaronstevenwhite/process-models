---
title: "The SWIFT model"
description: "Combines target selection, landing densities, processing rates, and jump scores into the SWIFT likelihood of a fully observed history."
---

This example computes the probability of a history of reading events under SWIFT when every event is observed. SWIFT ([Engbert, Nuthmann, Richter, and Kliegl, 2005](https://doi.org/10.1037/0033-295X.112.4.777)) holds that readers process several words in parallel, that a timer largely independent of processing triggers saccades, and that the activations of the words determine the targets. This example combines the parts of the model that the package provides and checks each against values computed by hand.

We follow the formulation of [Seelig, Rabe, Malem-Shinitski, Risse, Reich, and Engbert (2020, Section 2)](https://doi.org/10.1016/j.jmp.2019.102313), in which the state of the model is a vector of counters: one each for the timer, the two stages of saccade programming and the execution of the saccade, and one for the processing of each word. A transition changes one counter by one step, and between transitions each counter has a fixed rate. If the whole history of transitions were observed, its likelihood would thus be the [score of a path](../jumps.qvr.md#a-path), with rates from [`reading.activation`](../activation.qvr.md) and landing positions from [`reading.targeting`](../targeting.qvr.md).

A recording of eye movements shows only the fixations, and so the likelihood of a scanpath must average over the histories that could have produced it. Seelig et al. (2020, Section 3) approximate this average by evaluating the probability of each fixation position on one simulated realization of the activations and by estimating the density of each fixation duration from simulated durations. The example covers only the likelihood given the history.

The imports below bring in the three modules of the package that the example checks, the race score of `chronometry`, and the list type that the race score takes.

```qvr
import chronometry.races as R
import reading.activation as A
import reading.jumps as J
import reading.targeting as T
import std.data as D
import std.math as M
import std.weights as weights
```

## Targets, landing positions, and rates

The first test evaluates the target probabilities, the landing density and the score of one event. With activations $(1, 2, 0)$ and $\gamma = 1$, the targets have probabilities $(1/3, 2/3, 0)$. A landing position one character from each of two word centers, with unit spread and no dependence of the shift or the spread on the launch distance, has density $\phi(1)$ whichever word was the target, and so this test does not constrain the terms that are linear in that distance. A separate test lets the mean and the spread depend on the launch distance. With one word, landings at $3.5$ and $4.5$ have log densities $\log \phi(0)$ and $\log \phi(1)$. With two words weighted $1/3$ and $2/3$, a landing at the first center has log density $\log(\phi(0)/3 + 2\phi(4)/3)$.

With rates $(2, 3, 0)$, the second event after $0.7$ units has log density $\log 3 - 0.7 \times 5$, and the third event is impossible. The same density follows from a race between two exponential finishing times, and the test compares the two scores.

The remaining tests evaluate the rates. A field with extents 2 and 4 has rate $3/(2 \times 6) = 1/4$ at the gaze and zero at 3 letters to the left. With a length exponent of one, a word with present letters at 0 and 1 and a padded letter at 3 has rate $(1/4 + 15/64)/2$, which the padded letter would change if it were counted. A timer with 15 steps, a mean of 250, and inhibition $1/2$ at the maximal activation has rate $(15/250)/1.5 = 0.04$.

```qvr
define swift_fixture() : Bool !{} =
    let log_targets <- T.target_log_weights[3]([1.0, 2.0, 0.0], 1.0)
    let landing <- T.landing_log_density[2]([1.0, 2.0], 1.0, [0.0, 2.0], 0.0, 1.0, [0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 0.0])
    let jump <- J.jump_score[3]([2.0, 3.0, 0.0], 0.7, 1)
    let stopped <- J.jump_score[3]([2.0, 3.0, 0.0], 0.7, 2)
    let laws : D.List[Sampleable[Real]] = D.Cons(Exponential(rate=2.0), D.Cons(Exponential(rate=3.0), D.Nil))
    let race <- R.score(laws, R.Finish(1, 0.7))
    case (race, jump, stopped)
        (D.Ok(score), D.Ok(jumped), D.Ok(halted)) =>
            return sum(abs(exp(log_targets) - [1.0 / 3.0, 2.0 / 3.0, 0.0])) < 1e-12 && abs(landing + 1.4189385332046727) < 1e-12 && abs(jumped - log(3.0) + 3.5) < 1e-12 && exp(halted) == 0.0 && abs(score - jumped) < 1e-12
        _ =>
            return false

test "a conditional field gives normalized targets and the complete-path jump score" [numbers=float64] =
    expect swift_fixture()

define distance_fixture() : Bool !{} =
    let centered <- T.landing_log_density[1]([1.0], 1.0, [4.0], 0.0, 3.5, [0.5], [0.25], [0.5], [0.125])
    let beyond <- T.landing_log_density[1]([1.0], 1.0, [4.0], 0.0, 4.5, [0.5], [0.25], [0.5], [0.125])
    let mixed <- T.landing_log_density[2]([1.0, 2.0], 1.0, [0.0, 4.0], 0.0, 0.0, [0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 0.0])
    let expected = log(exp(-0.9189385332046727) / 3.0 + 2.0 * exp(-8.0 - 0.9189385332046727) / 3.0)
    return abs(centered + 0.9189385332046727) < 1e-12 && abs(beyond + 1.4189385332046727) < 1e-12 && abs(mixed - expected) < 1e-12

test "the landing mean and spread depend on the launch distance and the targets are weighted" [numbers=float64] =
    expect distance_fixture()

test "a letter outside the processing field contributes no rate" [numbers=float64] =
    expect A.character_rate(-3.0, 2.0, 4.0) == 0.0 within 1e-15

test "the processing field has its declared foveal rate" [numbers=float64] =
    expect A.character_rate(0.0, 2.0, 4.0) == 0.25 within 1e-12

define padded_word_fixture() : Bool !{} =
    let positions = [[0.0, 1.0, 3.0], [-2.0, -1.0, 0.0]]
    let present = [[true, true, false], [true, true, true]]
    let rates <- A.word_rates[2, 3](positions, present, 0.0, 2.0, 4.0, 1.0)
    return sum(abs(rates - [0.2421875, 0.14583333333333334])) < 1e-12

test "padding does not enter the word-length correction" [numbers=float64] =
    expect padded_word_fixture()

test "foveal inhibition slows the timer rate" [numbers=float64] =
    expect A.timer_rate(15, 250.0, 50.0, 50.0, 0.5) == 0.04 within 1e-12
```

## The score of a path

The last test scores a path of two events and a final interval. Let the first event occur after $0.5$ units at rate 2 out of a total of 5, and the second after $0.25$ units at rate 4 out of a total of 4. Nothing then happens for 2 units at total rate 1. The log density is

$$(\log 2 - 2.5) + (\log 4 - 1) - 2 = \log 8 - 5.5.$$

The test compares `path_score` with this value to within $10^{-14}$, and it would fail if the final interval were left out.

```qvr
define path_fixture() : Bool !{} =
    let first : J.PathStep[2] = {rates = [2.0, 3.0], jump = {elapsed = 0.5, event = 0}}
    let second : J.PathStep[2] = {rates = [0.0, 4.0], jump = {elapsed = 0.25, event = 1}}
    let scored <- J.path_score[2, 2]([first, second], [1.0, 0.0], 2.0)
    case scored
        D.Ok(path) =>
            return abs(path + 3.4205584583201643) < 1e-14
        D.Err(_) =>
            return false

test "a complete jump path includes the terminal survival factor" [numbers=float64] =
    expect path_fixture()
```

## The likelihood of a history

```qvr
#! The parameters of the restricted model of Seelig et al. (2020, Table 2):
#! the number of steps and the mean duration of the timer, the two saccade
#! stages and the execution; the foveal inhibition of the timer; the number
#! of activation steps; the intercept and frequency slope of the ceilings;
#! the half-width of the processing span; the length exponent; the target
#! power; the refixation factor R; and the landing law. The restricted
#! model has no global decay. The mislocated-fixation factor M is left out.
#! Under the likelihood's definition (Section 3.1), a fixation is
#! mislocated when it lands on a word other than the selected target, and
#! it then resets the timer (Section 3, case 3). The flag of one landing
#! thus changes which later timer step completes, so the exact likelihood
#! sums the targets out by a forward chain over the saccades whose state is
#! the timer step at each landing, which the compiler cannot yet state.
export record SwiftParams {timer_steps : Int, timer_mean : Real, inhibition : Real, labile_steps : Int, labile_mean : Real, nonlabile_steps : Int, nonlabile_mean : Real, execution_steps : Int, execution_mean : Real, activation_steps : Int, intercept : Real, slope : Real, span : Real, length_exponent : Real, power : Real, refixation : Real, landing : T.LinearLanding}

#! A line of text: each word's letter positions, padded to a common length
#! with `present` marking the letters, its center, its log frequency, and
#! the largest log frequency of the corpus.
export family Line[Word : Nat, Letter : Nat] : Type = {characters : Real[Fin Word, Fin Letter], present : Bool[Fin Word, Fin Letter], centers : Real[Fin Word], log_frequency : Real[Fin Word], max_log_frequency : Real}

#! One observed transition: the time since the previous one and the counter
#! that moved, 0 the timer, 1 to 3 the labile, nonlabile and execution
#! stages, and 4 + j word j.
export record Transition {elapsed : Real, event : Int}

#! The counters after a transition, with whether the running labile stage
#! was started by a refixation, and what the transition did: the rates that
#! governed it, whether it ended a saccade, how many saccades have ended,
#! and whether a saccade has ended with no landing position left.
export family Counters[Word : Nat, Event : Nat] : Type = {timer : Int, labile : D.Option[Int], nonlabile : D.Option[Int], execution : D.Option[Int], words : Int[Fin Word], falling : Bool[Fin Word], done : Bool[Fin Word], gaze : Real, fixated : Int, refixation_program : Bool, launch : Real, aim : Real[Fin Word], saccades : Int, blocked : Bool, landed : Bool, applied : Real[Fin Event]}

define running(counter : D.Option[Int]) : Bool !{} =
    case counter
        D.Some(_) =>
            return true
        D.None =>
            return false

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
    return argmin(abs(centers - gaze))

#! The activations: each word's ceiling times the fraction of its counter.
define activations[Word : Nat, Event : Nat](p : SwiftParams, ceilings : Real[Fin Word], s : Counters[Word, Event]) : Real[Fin Word] !{} =
    return ceilings * real(s.words) / real(p.activation_steps)

#! The rate of every counter in a state (Seelig et al., 2020, Table 1): the
#! timer slowed by the activation of the fixated word, each running stage at
#! its number of steps over its mean duration, and each unfinished word at
#! its processing rate scaled by the number of activation steps over the
#! intercept. A labile stage started by a refixation has its mean duration
#! multiplied by f_r = 1/R (Section 3, case 3, Eq. 25). A labile stage at
#! its last step pauses while a nonlabile stage or a saccade runs (Section
#! 3, case 1), and a word still rising pauses during a saccade (Section
#! 2.4).
export define counter_rates[Word : Nat, Letter : Nat, Event : Nat](
    p : SwiftParams, line : Line[Word, Letter], ceilings : Real[Fin Word], s : Counters[Word, Event],
) : Real[Fin Event] !{} =
    let activation <- activations[Word, Event](p, ceilings, s)
    let timer <- A.timer_rate(p.timer_steps, p.timer_mean, activation[s.fixated], p.intercept, p.inhibition)
    let labile_on <- running(s.labile)
    let nonlabile_on <- running(s.nonlabile)
    let executing <- running(s.execution)
    let last_step <- ends(s.labile, p.labile_steps)
    let paused = last_step && (nonlabile_on || executing)
    let duration_scale = select(s.refixation_program, 1.0 / p.refixation, 1.0)
    let labile = select(labile_on && not paused, real(p.labile_steps) / (p.labile_mean * duration_scale), 0.0)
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
        return (((s \ timer) \ labile) \ refixation_program) ++ {timer = 0, labile = fresh, refixation_program = false}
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

#! The end of a saccade moves the gaze to the next landing position. A
#! landing on the word fixated before, a refixation, resets the timer and
#! starts a labile stage at once, replacing any labile stage that was
#! running (Section 3, case 3).
define execution_event[Word : Nat, Letter : Nat, Event : Nat, Saccade : Nat](p : SwiftParams, line : Line[Word, Letter], s : Counters[Word, Event], landings : Real[Fin Saccade]) : Counters[Word, Event] !{} =
    let ending <- ends(s.execution, p.execution_steps)
    let execution <- stepped(s.execution, p.execution_steps)
    if ending then
        if s.saccades < length(landings) then
            let landing = landings[s.saccades]
            let fixated <- nearest_word[Word](line.centers, landing)
            let moved = (((((s \ execution) \ gaze) \ fixated) \ landed) \ saccades) ++ {execution = execution, gaze = landing, fixated = fixated, landed = true, saccades = s.saccades + 1}
            if fixated == s.fixated then
                let fresh : D.Option[Int] = D.Some(0)
                return (((moved \ timer) \ labile) \ refixation_program) ++ {timer = 0, labile = fresh, refixation_program = true}
            else
                return moved
        else
            return ((s \ execution) \ blocked) ++ {execution = execution, blocked = true}
    else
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
define advance[Word : Nat, Letter : Nat, Event : Nat, Saccade : Nat](
    p : SwiftParams, line : Line[Word, Letter], ceilings : Real[Fin Word], landings : Real[Fin Saccade], s : Counters[Word, Event], t : Transition,
) : Counters[Word, Event] !{} =
    let applied <- counter_rates[Word, Letter, Event](p, line, ceilings, s)
    let fresh = ((s \ applied) \ landed) ++ {applied = applied, landed = false}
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
                    execution_event[Word, Letter, Event, Saccade](p, line, fresh, landings)
                else
                    word_event[Word, Event](p, fresh, t.event - 4)

#! The counters before any transition: the timer at zero, no stage running,
#! every word unprocessed, and the eyes on the word nearest the gaze.
define initial_counters[Word : Nat, Letter : Nat, Event : Nat](line : Line[Word, Letter], gaze : Real) : Counters[Word, Event] !{} =
    let fixated <- nearest_word[Word](line.centers, gaze)
    let off : D.Option[Int] = D.None
    return {timer = 0, labile = off, nonlabile = off, execution = off, words = for i : Fin Word. 0, falling = for i : Fin Word. false, done = for i : Fin Word. false, gaze = gaze, fixated = fixated, refixation_program = false, launch = gaze, aim = for i : Fin Word. 0.0, saccades = 0, blocked = false, landed = false, applied = for k : Fin Event. 0.0}

#! The counters after the last transition, or the initial counters if
#! there is none.
define final_counters[Word : Nat, Event : Nat, Step : Nat](start : Counters[Word, Event], states : (Counters[Word, Event])[Fin Step]) : Counters[Word, Event] !{} =
    if length(states) == 0 then
        return start
    else
        return states[length(states) - 1]

#! What the likelihood observes of a history: the rates, waits and counters
#! of the transitions, each step's rates computed from the counters before
#! it, the rates of the final interval, and, for each of the `Saccade`
#! saccades in order, the log target weights at selection and the launch
#! site, with each word's landing parameters; with how many saccades the
#! transitions end and whether one ended with no landing position left.
export family Observed[Word : Nat, Event : Nat, Step : Nat, Saccade : Nat] : Type = {rates : Real[Fin Step, Fin Event], waits : Real[Fin Step], events : Int[Fin Step], terminal : Real[Fin Event], aims : Real[Fin Saccade, Fin Word], launches : Real[Fin Saccade], parameters : (T.LinearLanding)[Fin Word], saccades : Int, blocked : Bool}

export define observed[Word : Nat, Letter : Nat, Event : Nat, Step : Nat, Saccade : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], landings : Real[Fin Saccade],
) : Observed[Word, Event, Step, Saccade] !{} =
    let ceilings <- A.activation_ceiling[Word](line.log_frequency, line.max_log_frequency, p.intercept, p.slope)
    let start <- initial_counters[Word, Letter, Event](line, gaze)
    let states <- scan(transitions, start, s -> t -> advance(p, line, ceilings, landings, s, t))
    let last <- final_counters[Word, Event, Step](start, states)
    let terminal <- counter_rates[Word, Letter, Event](p, line, ceilings, last)
    let rates = map(states, s -> s.applied)
    let landed = map(states, s -> s.landed)
    let aims = compact(landed, map(states, s -> s.aim), capacity=Saccade)
    let launches = compact(landed, map(states, s -> s.launch), capacity=Saccade)
    let waits = map(transitions, t -> t.elapsed)
    let events = map(transitions, t -> t.event)
    return {rates = rates, waits = waits, events = events, terminal = terminal, aims = aims.values, launches = launches.values, parameters = for k : Fin Word. p.landing, saccades = last.saccades, blocked = last.blocked}

object History : FinSet 1

#! SWIFT's likelihood of a fully observed history: the transitions and the
#! final interval are a path of the counters' jump process, with each
#! step's rates computed from the counters, and each saccade's landing
#! position is observed from the landing law of its target, summed out over
#! the targets with the weights the activations gave them at selection.
export program swift_history[Word : Nat, Letter : Nat, Event : Nat, Step : Nat, Saccade : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade],
) : History -> History
    let seen <- observed[Word, Letter, Event, Step, Saccade](p, line, gaze, transitions, landings)
    let rates = seen.rates
    let waits = seen.waits
    let events = seen.events
    let terminal = seen.terminal
    let path <- program J.jump_path[Event, Step](rates, waits, events, terminal, final_wait)
    let aims = seen.aims
    let launches = seen.launches
    let parameters = seen.parameters
    let order = for k : Fin Saccade. int(k)
    let centers = line.centers
    marginalize target : Word <- Categorical(logits=aims) [over=Saccade]
        let center = centers[target]
        observe landings : Saccade <- T.Swift.law(parameters[target], launches, center, 0.0) [via=order]
    return final_wait

#! Why a history cannot be scored.
export family HistoryProblem : Type
    constructor InvalidParameters : HistoryProblem
    constructor InvalidHistory : HistoryProblem

#! Whether the parameters are in range: every stage and the activation
#! with at least one step and a positive mean, a positive intercept and
#! span, a nonnegative inhibition, length exponent and target power, a
#! positive refixation factor, and a landing spread that is positive at
#! every distance.
define valid_parameters(p : SwiftParams) : Bool !{} =
    let finite <- M.finite(p.timer_mean + p.inhibition + p.labile_mean + p.nonlabile_mean + p.execution_mean + p.intercept + p.slope + p.span + p.length_exponent + p.power + p.refixation + p.landing.shift_intercept + p.landing.shift_slope + p.landing.spread_intercept + p.landing.spread_slope)
    let steps = p.timer_steps >= 1 && p.labile_steps >= 1 && p.nonlabile_steps >= 1 && p.execution_steps >= 1 && p.activation_steps >= 1
    let means = p.timer_mean > 0.0 && p.labile_mean > 0.0 && p.nonlabile_mean > 0.0 && p.execution_mean > 0.0
    return finite && steps && means && p.intercept > 0.0 && p.span > 0.0 && p.inhibition >= 0.0 && p.length_exponent >= 0.0 && p.power >= 0.0 && p.refixation > 0.0 && p.landing.spread_intercept > 0.0 && p.landing.spread_slope >= 0.0

define history_weight[Word : Nat, Letter : Nat, Event : Nat, Step : Nat, Saccade : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade],
) : Real * LogWeight !{} =
    handle score with weights.weigh in
        swift_history[Word, Letter, Event, Step, Saccade](p, line, gaze, transitions, final_wait, landings)

#! The log likelihood of a fully observed history. The parameters are
#! refused if they are out of range, and the history if
#! `Event` is not four more than `Word`, if it does not hold exactly
#! `Saccade` saccades, if a transition names no counter, or if a
#! wait, a landing position or the gaze is not finite or a wait is negative.
export define history_score[Word : Nat, Letter : Nat, Event : Nat, Step : Nat, Saccade : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade],
) : D.Result[HistoryProblem, Real] !{} =
    let valid <- valid_parameters(p)
    if not valid then
        return D.Err(InvalidParameters)
    else
        history_checked[Word, Letter, Event, Step, Saccade](p, line, gaze, transitions, final_wait, landings)

define history_checked[Word : Nat, Letter : Nat, Event : Nat, Step : Nat, Saccade : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade],
) : D.Result[HistoryProblem, Real] !{} =
    let seen <- observed[Word, Letter, Event, Step, Saccade](p, line, gaze, transitions, landings)
    let shaped = length(seen.terminal) == length(line.centers) + 4
    let finite <- M.finite(sum(seen.waits) + final_wait + sum(landings) + gaze)
    let timed = finite && sum(real(seen.waits < 0.0)) == 0.0 && final_wait >= 0.0
    let named = sum(real(seen.events < 0) + real(seen.events >= length(seen.terminal))) == 0.0
    if not shaped || not named || seen.blocked || seen.saccades != length(landings) || not timed then
        return D.Err(InvalidHistory)
    else
        let run <- history_weight[Word, Letter, Event, Step, Saccade](p, line, gaze, transitions, final_wait, landings)
        return D.Ok(weight_value(run[1]))
```

```qvr
#! The parameters and line of the hand-valued histories: two one-letter
#! words at 0 and 6, both of log frequency 0, and one step for the timer,
#! each saccade stage and each activation.
define fixture_params() : SwiftParams !{} =
    let landing : T.LinearLanding = {shift_intercept = 0.5, shift_slope = 0.25, spread_intercept = 1.0, spread_slope = 0.5}
    return {timer_steps = 1, timer_mean = 250.0, inhibition = 0.6, labile_steps = 1, labile_mean = 100.0, nonlabile_steps = 1, nonlabile_mean = 50.0, execution_steps = 1, execution_mean = 20.0, activation_steps = 1, intercept = 50.0, slope = 0.75, span = 8.0, length_exponent = 0.5, power = 1.0, refixation = 0.9, landing = landing}

define fixture_line() : Line[2, 1] !{} =
    return {characters = [[0.0], [6.0]], present = [[true], [true]], centers = [0.0, 6.0], log_frequency = [0.0, 0.0], max_log_frequency = 1.0}

#! The score of a history from gaze 0 with one saccade, or negative
#! infinity if it is refused.
define scored_or_never[Event : Nat, Step : Nat](p : SwiftParams, history : Transition[Fin Step], final_wait : Real, landing : Real) : Real !{} =
    let line <- fixture_line()
    let scored <- history_score[2, 1, Event, Step, 1](p, line, 0.0, history, final_wait, [landing])
    case scored
        D.Ok(value) =>
            return value
        D.Err(_) =>
            let never <- M.inf()
            return 0.0 - never

#! Word 0 rises after 10 units and word 1 after 15, the timer ends after 20,
#! the labile stage after 30, the nonlabile stage after 5 and the saccade
#! after 8, landing at 5.5, and nothing happens for 12 more.
define history_fixture() : Real !{} =
    let p <- fixture_params()
    let history : Transition[Fin 6] = [{elapsed = 10.0, event = 4}, {elapsed = 15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    scored_or_never[6, 6](p, history, 12.0, 5.5)

#! Word 0 rises after 5 units, so that it is the only target; the timer ends
#! after 20, the labile stage after 30, the nonlabile stage after 5 and the
#! saccade after 8, landing at 0.5 on word 0 again while word 1, still
#! rising, pauses. The refixation starts a labile stage whose mean duration
#! is multiplied by 1/0.9, which ends after 25, and nothing happens for 10
#! more.
define refixation_fixture() : Real !{} =
    let p <- fixture_params()
    let history : Transition[Fin 6] = [{elapsed = 5.0, event = 4}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}, {elapsed = 25.0, event = 1}]
    scored_or_never[6, 6](p, history, 10.0, 0.5)

#! Word 1 rises after 5 units, so that it is the only target; the timer
#! ends after 20 and the labile stage after 30; the timer ends again after
#! 5, and the new labile stage, at its last step, pauses through the
#! nonlabile stage, which ends after 5, and the saccade, which ends after 8,
#! landing at 5.5 on word 1; the labile stage then ends after 4, and
#! nothing happens for 6 more.
define pausing_fixture() : Real !{} =
    let p <- fixture_params()
    let history : Transition[Fin 7] = [{elapsed = 5.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 0}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}, {elapsed = 4.0, event = 1}]
    scored_or_never[6, 7](p, history, 6.0, 5.5)

#! A labile stage that ends while the nonlabile stage of the previous
#! program runs, which the pause makes impossible.
define overlapping_history() : Transition[Fin 6] !{} =
    return [{elapsed = 10.0, event = 0}, {elapsed = 20.0, event = 1}, {elapsed = 5.0, event = 0}, {elapsed = 5.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]

#! Whether a history of six transitions and one saccade from gaze 0 is
#! refused.
define refused[Event : Nat](p : SwiftParams, history : Transition[Fin 6], final_wait : Real, landing : Real) : Bool !{} =
    let line <- fixture_line()
    let scored <- history_score[2, 1, Event, 6, 1](p, line, 0.0, history, final_wait, [landing])
    case scored
        D.Ok(_) =>
            return false
        D.Err(_) =>
            return true

#! Refusals: a refixation factor of zero; a counter vector that is not
#! four more than the words; a negative wait; and a history that ends fewer
#! saccades than it has landing positions.
define refusals() : Bool !{} =
    let p <- fixture_params()
    let wide = (p \ refixation) ++ {refixation = 0.0}
    let base : Transition[Fin 6] = [{elapsed = 10.0, event = 4}, {elapsed = 15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let accepted <- refused[6](p, base, 12.0, 5.5)
    let parameters <- refused[6](wide, base, 12.0, 5.5)
    let misshaped <- refused[5](p, base, 12.0, 5.5)
    let backwards : Transition[Fin 6] = [{elapsed = 10.0, event = 4}, {elapsed = -15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 3}]
    let negative <- refused[6](p, backwards, 12.0, 5.5)
    let unlanded : Transition[Fin 6] = [{elapsed = 10.0, event = 4}, {elapsed = 15.0, event = 5}, {elapsed = 20.0, event = 0}, {elapsed = 30.0, event = 1}, {elapsed = 5.0, event = 2}, {elapsed = 8.0, event = 5}]
    let surplus <- refused[6](p, unlanded, 12.0, 5.5)
    return not accepted && parameters && misshaped && negative && surplus

test "a fully observed history scores its transitions, final interval and landing" [numbers=float64] =
    expect history_fixture() == -35.232004219602864 within 1e-12

test "a refixation starts a labile stage at once and a rising word pauses during the saccade" [numbers=float64] =
    expect refixation_fixture() == -31.179700202426066 within 1e-12

test "a labile stage at its last step pauses through the nonlabile stage and the saccade" [numbers=float64] =
    expect pausing_fixture() == -38.1672103393766 within 1e-12

#! The history is accepted and scored at probability zero.
define overlap_impossible() : Bool !{} =
    let p <- fixture_params()
    let history <- overlapping_history()
    let rejected <- refused[6](p, history, 12.0, 5.5)
    let scored <- scored_or_never[6, 6](p, history, 12.0, 5.5)
    let never <- M.inf()
    return not rejected && scored == 0.0 - never

test "a labile stage cannot end while a nonlabile stage runs" [numbers=float64] =
    expect overlap_impossible()

test "out-of-range parameters and impossible histories are refused" [numbers=float64] =
    expect refusals()
```

## References

- Engbert, R., Nuthmann, A., Richter, E. M., & Kliegl, R. (2005). SWIFT: A dynamical model of saccade generation during reading. *Psychological Review*, 112(4), 777–813. [doi:10.1037/0033-295X.112.4.777](https://doi.org/10.1037/0033-295X.112.4.777)
- Seelig, S. A., Rabe, M. M., Malem-Shinitski, N., Risse, S., Reich, S., & Engbert, R. (2020). Bayesian parameter estimation for the SWIFT model of eye-movement control during reading. *Journal of Mathematical Psychology*, 95, 102313. [doi:10.1016/j.jmp.2019.102313](https://doi.org/10.1016/j.jmp.2019.102313)
