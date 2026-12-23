---
title: "Events of the E-Z Reader model"
description: "The timers, integration failures, regressions, and saccades of E-Z Reader 10 as events that each update one state or refuse a timer that names no word, checked on hand-built states with fixed draws."
---

A simulation of [E-Z Reader](ez_reader.qvr.md) must say what follows when each of the model's concurrent processes ends. The model runs several processes at once: the two lexical stages of the attended word (the familiarity check $L_1$ and lexical access $L_2$), the integration of the word before it, the labile stage $M_1$ and the nonlabile stage $M_2$ of a saccade program, and a saccade in flight. Each process ends at a time that is fixed when it begins, in most cases by a draw from a gamma distribution.

This module defines the state of the model and the update that the end of each process makes to it. [The simulation](ez_reader_simulation.qvr.md) repeatedly applies the update for the process that ends first.

## Integration failure and regressions

Following [Reichle et al. (2009, pp. 6–7)](https://doi.org/10.3758/PBR.16.1.1), integration of a word can fail in two ways: it may end in failure, with a probability given for the word, or the next word may complete $L_2$ before the integration is finished. In both cases, attention and the eyes are directed back to the word with probability `return_to_source`, and otherwise to the word before it. In this module, a failure on the first word of the line always returns to that word.

Any saccade program in $M_1$ is replaced by the program for the regression, but a program that has reached $M_2$ is still executed ([Reichle et al., 2009, pp. 4, 7–8](https://doi.org/10.3758/PBR.16.1.1)).

## Simulation choices

The published description does not fix every detail that a simulator needs, and we settle the following ones.

- The mean absolute distance $\bar d$ of a word's letters from the gaze is measured when $L_1$ begins and does not change if the eyes move during the stage.
- A landing position belongs to the word with the nearest center.
- A program that completes $M_1$ waits if another saccade is in $M_2$ or in flight.
- If several events are due at the same time, the launch of a saccade comes first, followed by a landing, the arrival of a fixation's input at the brain, the end of $M_1$, the end of integration, and the end of a lexical stage.
- Integration can end in failure only for a word beyond the last word whose integration has already failed, whereas [Reichle et al. (2009, p. 7)](https://doi.org/10.3758/PBR.16.1.1) make the probability of a failure on the second pass very small. On rereading, integration can still be overtaken by recognition of the next word.
- A program whose target lies before the fixated word takes longer by the fixed `regression_delay`, while a program started by a failure on the fixated word itself takes the usual time.
- The duration $D$ of the fixation from which a saccade is launched is at least one millisecond in the equation for the landing error.
- The delay between the eye and the brain applies to the input of every fixation. We take this from the description of the stage $V$ by [Reichle et al. (2009, p. 3)](https://doi.org/10.3758/PBR.16.1.1), the stage in which the visual features of the page are propagated from the retina to the brain. When $L_1$ begins, $\bar d$ is thus measured from the gaze of the latest fixation whose input has reached the brain, that is, from the position of the eyes one delay earlier.

The simulation ends when the last word has been integrated.

## The state

The state holds the current time, the gaze and the word it falls on, the onset of the current fixation, the lexical phase of the attended word, one timer for each process, among them `labile` for $M_1$ and `committed` for $M_2$, and the saccade in flight. It also holds the gaze that has reached the brain (`seen`) and the fixations whose input is still in transit (`sights`). Each landing appends a `Sight` with its gaze and its time of arrival, one `visual_delay` after the landing, and the arrival of a sight is an event that sets `seen`.

A `Timer` gives its word, as a position in the tensor of words, and its deadline. The timer of a process is a `D.Option[Timer]`: `timer(word, deadline)` returns a running timer and `idle()` returns `D.None`, the timer of a process that is not running. `running` says which of the two a timer is, and `due` returns the deadline of a running timer and $+\infty$ for an idle one, so that an idle timer is never the first to end.

`repairing_through` is a `D.Option[Int]`. It is `D.None` until an integration fails, and afterwards it holds the largest position of a word whose integration has failed. Integration of that word or an earlier one cannot end in failure again.

The `Phase` of the attended word says which lexical timer is running: `Attention` for the shift of attention or the initial delay, `Familiarity` for $L_1$, and `Access` for $L_2$. `initial` returns the state at time zero, in which the first word is attended after the delay and every other timer is idle.

Each event also records whether it ended a fixation. A launch ends the fixation in progress, and so does the integration of the last word, unless a saccade is in flight at that time, in which case the run ends without a further fixation. `emitted` marks an event that ended a fixation, and `last` holds the fixation that it ended, which `current_fixation` computes from the gaze, the onset, and the current time.

## The next event

`next_event` is a function of the state and one `Noise` packet of six random numbers, with the empty effect row. The packet has three gamma multipliers with mean one (for the lexical stages and shifts of attention, for integration, and for the two motor stages), two uniform numbers (one that decides guessing, refixation, and the target of a regression, and one that decides the failure of integration), and one standard normal number for the landing error. An event that does not need a number leaves it unused.

No definition of this module has an effect. `simulate` of [the simulation](ez_reader_simulation.qvr.md) draws each of the six numbers for every event of a run, and `packed` assembles the six tensors of draws into a tensor of packets.

The family `Ending` lists the six kinds of event in the order that settles a tie: `Launch`, `Land`, `Arrive`, `Commit`, `Integrate`, and `Lexical`. `next_event` computes the deadline of each kind, takes the constructor at the `argmin` of the deadlines, which is the first of several equal ones, and applies the update of that kind at its deadline. The deadline of `Commit` is infinite while a program is in $M_2$ or a saccade is in flight, and otherwise it is the deadline of $M_1$ or the current time, whichever is later, so that a program that waited enters $M_2$ when the eyes land and not at its past deadline. If no process is running, every deadline is infinite, and the event changes only the time.

A timer gives its word as an `Int` position, and so the type checker does not establish that the tensor has a word at that position. `next_event` checks the position when the lexical timer, the integration timer, or `committed` comes due, and at the end of $L_2$ it also checks the integration timer of the word before. If the position `k` is negative or not less than the number of words, the event is refused: the state it returns has the time of the deadline and `refused` set to `D.Some(UnnamedWord(k))`, where `UnnamedWord` is the one constructor of `EventProblem`, and it is otherwise the state before the event with `emitted` reset. `initial` sets `refused` to `D.None`.

`next_event` holds a refused state, that is, it resets `emitted` and changes nothing else, whatever the packet is. The events start a timer only for a position that they have read from the tensor, and so we expect no run from `initial` on a nonempty line to be refused, though no test or property on this page establishes that.

The block below defines the records, the packet, and the events. `next_event` assumes a nonempty tensor of words that has passed the checks of [the simulation](ez_reader_simulation.qvr.md#running-the-simulation).

```qvr
import reading.examples.ez_reader as Z
import reading.examples.ez_reader_fixtures as F
import std.data as D
import std.math as M

export record Fixation {word : Int, location : Real, onset : Real, duration : Real}
export record Timer {word : Int, deadline : Real}
export record Flight {active : Bool, destination : Real, deadline : Real}
export record Sight {gaze : Real, arrival : Real}

#! Why an event is refused: a running timer names the word at this
#! position, which the tensor of words does not have.
export family EventProblem : Type
    constructor UnnamedWord : Int -> EventProblem

export family Phase : Type
    constructor Attention : Phase
    constructor Familiarity : Phase
    constructor Access : Phase

export record State {time : Real, gaze : Real, viewed : Int, onset : Real, phase : Phase, lexical : D.Option[Timer], integration : D.Option[Timer], labile : D.Option[Timer], committed : D.Option[Timer], flight : Flight, seen : Real, sights : D.List[Sight], repairing_through : D.Option[Int], finished : Bool, emitted : Bool, last : Fixation, refused : D.Option[EventProblem]}

#! Which of the six competing processes ends first, in the order that
#! breaks a tie between equal deadlines.
export family Ending : Type
    constructor Launch : Ending
    constructor Land : Ending
    constructor Arrive : Ending
    constructor Commit : Ending
    constructor Integrate : Ending
    constructor Lexical : Ending

export record Noise {lexical : Real, integration : Real, motor : Real, choice : Real, failure : Real, landing : Real}

#! The packets of `Event` events from the six drawn components.
export define packed[Event : Nat](
    lexical : Real[Fin Event], integration : Real[Fin Event], motor : Real[Fin Event],
    choice : Real[Fin Event], failure : Real[Fin Event], landing : Real[Fin Event],
) : Noise[Fin Event] !{} =
    let packets : Noise[Fin Event] = for i : Fin Event. {lexical = lexical[i], integration = integration[i], motor = motor[i], choice = choice[i], failure = failure[i], landing = landing[i]}
    return packets

#! A running timer for a word, due at `deadline`.
export define timer(word : Int, deadline : Real) : D.Option[Timer] !{} =
    let clocked : Timer = {word = word, deadline = deadline}
    return D.Some(clocked)

#! A timer that is not running.
export define idle() : D.Option[Timer] !{} =
    return D.None

#! When a timer ends: its deadline, or never if it is not running.
export define due(clock : D.Option[Timer]) : Real !{} =
    case clock
        D.Some(clocked) =>
            return clocked.deadline
        D.None =>
            let infinity <- M.inf()
            return infinity

export define running(clock : D.Option[Timer]) : Bool !{} =
    case clock
        D.Some(_) =>
            return true
        D.None =>
            return false

export define initial(p : Z.Params, gaze : Real, viewed : Int) : State !{} =
    let off <- idle()
    let never <- M.inf()
    let lexical <- timer(0, p.visual_delay)
    let flight : Flight = {active = false, destination = gaze, deadline = never}
    let none : Fixation = {word = viewed, location = gaze, onset = 0.0, duration = 0.0}
    let accepted : D.Option[EventProblem] = D.None
    return {time = 0.0, gaze = gaze, viewed = viewed, onset = 0.0, phase = Attention, lexical = lexical, integration = off, labile = off, committed = off, flight = flight, seen = gaze, sights = D.Nil, repairing_through = D.None, finished = false, emitted = false, last = none, refused = accepted}

export define current_fixation(s : State) : Fixation !{} =
    return {word = s.viewed, location = s.gaze, onset = s.onset, duration = s.time - s.onset}

define ended(s : State) : State !{} =
    let fixation <- current_fixation(s)
    return ((s \ emitted) \ last) ++ {emitted = true, last = fixation}

family Due[Letter : Nat] : Type = {ordinal : Int, word : Z.Word[Letter]}

#! The word a timer names, with its position: `D.None` if the timer is not
#! running, and the refusal `UnnamedWord(k)` if it names the position `k`,
#! which is not one of the words.
define due_word[Count : Nat, Letter : Nat](words : (Z.Word[Letter])[Fin Count], clock : D.Option[Timer]) : D.Result[EventProblem, D.Option[Due[Letter]]] !{} =
    case clock
        D.None =>
            let stopped : D.Option[Due[Letter]] = D.None
            return D.Ok(stopped)
        D.Some(clocked) =>
            let ordinal = clocked.word
            if ordinal >= 0 && ordinal < length(words) then
                let found : Due[Letter] = {ordinal = ordinal, word = words[ordinal]}
                let named : D.Option[Due[Letter]] = D.Some(found)
                return D.Ok(named)
            else
                return D.Err(UnnamedWord(ordinal))

#! The state with its next event refused for `problem`; `next_event`
#! changes it no further.
define refuse(s : State, problem : EventProblem) : State !{} =
    let reason : D.Option[EventProblem] = D.Some(problem)
    return (s \ refused) ++ {refused = reason}

#! Whether a word's integration has already failed once, so that it cannot
#! fail again.
define repaired(mark : D.Option[Int], ordinal : Int) : Bool !{} =
    case mark
        D.None =>
            return false
        D.Some(through) =>
            return ordinal <= through

define repair_mark(mark : D.Option[Int], ordinal : Int) : D.Option[Int] !{} =
    case mark
        D.None =>
            return D.Some(ordinal)
        D.Some(through) =>
            return D.Some(max(ordinal, through))

define start_motor(p : Z.Params, s : State, target : Int, multiplier : Real) : D.Option[Timer] !{} =
    let extra = select(target < s.viewed, p.regression_delay, 0.0)
    timer(target, s.time + p.labile_mean * multiplier + extra)

define recover[Letter : Nat](
    p : Z.Params, s : State, failed : Z.Word[Letter], ordinal : Int, draws : Noise,
) : State !{} =
    let target = select(draws.choice < failed.return_to_source || ordinal == 0, ordinal, ordinal - 1)
    let off <- idle()
    let lexical <- timer(target, s.time + p.attention_mean * draws.lexical)
    let labile <- start_motor(p, s, target, draws.motor)
    let mark <- repair_mark(s.repairing_through, ordinal)
    return ((((((s \ phase) \ lexical) \ labile) \ integration) \ repairing_through) ++ {phase = Attention, lexical = lexical, labile = labile, integration = off, repairing_through = mark})

define lexical_event[Count : Nat, Letter : Nat](
    p : Z.Params, words : (Z.Word[Letter])[Fin Count], s : State, draws : Noise,
) : State !{} =
    let entry <- due_word[Count, Letter](words, s.lexical)
    case entry
        D.Err(problem) =>
            refuse(s, problem)
        D.Ok(D.None) =>
            return s
        D.Ok(D.Some(named)) =>
            let word = named.word
            let ordinal = named.ordinal
            let upcoming = ordinal + 1
            let integrating <- running(s.integration)
            let predicted = select(integrating, 0.0, word.predictability)
            case s.phase
                Attention =>
                    let mean <- Z.familiarity_mean[Letter](p, word, s.seen, predicted)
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
                    let previous <- due_word[Count, Letter](words, s.integration)
                    case previous
                        D.Err(problem) =>
                            refuse(s, problem)
                        D.Ok(D.Some(failed)) =>
                            recover[Letter](p, s, failed.word, failed.ordinal, draws)
                        D.Ok(D.None) =>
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
    let entry <- due_word[Count, Letter](words, s.integration)
    case entry
        D.Err(problem) =>
            refuse(s, problem)
        D.Ok(D.None) =>
            return s
        D.Ok(D.Some(named)) =>
            let word = named.word
            let ordinal = named.ordinal
            let settled <- repaired(s.repairing_through, ordinal)
            if not settled && draws.failure < word.rapid_failure then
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
    let target <- due_word[Count, Letter](words, s.committed)
    case target
        D.Err(problem) =>
            refuse(s, problem)
        D.Ok(D.None) =>
            return s
        D.Ok(D.Some(named)) =>
            let word = named.word
            let off <- idle()
            let landing_point <- Z.landing(p, s.gaze, word.center, max(1.0, s.time - s.onset), draws.landing)
            let launched <- ended(s)
            return (((launched \ committed) \ flight) ++ {committed = off, flight = {active = true, destination = landing_point, deadline = s.time + p.flight_time}})

define landing_event[Count : Nat, Letter : Nat](p : Z.Params, words : (Z.Word[Letter])[Fin Count], s : State, draws : Noise) : State !{} =
    let never <- M.inf()
    let gaze = s.flight.destination
    let viewed <- Z.nearest[Count, Letter](words, gaze)
    let arrival : Sight = {gaze = gaze, arrival = s.time + p.visual_delay}
    let sights <- D.append(s.sights, D.Cons(arrival, D.Nil))
    let now = ((((((s \ gaze) \ viewed) \ onset) \ flight) \ sights) ++ {gaze = gaze, viewed = viewed, onset = s.time, flight = {active = false, destination = gaze, deadline = never}, sights = sights})
    let word = words[viewed]
    let chance = min(1.0, abs(word.center - gaze) * p.refixation_slope)
    if draws.choice < chance then
        let labile <- start_motor(p, now, viewed, draws.motor)
        return ((now \ labile) ++ {labile = labile})
    else
        return now

define next_sight(s : State) : Real !{} =
    case s.sights
        D.Cons(head, rest) =>
            return head.arrival
        D.Nil =>
            let infinity <- M.inf()
            return infinity

define sight_event(s : State) : State !{} =
    case s.sights
        D.Cons(head, rest) =>
            return (((s \ time) \ seen) \ sights) ++ {time = head.arrival, seen = head.gaze, sights = rest}
        D.Nil =>
            return s

#! The next event, or the state with `emitted` reset and nothing else
#! changed once an event has been refused. A timer that is not running ends
#! no event: the earliest deadline is that of a running timer unless none
#! runs, and then the launch, whose timer is not running, changes only the
#! time.
export define next_event[Count : Nat, Letter : Nat](p : Z.Params, words : (Z.Word[Letter])[Fin Count], state : State, draws : Noise) : State !{} =
    let s = (state \ emitted) ++ {emitted = false}
    case s.refused
        D.Some(_) =>
            return s
        D.None =>
            step_event[Count, Letter](p, words, s, draws)

define step_event[Count : Nat, Letter : Nat](p : Z.Params, words : (Z.Word[Letter])[Fin Count], s : State, draws : Noise) : State !{} =
    let integration <- due(s.integration)
    let lexical <- due(s.lexical)
    let launch <- due(s.committed)
    let landing_time = s.flight.deadline
    let programmed <- due(s.labile)
    let labile = max(programmed, s.time)
    let committing <- running(s.committed)
    let motor_free = not committing && not s.flight.active
    let sight <- next_sight(s)
    let infinity <- M.inf()
    let deadlines = [launch, landing_time, sight, select(motor_free, labile, infinity), integration, lexical]
    let events = [Launch, Land, Arrive, Commit, Integrate, Lexical]
    case events[argmin(deadlines)]
        Launch =>
            launch_event[Count, Letter](p, words, ((s \ time) ++ {time = launch}), draws)
        Land =>
            landing_event[Count, Letter](p, words, ((s \ time) ++ {time = landing_time}), draws)
        Arrive =>
            sight_event(s)
        Commit =>
            case s.labile
                D.Some(planned) =>
                    let off <- idle()
                    let committed <- timer(planned.word, labile + p.committed_mean * draws.motor)
                    return ((((s \ time) \ labile) \ committed) ++ {time = labile, labile = off, committed = committed})
                D.None =>
                    return (s \ time) ++ {time = labile}
        Integrate =>
            integration_event[Count, Letter](p, words, ((s \ time) ++ {time = integration}), draws)
        Lexical =>
            lexical_event[Count, Letter](p, words, ((s \ time) ++ {time = lexical}), draws)
```

## Examples

The tests below replace the random draws with the packet `unit_draws` of [the fixtures](ez_reader_fixtures.qvr.md), in which every gamma multiplier is one, both uniform numbers are $0.5$, and the landing error is zero, or with a copy of it in which one number differs. Each test starts from a state constructed by hand and applies at most three events to words with $\log f = 0$ at the default parameters. The expected times follow by hand from the default means of [E-Z Reader](ez_reader.qvr.md#inputs).

The first test gives the first word a failure probability of one. When its integration ends at 197.5 ms during $M_1$ of the program for the second word, the program is replaced by one for the first word that ends 125 ms later, without the delay, since the eyes are still on that word. When instead the integration ends at 290 ms and the program has been in $M_2$ since 273 ms, the nonlabile program keeps its target and its deadline of 298 ms, and a new labile program for the first word starts beside it.

The second test gives the second of three words a predictability of one. Its $L_1$ then takes no time, and the end of $L_1$ replaces the program for the second word with a program for the third. If the first word is still being integrated when $L_1$ begins, the word is not guessed, and the test checks that $L_1$ then ends at $222.5 + 98 \cdot 1.15^7$ ms to within $10^{-9}$.

The third test places the eyes on the second word, which completes $L_2$ at 230 ms while the first word is still being integrated. Attention returns to the first word, the integration timer becomes idle, and the program for the regression ends at $230 + 125 + 30 = 385$ ms.

The fourth test lands the eyes on the second word, seven characters away, at 300 ms, so that the input of the new fixation reaches the brain at 350 ms. An $L_1$ that begins at 320 ms still measures $\bar d$ from the old gaze, and it ends at $320 + 98 \cdot 1.15^7$ ms. An $L_1$ that begins at 360 ms measures it from the new gaze, and it ends 98 ms later at 458 ms.

The fifth test sets the integration multiplier of the packet to 3. When $L_2$ of the first word ends at 172.5 ms, the integration of that word is due $3 \cdot 25$ ms later, at 247.5 ms, whereas the shift of attention to the second word, which takes the lexical multiplier of one, is due 50 ms later, at 222.5 ms.

The sixth and seventh tests concern the failure of integration. In the sixth, the integration of the first word, which fails with probability one, ends at 150 ms. If `repairing_through` is `D.None`, the failure returns attention to the first word and marks that word, and if the word is already marked, the integration succeeds and the lexical timer of the second word keeps its deadline of 400 ms.

The seventh test fails the integration of each of two words with `return_to_source` at one and at zero, against the uniform number $0.5$. The second word returns attention to itself in the first case and to the first word in the second, and the first word returns attention to itself in both.

The eighth and ninth tests concern a saccade in flight. In the eighth, $M_1$ of a program for the second word is due at 250 ms, during a flight that lands on the center of that word at 280 ms. The program enters $M_2$ at 280 ms and not at its past deadline, and so $M_2$ ends 25 ms later at 305 ms.

The ninth test ends the integration of the last of two words at 200 ms. With a saccade in flight, the run is finished and no fixation is ended, and with the eyes at rest on the first word since time zero, the event ends that fixation at a duration of 200 ms.

The tenth test checks the refusal on a line of two words. It brings due, at 1 ms, a lexical timer for position 2, an integration timer for position $-1$, and a `committed` timer for position 5, each in its own state. Each event returns a state at 1 ms whose `refused` holds `UnnamedWord` with that position, and a further event leaves the first of these states refused at the same time.

The eleventh test lands a saccade at 300 ms, four characters from the center of the second word, where the probability of a refixation is $0.05 \cdot 4 = 0.2$. A uniform number of $0.199$ starts a program for the second word whose $M_1$ ends 125 ms later at 425 ms, and a uniform number of $0.201$ starts none. `checks/test_reference_values.py` recomputes the probability and confirms that a doubled or a halved slope would put it outside the interval between the two numbers.

```qvr
#! Whether a timer is running for `word`, due at `deadline`.
define holds(clock : D.Option[Timer], word : Int, deadline : Real) : Bool !{} =
    case clock
        D.Some(clocked) =>
            return clocked.word == word && clocked.deadline == deadline
        D.None =>
            return false

define names(clock : D.Option[Timer], word : Int) : Bool !{} =
    case clock
        D.Some(clocked) =>
            return clocked.word == word
        D.None =>
            return false

define failure_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 1.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- F.unit_draws()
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
    let early_labile <- holds(early.labile, 0, 322.5)
    let early_lexical <- names(early.lexical, 0)
    let early_committed <- running(early.committed)
    let late_labile <- names(late.labile, 0)
    let late_committed <- holds(late.committed, 1, 298.0)
    let late_attended <- names(late.lexical, 0)
    return early.time == 197.5 && early_labile && early_lexical && not early_committed && late.time == 290.0 && late_labile && late_committed && late_attended

define skip_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 1.0, 0.0)
    let third <- F.fixture_word(14.0, 0.0, 0.0)
    let words = [first, second, third]
    let draws <- F.unit_draws()
    let s <- initial(p, 0.0, 0)
    let lexical <- timer(1, 222.5)
    let labile <- timer(1, 273.0)
    let arriving = (((s \ time) \ lexical) \ labile) ++ {time = 197.5, lexical = lexical, labile = labile}
    let guessed <- next_event[3, 1](p, words, arriving, draws)
    let skipped <- next_event[3, 1](p, words, guessed, draws)
    let integration <- timer(0, 240.0)
    let blocked = (arriving \ integration) ++ {integration = integration}
    let unguessed <- next_event[3, 1](p, words, blocked, draws)
    let guessed_lexical <- due(guessed.lexical)
    let skipped_labile <- names(skipped.labile, 2)
    let unguessed_lexical <- due(unguessed.lexical)
    return guessed_lexical == 222.5 && skipped_labile && skipped.time == 222.5 && unguessed_lexical > 240.0 && abs(unguessed_lexical - (222.5 + 98.0 * pow(1.15, 7.0))) < 1e-9

define stalled_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- F.unit_draws()
    let s <- initial(p, 7.0, 1)
    let lexical <- timer(1, 230.0)
    let integration <- timer(0, 240.0)
    let waiting = (((s \ phase) \ lexical) \ integration) ++ {phase = Access, lexical = lexical, integration = integration}
    let regressed <- next_event[2, 1](p, words, waiting, draws)
    let lexical_word <- names(regressed.lexical, 0)
    let integrating <- running(regressed.integration)
    let labile_due <- due(regressed.labile)
    return regressed.time == 230.0 && lexical_word && not integrating && labile_due == 385.0

test "integration failure cancels a labile command and preserves a committed command" [numbers=float64] =
    expect failure_fixture()

test "integration gates the prediction that permits a labile skip" [numbers=float64] =
    expect skip_fixture()

test "a successor identified before integration initiates a regression" [numbers=float64] =
    expect stalled_fixture()

define delayed_sight_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- F.unit_draws()
    let s <- initial(p, 0.0, 0)
    let flight : Flight = {active = true, destination = 7.0, deadline = 300.0}
    let soon <- timer(1, 320.0)
    let later <- timer(1, 360.0)
    let early = (((s \ time) \ lexical) \ flight) ++ {time = 280.0, lexical = soon, flight = flight}
    let late = (((s \ time) \ lexical) \ flight) ++ {time = 280.0, lexical = later, flight = flight}
    let landed_early <- next_event[2, 1](p, words, early, draws)
    let started_early <- next_event[2, 1](p, words, landed_early, draws)
    let landed_late <- next_event[2, 1](p, words, late, draws)
    let seen_late <- next_event[2, 1](p, words, landed_late, draws)
    let started_late <- next_event[2, 1](p, words, seen_late, draws)
    let early_due <- due(started_early.lexical)
    let late_due <- due(started_late.lexical)
    let before = landed_early.time == 300.0 && landed_early.gaze == 7.0 && landed_early.seen == 0.0 && started_early.time == 320.0 && abs(early_due - (320.0 + 98.0 * pow(1.15, 7.0))) < 1e-9
    let after = seen_late.time == 350.0 && seen_late.seen == 7.0 && started_late.time == 360.0 && late_due == 458.0
    return before && after

test "the distance for the familiarity check is measured from the gaze that has reached the brain" [numbers=float64] =
    expect delayed_sight_fixture()

#! L2 of the first word ends at 172.5 ms under a packet whose integration
#! multiplier is 3 and whose lexical multiplier is 1, so the integration of
#! the first word is due 3 times 25 ms later, at 247.5 ms, and L1 of the
#! second word 50 ms later, at 222.5 ms.
define integration_noise_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- F.unit_draws()
    let slow = (draws \ integration) ++ {integration = 3.0}
    let s <- initial(p, 0.0, 0)
    let access <- timer(0, 172.5)
    let pending = (((s \ time) \ phase) \ lexical) ++ {time = 150.0, phase = Access, lexical = access}
    let next <- next_event[2, 1](p, words, pending, slow)
    let integrating <- holds(next.integration, 0, 247.5)
    let attending <- holds(next.lexical, 1, 222.5)
    return next.time == 172.5 && integrating && attending

test "the integration of a word is timed by its own noise multiplier" [numbers=float64] =
    expect integration_noise_fixture()

#! The first word fails integration at 150 ms with certainty. A first
#! failure sends attention back to it and marks it repaired; once it is
#! marked, the same integration succeeds, and attention stays on the second
#! word, whose lexical timer is due at 400 ms.
define repaired_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 1.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- F.unit_draws()
    let s <- initial(p, 0.0, 0)
    let integration <- timer(0, 150.0)
    let lexical <- timer(1, 400.0)
    let pending = ((((s \ time) \ phase) \ integration) \ lexical) ++ {time = 100.0, phase = Familiarity, integration = integration, lexical = lexical}
    let marked = (pending \ repairing_through) ++ {repairing_through = D.Some(0)}
    let fresh <- next_event[2, 1](p, words, pending, draws)
    let again <- next_event[2, 1](p, words, marked, draws)
    let fresh_running <- running(fresh.integration)
    let fresh_back <- names(fresh.lexical, 0)
    let fresh_mark <- repaired(fresh.repairing_through, 0)
    let again_running <- running(again.integration)
    let again_kept <- holds(again.lexical, 1, 400.0)
    return fresh.time == 150.0 && not fresh_running && fresh_back && fresh_mark && again.time == 150.0 && not again_running && again_kept

test "a word whose integration has failed once does not fail again" [numbers=float64] =
    expect repaired_fixture()

#! The lexical timer after word `ordinal` of two fails integration, with the
#! packet's uniform draw 0.5 against a probability `source` of returning to
#! the failed word.
define return_word(ordinal : Int, source : Real) : D.Option[Timer] !{} =
    let p <- Z.default_params()
    let first : Z.Word[1] = {center = 0.0, letters = [0.0], present = [true], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 1.0, return_to_source = source}
    let second : Z.Word[1] = {center = 7.0, letters = [7.0], present = [true], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 1.0, return_to_source = source}
    let words = [first, second]
    let draws <- F.unit_draws()
    let s <- initial(p, 0.0, 0)
    let integration <- timer(ordinal, 150.0)
    let lexical <- timer(1, 400.0)
    let failing = (((s \ time) \ integration) \ lexical) ++ {time = 100.0, integration = integration, lexical = lexical}
    let failed <- next_event[2, 1](p, words, failing, draws)
    return failed.lexical

#! A failure returns to the failed word when the draw falls below `source`
#! and to the word before it otherwise, except that a failure on the first
#! word always returns to the first word.
define return_fixture() : Bool !{} =
    let first_stays <- return_word(0, 1.0)
    let first_returns <- return_word(0, 0.0)
    let second_stays <- return_word(1, 1.0)
    let second_returns <- return_word(1, 0.0)
    let a <- names(first_stays, 0)
    let b <- names(first_returns, 0)
    let c <- names(second_stays, 1)
    let d <- names(second_returns, 0)
    return a && b && c && d

test "a failed word sends attention back to itself or its predecessor, and the first word to itself" [numbers=float64] =
    expect return_fixture()

#! The labile stage of a program for the second word came due at 250 ms
#! while a saccade was in flight, which blocks it. The saccade lands on the
#! center of the second word at 280 ms, so that no refixation is
#! programmed, and the labile stage then commits at 280 ms, not at its
#! past deadline: M2 runs 25 ms from 280 ms, to 305 ms.
define overdue_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- F.unit_draws()
    let s <- initial(p, 0.0, 0)
    let flight : Flight = {active = true, destination = 7.0, deadline = 280.0}
    let labile <- timer(1, 250.0)
    let lexical <- timer(1, 400.0)
    let flying = ((((s \ time) \ flight) \ labile) \ lexical) ++ {time = 240.0, flight = flight, labile = labile, lexical = lexical}
    let landed <- next_event[2, 1](p, words, flying, draws)
    let committed <- next_event[2, 1](p, words, landed, draws)
    let still_labile <- names(landed.labile, 1)
    let commits <- holds(committed.committed, 1, 305.0)
    let cleared <- running(committed.labile)
    return landed.time == 280.0 && still_labile && committed.time == 280.0 && commits && not cleared

test "a labile stage that came due during a flight commits when the eyes land" [numbers=float64] =
    expect overdue_fixture()

#! The integration of the last of two words ends at 200 ms. With a saccade
#! in flight, the fixation it was launched from has already been recorded,
#! so the run is finished and no fixation is emitted; with the eyes at
#! rest on the first word since 0 ms, the run ends by emitting that
#! fixation, 200 ms long.
define last_integration(active : Bool) : State !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- F.unit_draws()
    let s <- initial(p, 0.0, 0)
    let never <- M.inf()
    let flight : Flight = {active = active, destination = 7.0, deadline = select(active, 250.0, never)}
    let integration <- timer(1, 200.0)
    let off <- idle()
    let pending = ((((s \ time) \ flight) \ integration) \ lexical) ++ {time = 180.0, flight = flight, integration = integration, lexical = off}
    next_event[2, 1](p, words, pending, draws)

define flight_end_fixture() : Bool !{} =
    let flying <- last_integration(true)
    let resting <- last_integration(false)
    return flying.time == 200.0 && flying.finished && not flying.emitted && resting.time == 200.0 && resting.finished && resting.emitted && resting.last.word == 0 && resting.last.duration == 200.0

test "a run finished during a flight emits no fixation, and one finished at rest emits the current fixation" [numbers=float64] =
    expect flight_end_fixture()

#! Whether `s` records the refusal of a timer that names position `word`.
define unnamed_at(s : State, word : Int) : Bool !{} =
    case s.refused
        D.Some(UnnamedWord(k)) =>
            return k == word
        _ =>
            return false

#! A timer that names no word of a two-word line comes due at 1 ms: a
#! lexical timer for position 2, an integration timer for position -1 and
#! a committed program for position 5. Each event is refused with that
#! position, and the next event leaves the refused state unchanged.
define unnamed_fixture() : Bool !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- F.unit_draws()
    let s <- initial(p, 0.0, 0)
    let lexical <- timer(2, 1.0)
    let integration <- timer(-1, 1.0)
    let committed <- timer(5, 1.0)
    let reading <- next_event[2, 1](p, words, (s \ lexical) ++ {lexical = lexical}, draws)
    let integrating <- next_event[2, 1](p, words, (s \ integration) ++ {integration = integration}, draws)
    let launching <- next_event[2, 1](p, words, (s \ committed) ++ {committed = committed}, draws)
    let held <- next_event[2, 1](p, words, reading, draws)
    let a <- unnamed_at(reading, 2)
    let b <- unnamed_at(integrating, -1)
    let c <- unnamed_at(launching, 5)
    let d <- unnamed_at(held, 2)
    return a && b && c && d && held.time == reading.time && reading.time == 1.0

test "a timer that names no word is refused, and the refusal holds" [numbers=float64] =
    expect unnamed_fixture()

#! A saccade lands at 11.0, four characters from the center of the second
#! word, the nearest, at 300 ms. The chance of a refixation is then
#! 0.05 * 4 = 0.2, so that a uniform draw of 0.199 programs one, a labile
#! stage for the second word due 125 ms later at 425 ms, and a draw of
#! 0.201 does not.
define landing_with(choice : Real) : State !{} =
    let p <- Z.default_params()
    let first <- F.fixture_word(0.0, 0.0, 0.0)
    let second <- F.fixture_word(7.0, 0.0, 0.0)
    let words = [first, second]
    let draws <- F.unit_draws()
    let drawn = (draws \ choice) ++ {choice = choice}
    let s <- initial(p, 0.0, 0)
    let flight : Flight = {active = true, destination = 11.0, deadline = 300.0}
    let lexical <- timer(1, 400.0)
    let flying = (((s \ time) \ flight) \ lexical) ++ {time = 280.0, flight = flight, lexical = lexical}
    next_event[2, 1](p, words, flying, drawn)

define refixation_fixture() : Bool !{} =
    let below <- landing_with(0.199)
    let above <- landing_with(0.201)
    let refixates <- holds(below.labile, 1, 425.0)
    let stays <- running(above.labile)
    return below.time == 300.0 && below.viewed == 1 && refixates && above.time == 300.0 && not stays

test "a landing four characters from the center refixates with probability 0.2" [numbers=float64] =
    expect refixation_fixture()
```

## References

- Reichle, E. D., Warren, T., & McConnell, K. (2009). Using E-Z Reader to model the effects of higher level language processing on eye movements during reading. *Psychonomic Bulletin & Review*, 16(1), 1–21. [doi:10.3758/PBR.16.1.1](https://doi.org/10.3758/PBR.16.1.1)
