---
title: "The SWIFT likelihood of a history"
description: "Computes the likelihood of a SWIFT history in which every transition is observed, with the unobserved targets of the saccades summed out by a chain over the saccades."
---

A history of SWIFT in which every transition is observed still leaves unobserved the word at which each saccade was aimed, and so its likelihood sums over the targets of its saccades. The sum is not a product of one sum for each saccade, because the target decides whether a landing resets the timer, and a reset changes the probability of later transitions. This example computes the likelihood with a chain over the saccades.

We follow the formulation of SWIFT by [Seelig et al. (2020, §2)](https://doi.org/10.1016/j.jmp.2019.102313), in which the state is a vector of counters: one each for the timer, the labile and nonlabile stages of saccade programming and the execution of the saccade, and one for the processing of each word. A history consists of the transitions of the counters, each with the time since the one before it, a final interval without a transition, and the landing position of each saccade. The section, equation and table numbers that we cite are those of the preprint of that paper ([arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)).

We first state how a landing changes the counters, then the sum over the targets, and then the programs that compute it. The parameters, the line of text, the counters, their rates and the score of a segment of transitions are those of [The SWIFT counters](swift_counters.qvr.md), and [The SWIFT model](swift.qvr.md) checks the package functions on which they depend. The likelihood is tested in [SWIFT histories with enumerated likelihoods](swift_histories.qvr.md).

The imports bring in the declarations of the counters, the activation ceilings of [`reading.activation`](../activation.qvr.md), the landing law of [`reading.targeting`](../targeting.qvr.md), and the modules of `std` that provide options and results, infinities and the test of finiteness, and the `weigh` handler.

```qvr
import reading.activation as A
import reading.examples.swift_counters (Counters, Line, Run, SwiftParams, Transition, nearest_word, segment_run)
import reading.targeting as T
import std.data as D
import std.math as M
import std.weights as weights
```

## Refixations and mislocated fixations

A landing on the word that was fixated before the saccade is a refixation. A landing on a word other than the selected target is a mislocated fixation, in the definition of [Seelig et al. (2020, §3.1)](https://doi.org/10.1016/j.jmp.2019.102313). Section 2.5 of the same paper describes a mislocated fixation in the same way, as a landing on a neighboring word, and it also gives a probability of a misplaced fixation as a function of the distance from the word center and the length of the word. We do not use that probability.

Either kind of landing resets the timer and starts a labile stage at once ([Seelig et al., 2020, §3.2, case 3](https://doi.org/10.1016/j.jmp.2019.102313)). The mean duration of that stage is multiplied by $f^r = 1/R$ after a refixation and by $f^m = 1/M$ after a mislocated fixation ([Seelig et al., 2020, §3.2, Eq. 25](https://doi.org/10.1016/j.jmp.2019.102313)), so that its rate is that of an ordinary labile stage times $R$ or $M$. A labile stage that the timer starts has the factor one. [Seelig et al. (2020, §2.5)](https://doi.org/10.1016/j.jmp.2019.102313) take $0 < R \leq 1$ and describe the labile stage as reduced by the factor $R$, though multiplying its mean by $1/R$ lengthens it for $R < 1$, and their Table 2 lists $M = 1.5$ against the range $0 < M \leq 1$ that §2.5 states. We follow §3.2 as written, and the example requires only that $R$ and $M$ be positive.

For a fixation that is both a refixation and mislocated, the source writes $f^{r,m}$ without saying which factor applies. We apply $f^r$, which is our choice: the source lists refixations first where it treats the two together, but it excludes neither the other factor nor their product.

A landing that is neither a refixation nor mislocated leaves the timer and a running labile stage at their steps. After any landing, no nonlabile stage and no saccade is running.

## The sum over targets

The target of a saccade enters the likelihood in two places. The landing position is distributed by the landing law of the target, and the target decides whether the landing is mislocated and thus whether it resets the timer. Since a reset changes which later step of the timer is its last, the target of one saccade changes the probability of transitions that follow later saccades, and the sum over the targets does not separate into one sum for each saccade.

We compute the sum with a chain over the saccades, whose state at a landing is the step of the timer, whether a labile stage is running, and the target of the saccade that landed. With `Timer` timer steps and `Word` words there are `2 Timer Word` states, and the types state this number as the extent `nat_mul(2, nat_mul(Timer, Word))`. A `Hidden` record is a state decoded from its index.

The landings divide the transitions into segments, of which the last ends with the final interval. The probability of a segment depends on the counters at its start, and so `chain` runs each segment from every start that the states allow. There is one start for each timer step without a running labile stage, one for each timer step with one, and one for the counters that a reset leaves, which makes `2 Timer + 1` runs for each segment. Each run is a `Run` of [`segment_run`](swift_counters.qvr.md#the-score-of-a-segment), whose score is the weight of the `jump_path` program of [`reading.jumps`](../jumps.qvr.md#a-path) on the transitions of the segment at the rates of `counter_rates`.

A state does not record the step of a running labile stage. `landing_labile` reads the labile stage at a landing, for each timer step, from the first of the segment's runs of positive probability that ends at that timer step, where the runs are taken in the order just given. The result is the step of the labile stage with which that run ends, or `D.None` if the run ends with no labile stage running. If no run of positive probability ends at the timer step, the result is also `D.None`, and the chain gives probability zero to the state with that timer step and a running labile stage.

This rule assumes that the runs of positive probability that end at one timer step agree on the labile stage. The argument is that every such run starts at the same timer step. If the timer ends within the segment, its last end restarts the labile stage at step 0 in each run, and the labile transitions since then move it alike. If the timer does not end within the segment, a run of positive probability ends its labile stage before the saccade, and no labile stage runs at the landing.

`landing_labile` does not check this assumption when it runs. A test in [SWIFT histories with enumerated likelihoods](swift_histories.qvr.md#the-assumption-that-the-runs-agree) states it for one model size, with two timer steps and two labile steps, over every segment of one to five timer, labile, and nonlabile transitions. The likelihoods of the twelve histories of that page also agree with enumerations that carry every counter along every sequence of targets.

## The programs and the score

`chain[Word, Letter, Step, Saccade, Timer]` returns the tables of the chain as a `Chain` record. For each saccade and each previous state it holds the score of the segment that the saccade ends, the launch site of the saccade, and the log probability of each next state. The segment is run from the reset counters if the landing before it was a refixation or missed the target of the previous state, and from the carried timer step and labile stage otherwise. The log probability of a next state is the log weight of its target at the selection, if its timer step and labile stage are those with which the run ends, and $-\infty$ otherwise.

`chain` is built from four exported functions, which the tests of the labile stage also call. `landing_flags` marks the transitions that end a saccade, `first_starts` gives the starts of the first segment, `segment_runs` runs a segment from each of its starts, and `next_starts` gives the starts of the segment after a landing.

`saccade_step` is the cell of the chain. It scores the segment, sums out the next state, and observes the landing position from `T.Swift.law` for the target of that state. At the last saccade it also scores the transitions after the landing and the final interval, from the next state. The landing is observed in the cell, and not through `T.Landings` of [`reading.targeting`](../targeting.qvr.md), because `Landings` sums the target out of each saccade separately, while here the target is part of the state.

`swift_likelihood[Word, Letter, Step, Saccade, Timer]` builds the chain and runs it over the saccades with the program `saccades`. Both programs always return the integer 0, which carries no information, and the meaning of `swift_likelihood` is the weight that it puts on the history, that is, the likelihood. For a history without a saccade the chain has no step, and `swift_likelihood` scores the transitions and the final interval directly.

`history_score` validates its arguments and returns the weight of `swift_likelihood`, which it reads with the `weigh` handler of `std.weights`. Its result is a `D.Result[HistoryProblem, Real]`, and its effect row is empty. It returns `D.Err(InvalidParameters)` unless the timer, the three stages and the activation each have at least one step, the four mean durations are positive, the intercept, the span, $R$ and $M$ are positive, the inhibition, the length exponent and the target power are nonnegative, the spread of the landing law has a positive intercept and a nonnegative slope, and every real parameter is finite.

It then returns `D.Err(InvalidHistory)` in four cases: the extent `Timer` differs from the value `p.timer_steps`, a transition names no counter, the transitions do not end exactly `Saccade` saccades, or a wait, a landing position or the gaze is not finite or a wait is negative, where the waits include the final one. A history in which a paused labile stage ends is valid and impossible, and its score is `D.Ok` of $-\infty$. `swift_likelihood` and `chain` validate nothing.

The numbers of counters and of states are stated in the types, and neither is checked when the score runs. The type checker establishes that the chain has `nat_mul(2, nat_mul(Timer, Word))` states, and it refuses a caller that takes the result of `chain` at any other number. `checks/test_static_extents.py` shows this for two words and one timer step, where a caller at four states checks and callers at six and two states are refused. Only the comparison of `Timer` with `p.timer_steps`, which relates an extent to a value, is made at run time.

The block below defines the counters at the start of a history and after a landing, the families `Starts`, `Runs`, `Stage`, `Rows` and `Chain`, the record `Hidden`, `landing_labile`, the four functions from which `chain` is built, `chain` itself, the programs `saccade_step`, `saccades` and `swift_likelihood`, the family `HistoryProblem`, and `history_score`.

```qvr
#! The counters before any transition: the timer at zero, no stage running,
#! every word unprocessed, and the eyes on the word nearest the gaze.
define initial_counters[Word : Nat, Letter : Nat, Event : Nat](line : Line[Word, Letter], gaze : Real) : Counters[Word, Event] !{} =
    let fixated <- nearest_word[Word](line.centers, gaze)
    let off : D.Option[Int] = D.None
    return {timer = 0, labile = off, nonlabile = off, execution = off, words = for i : Fin Word. 0, falling = for i : Fin Word. false, done = for i : Fin Word. false, gaze = gaze, fixated = fixated, labile_factor = 1.0, launch = gaze, aim = for i : Fin Word. 0.0, applied = for k : Fin Event. 0.0}

#! The counters at the start of a fixation, before any reset: the eyes
#! moved to the landing position and the word nearest it.
define landed_counters[Word : Nat, Event : Nat](centers : Real[Fin Word], s : Counters[Word, Event], landing : Real) : Counters[Word, Event] !{} =
    let fixated <- nearest_word[Word](centers, landing)
    return ((s \ gaze) \ fixated) ++ {gaze = landing, fixated = fixated}

#! A fixation's starting counters when its landing resets nothing: the
#! timer at `timer`, the labile stage at the step `labile` holds or not
#! running if it holds none, and no nonlabile stage or saccade running.
define carried[Word : Nat, Event : Nat](s : Counters[Word, Event], timer : Int, labile : D.Option[Int]) : Counters[Word, Event] !{} =
    let off : D.Option[Int] = D.None
    let stripped = ((((s \ timer) \ labile) \ labile_factor) \ nonlabile) \ execution
    return stripped ++ {timer = timer, labile = labile, labile_factor = 1.0, nonlabile = off, execution = off}

#! A fixation's starting counters when its landing resets the timer and
#! starts a labile stage of factor `stretch` at once (Section 3.2, case 3).
define restarted[Word : Nat, Event : Nat](s : Counters[Word, Event], stretch : Real) : Counters[Word, Event] !{} =
    let off : D.Option[Int] = D.None
    let fresh : D.Option[Int] = D.Some(0)
    return (((((s \ timer) \ labile) \ labile_factor) \ nonlabile) \ execution) ++ {timer = 0, labile = fresh, labile_factor = stretch, nonlabile = off, execution = off}

#! The starting counters of a segment, one for each value of what the
#! targets so far leave open at its start: for each timer step, the counters
#! with no labile stage running (`idle`) or with the labile stage running
#! that the timer started at that step (`running`), and the counters reset
#! by the landing (`restart`). `landed` says whether a landing starts the
#! segment, `word` is the word it landed on and `refixation` whether that
#! word was fixated before.
export family Starts[Word : Nat, Event : Nat, Timer : Nat] : Type = {idle : (Counters[Word, Event])[Fin Timer], running : (Counters[Word, Event])[Fin Timer], restart : Counters[Word, Event], landed : Bool, word : Int, refixation : Bool}

#! The runs of a segment from each of its starts.
export family Runs[Word : Nat, Event : Nat, Timer : Nat] : Type = {idle : (Run[Word, Event])[Fin Timer], running : (Run[Word, Event])[Fin Timer], restart : Run[Word, Event]}

#! The starts of the first segment: the counters before any transition,
#! which no landing precedes.
export define first_starts[Word : Nat, Letter : Nat, Event : Nat, Timer : Nat](line : Line[Word, Letter], gaze : Real) : Starts[Word, Event, Timer] !{} =
    let start <- initial_counters[Word, Letter, Event](line, gaze)
    return {idle = for c : Fin Timer. start, running = for c : Fin Timer. start, restart = start, landed = false, word = start.fixated, refixation = false}

#! The runs of a segment from each of its starts.
export define segment_runs[Word : Nat, Letter : Nat, Event : Nat, Step : Nat, Timer : Nat](
    p : SwiftParams, line : Line[Word, Letter], ceilings : Real[Fin Word], starts : Starts[Word, Event, Timer],
    transitions : Transition[Fin Step], first : Int, last : Int, final_wait : Real,
) : Runs[Word, Event, Timer] !{} =
    let idle <- traverse(for c : Fin Timer. int(c), c -> segment_run(p, line, ceilings, starts.idle[c], transitions, first, last, final_wait))
    let running <- traverse(for c : Fin Timer. int(c), c -> segment_run(p, line, ceilings, starts.running[c], transitions, first, last, final_wait))
    let restart <- segment_run[Word, Letter, Event, Step](p, line, ceilings, starts.restart, transitions, first, last, final_wait)
    return {idle = idle, running = running, restart = restart}

#! The labile stage that the run at position `k` of the `2 Timer + 1`
#! layout of `landing_labile` ends with, if `found`, and `D.None` otherwise.
define labile_at[Word : Nat, Event : Nat, Timer : Nat](runs : Runs[Word, Event, Timer], found : Bool, k : Int) : D.Option[Int] !{} =
    let width = length(runs.idle)
    let group = k / width
    let column = k - group * width
    if found then
        if group == 0 then
            return runs.idle[column].last.labile
        else
            if group == 1 then
                return runs.running[column].last.labile
            else
                return runs.restart.last.labile
    else
        return D.None

#! The labile stage at a landing, for each timer step `c`: that of the
#! first of the segment's 2 Timer + 1 runs, laid out as the idle runs, the
#! running runs and the restart, that has positive probability and ends at
#! timer step `c`, and `D.None` if no such run exists. Every run ending at
#! `c` starts at the same timer step. If the timer ends in the segment, the
#! last end restarts the labile stage at step 0 in each of them, and the
#! labile transitions since move it alike. If it does not, a run of positive
#! probability ends its labile stage before the saccade, after which none
#! runs. The runs of positive probability that end at `c` thus agree on the
#! labile stage. With no such run, the chain's state with timer step `c` and
#! a labile stage has probability zero after the landing.
export define landing_labile[Word : Nat, Event : Nat, Timer : Nat](runs : Runs[Word, Event, Timer]) : (D.Option[Int])[Fin Timer] !{} =
    let infinity <- M.inf()
    let width = length(runs.idle)
    let idle_scores = map(runs.idle, r -> r.score)
    let idle_timers = map(runs.idle, r -> r.timer)
    let running_scores = map(runs.running, r -> r.score)
    let running_timers = map(runs.running, r -> r.timer)
    let group = for k : Fin nat_add(nat_mul(2, Timer), 1). int(k) / width
    let column = for k : Fin nat_add(nat_mul(2, Timer), 1). int(k) - (int(k) / width) * width
    let scores = for k : Fin nat_add(nat_mul(2, Timer), 1). select(group[k] == 0, idle_scores[column[k]], select(group[k] == 1, running_scores[column[k]], runs.restart.score))
    let timers = for k : Fin nat_add(nat_mul(2, Timer), 1). select(group[k] == 0, idle_timers[column[k]], select(group[k] == 1, running_timers[column[k]], runs.restart.timer))
    let live = scores > 0.0 - infinity
    let found = for c : Fin Timer. sum(real(live && timers == int(c))) > 0.0
    let first = for c : Fin Timer. int(argmax(real(live && timers == int(c))))
    traverse(for c : Fin Timer. int(c), c -> labile_at(runs, found[c], first[c]))

#! The starts of the segment after a landing at `landing`, from the runs of
#! the segment the landing ends. A landing on a word other than the target
#! is a mislocated fixation, and a landing on the word fixated before is a
#! refixation; either resets the timer and starts a labile stage at once,
#! with f^r = 1/R for a refixation and f^m = 1/M for a mislocated fixation
#! (Section 3.2, case 3, Eq. 25). For a fixation that is both, the source
#! gives f^{r,m} without saying which factor applies; we apply f^r, treating
#! refixation first, as Section 3.2 (case 3) and the caption of Figure 4(d)
#! list it. A landing that resets nothing carries the timer step and the
#! labile stage of the run it ends, as `landing_labile` reads it.
export define next_starts[Word : Nat, Event : Nat, Timer : Nat](
    p : SwiftParams, centers : Real[Fin Word], runs : Runs[Word, Event, Timer], landing : Real,
) : Starts[Word, Event, Timer] !{} =
    let previous = runs.restart.last
    let base <- landed_counters[Word, Event](centers, previous, landing)
    let refixation = base.fixated == previous.fixated
    let stretch = select(refixation, 1.0 / p.refixation, 1.0 / p.mislocation)
    let restart <- restarted[Word, Event](base, stretch)
    let steps <- landing_labile[Word, Event, Timer](runs)
    let none : D.Option[Int] = D.None
    let idle <- traverse(for c : Fin Timer. int(c), c -> carried(base, c, none))
    let running <- traverse(for c : Fin Timer. int(c), c -> carried(base, c, steps[c]))
    return {idle = idle, running = running, restart = restart, landed = true, word = base.fixated, refixation = refixation}

#! One saccade's segment: its runs and the starts of the segment after it.
export family Stage[Word : Nat, Event : Nat, Timer : Nat] : Type = {starts : Starts[Word, Event, Timer], runs : Runs[Word, Event, Timer], next : Starts[Word, Event, Timer]}

define stage[Word : Nat, Letter : Nat, Event : Nat, Step : Nat, Saccade : Nat, Timer : Nat](
    p : SwiftParams, line : Line[Word, Letter], ceilings : Real[Fin Word], transitions : Transition[Fin Step],
    ends : Int[Fin Saccade], landings : Real[Fin Saccade], previous : Stage[Word, Event, Timer], k : Int,
) : Stage[Word, Event, Timer] !{} =
    let starts = previous.next
    let first = select(k == 0, 0, ends[max(k - 1, 0)] + 1)
    let runs <- segment_runs[Word, Letter, Event, Step, Timer](p, line, ceilings, starts, transitions, first, ends[k], 0.0)
    let next <- next_starts[Word, Event, Timer](p, line.centers, runs, landings[k])
    return {starts = starts, runs = runs, next = next}

#! The state a chain step carries, decoded from its index: the timer step
#! and whether a labile stage runs at a landing, and the target of the
#! saccade that landed, as index (timer * 2 + labile) * Word + target.
export record Hidden {timer : Int, labile : Bool, target : Int}

define hidden(words : Int, z : Int) : Hidden !{} =
    let target = z - (z / words) * words
    let pair = z / words
    return {timer = pair / 2, labile = pair - (pair / 2) * 2 == 1, target = target}

#! The run of a segment from the start that a previous state `h` selects: the
#! restart if the landing before the segment is a refixation or missed the
#! target, and otherwise the carried timer step with or without its labile
#! stage.
define selected[Word : Nat, Event : Nat, Timer : Nat](starts : Starts[Word, Event, Timer], runs : Runs[Word, Event, Timer], h : Hidden) : Run[Word, Event] !{} =
    let reset = starts.landed && (starts.refixation || starts.word != h.target)
    if reset then
        return runs.restart
    else
        if h.labile then
            return runs.running[h.timer]
        else
            return runs.idle[h.timer]

#! One saccade's rows of the chain: for each previous state, the log
#! probability of the segment and the launch site of the saccade, and the
#! log probability of each next state: the log weight of its target if its
#! timer step and labile stage are those the segment ends with, and
#! negative infinity otherwise.
export family Rows[Word : Nat, State : Nat] : Type = {scores : Real[Fin State], launches : Real[Fin State], logits : Real[Fin State, Fin State]}

define rows[Word : Nat, Event : Nat, Timer : Nat, State : Nat](starts : Starts[Word, Event, Timer], runs : Runs[Word, Event, Timer], codes : Hidden[Fin State]) : Rows[Word, State] !{} =
    let chosen <- traverse(codes, h -> selected(starts, runs, h))
    let infinity <- M.inf()
    let timers = map(codes, h -> h.timer)
    let labiles = map(codes, h -> h.labile)
    let targets = map(codes, h -> h.target)
    let impossible = 0.0 - infinity
    let aims = map(chosen, r -> r.last.aim)
    let end_timers = map(chosen, r -> r.timer)
    let end_labiles <- traverse(chosen, r -> D.is_some(r.last.labile))
    let logits = for a : Fin State. for z : Fin State. select(timers[z] == end_timers[a] && labiles[z] == end_labiles[a], aims[a, targets[z]], impossible)
    return {scores = map(chosen, r -> r.score), launches = map(chosen, r -> r.last.launch), logits = logits}

#! The chain over the saccades of a history: each saccade's rows, the log
#! probability of the transitions after the last landing for each state at
#! that landing, placed at the last saccade, the center of each state's
#! target, and
#! the log probability of a history with no saccade, which the chain does
#! not reach.
export family Chain[Word : Nat, Saccade : Nat, State : Nat] : Type = {scores : Real[Fin Saccade, Fin State], launches : Real[Fin Saccade, Fin State], logits : Real[Fin Saccade, Fin State, Fin State], tails : Real[Fin Saccade, Fin State], centers : Real[Fin State], unlanded : Real}

#! The positions of the transitions that end a saccade: every
#! `execution_steps`-th transition of the saccade counter, the only times a
#! saccade can end.
export define landing_flags[Step : Nat](p : SwiftParams, transitions : Transition[Fin Step]) : Bool[Fin Step] !{} =
    let counts <- scan(transitions, 0, n -> t -> n + int(t.event == 3))
    let events = map(transitions, t -> t.event)
    return events == 3 && counts - (counts / p.execution_steps) * p.execution_steps == 0

#! The position after the last transition that ends a saccade, or 0 if
#! none does.
define after_last[Saccade : Nat](ends : Int[Fin Saccade]) : Int !{} =
    if length(ends) == 0 then
        return 0
    else
        return ends[length(ends) - 1] + 1

#! The starts after the last saccade, or the first starts if there is none.
define last_starts[Word : Nat, Event : Nat, Timer : Nat, Saccade : Nat](seed : Stage[Word, Event, Timer], stages : (Stage[Word, Event, Timer])[Fin Saccade]) : Starts[Word, Event, Timer] !{} =
    if length(stages) == 0 then
        return seed.next
    else
        return stages[length(stages) - 1].next

export define chain[Word : Nat, Letter : Nat, Step : Nat, Saccade : Nat, Timer : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade],
) : Chain[Word, Saccade, nat_mul(2, nat_mul(Timer, Word))] !{} =
    let ceilings <- A.activation_ceiling[Word](line.log_frequency, line.max_log_frequency, p.intercept, p.slope)
    let flags <- landing_flags[Step](p, transitions)
    let found = compact(flags, for i : Fin Step. int(i), capacity=Saccade)
    let ends = found.values
    let opening <- first_starts[Word, Letter, nat_add(Word, 4), Timer](line, gaze)
    let empty <- segment_runs[Word, Letter, nat_add(Word, 4), Step, Timer](p, line, ceilings, opening, transitions, 0, -1, 0.0)
    let seed : Stage[Word, nat_add(Word, 4), Timer] = {starts = opening, runs = empty, next = opening}
    let stages <- scan(for k : Fin Saccade. int(k), seed, s -> k -> stage(p, line, ceilings, transitions, ends, landings, s, k))
    let closing <- after_last[Saccade](ends)
    let tail_starts <- last_starts[Word, nat_add(Word, 4), Timer, Saccade](seed, stages)
    let tail <- segment_runs[Word, Letter, nat_add(Word, 4), Step, Timer](p, line, ceilings, tail_starts, transitions, closing, length(transitions) - 1, final_wait)
    let codes <- traverse(for z : Fin nat_mul(2, nat_mul(Timer, Word)). int(z), z -> hidden(length(line.centers), z))
    let per_saccade <- traverse(stages, s -> rows(s.starts, s.runs, codes))
    let tail_rows <- rows[Word, nat_add(Word, 4), Timer, nat_mul(2, nat_mul(Timer, Word))](tail_starts, tail, codes)
    let last = for k : Fin Saccade. int(k) == length(landings) - 1
    let zeros = for z : Fin nat_mul(2, nat_mul(Timer, Word)). 0.0
    return {scores = map(per_saccade, r -> r.scores), launches = map(per_saccade, r -> r.launches), logits = map(per_saccade, r -> r.logits), tails = for k : Fin Saccade. select(last[k], tail_rows.scores, zeros), centers = map(codes, h -> line.centers[h.target]), unlanded = select(length(landings) == 0, tail_rows.scores[0], 0.0)}

#! The one-point domain of the likelihood: what the program says of a
#! history is the weight it puts on it.
object History : FinSet 1

#! One saccade of the chain, at position `k`: the segment that ends the
#! saccade is scored from the previous state, the next state is drawn with
#! the target weights of that segment's selection and the timer step and
#! labile stage it ends with, the landing position is observed from the
#! landing law of the state's target, and, at the last saccade, the
#! transitions after the landing are scored from the next state. The target
#! is part of the chain's state, so the landing is observed here and not
#! through `T.Landings`, which sums the target out of each saccade alone.
program saccade_step[Saccade : Nat, State : Nat](k, z_prev) : Saccade * State -> State
    let row = logits[k, z_prev]
    let before = scores[k, z_prev]
    let launch = launches[k, z_prev]
    let tail_row = tails[k]
    marginalize z : State <- Categorical(logits=row)
        score segment = before
        observe landing <- T.Swift.law(laws[z], launch, centers[z], 0.0)
        score after = tail_row[z]
    return z

define saccade_chain = scan(saccade_step, init=start)

program saccades[Saccade : Nat, State : Nat](
    start : Real[Fin State], scores : Real[Fin Saccade, Fin State], launches : Real[Fin Saccade, Fin State], logits : Real[Fin Saccade, Fin State, Fin State],
    tails : Real[Fin Saccade, Fin State], centers : Real[Fin State], laws : (T.LinearLanding)[Fin State],
) : Saccade -> Int
    let path <- apply saccade_chain [scores, logits, launches, tails, centers, laws, start]
    let point = 0
    return point

#! The likelihood of a fully observed history of SWIFT's jump process, the
#! process of Seelig et al. (2020, Section 2.1, Eq. 8) simulated as in their
#! Section 2.6 (Eq. 18). The paper does not state this likelihood: its
#! Section 3 approximates the likelihood when the internal states are
#! unobserved. The transitions and the final interval are a path of the
#! counters' jump process, and each saccade's landing position is observed
#! from the landing law of its target. The targets are summed out saccade
#! by saccade: what a target decides beyond its landing is whether the
#! landing resets the timer, so the timer step and labile stage at each
#! landing, with the target, are the state of a chain over the saccades.
#! The program always returns 0: its value carries nothing, and its weight is the likelihood of the history.
export program swift_likelihood[Word : Nat, Letter : Nat, Step : Nat, Saccade : Nat, Timer : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade],
) : History -> Int
    let c <- chain[Word, Letter, Step, Saccade, Timer](p, line, gaze, transitions, final_wait, landings)
    let order = for k : Fin Saccade. k
    let start = for z : Fin nat_mul(2, nat_mul(Timer, Word)). select(int(z) == 0, 1.0, 0.0)
    let scores = c.scores
    let launches = c.launches
    let logits = c.logits
    let tails = c.tails
    let centers = c.centers
    let laws = for z : Fin nat_mul(2, nat_mul(Timer, Word)). p.landing
    let path <- saccades[Saccade, nat_mul(2, nat_mul(Timer, Word)), Saccade](order, start, scores, launches, logits, tails, centers, laws, landings)
    score unlanded = c.unlanded
    let point = 0
    return point

#! Why a history cannot be scored.
export family HistoryProblem : Type
    constructor InvalidParameters : HistoryProblem
    constructor InvalidHistory : HistoryProblem

#! Whether the parameters are in range: every stage and the activation
#! with at least one step and a positive mean, a positive intercept and
#! span, a nonnegative inhibition, length exponent and target power,
#! positive refixation and mislocation factors, and a landing spread that
#! is positive at every distance.
define valid_parameters(p : SwiftParams) : Bool !{} =
    let finite <- M.finite(p.timer_mean + p.inhibition + p.labile_mean + p.nonlabile_mean + p.execution_mean + p.intercept + p.slope + p.span + p.length_exponent + p.power + p.refixation + p.mislocation + p.landing.shift_intercept + p.landing.shift_slope + p.landing.spread_intercept + p.landing.spread_slope)
    let steps = p.timer_steps >= 1 && p.labile_steps >= 1 && p.nonlabile_steps >= 1 && p.execution_steps >= 1 && p.activation_steps >= 1
    let means = p.timer_mean > 0.0 && p.labile_mean > 0.0 && p.nonlabile_mean > 0.0 && p.execution_mean > 0.0
    return finite && steps && means && p.intercept > 0.0 && p.span > 0.0 && p.inhibition >= 0.0 && p.length_exponent >= 0.0 && p.power >= 0.0 && p.refixation > 0.0 && p.mislocation > 0.0 && p.landing.spread_intercept > 0.0 && p.landing.spread_slope >= 0.0

define history_weight[Word : Nat, Letter : Nat, Step : Nat, Saccade : Nat, Timer : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade],
) : Int * LogWeight !{} =
    handle score with weights.weigh in
        swift_likelihood[Word, Letter, Step, Saccade, Timer](p, line, gaze, transitions, final_wait, landings)

#! The log likelihood of a fully observed history. The counters number
#! `Word + 4` and the chain's states `2 Timer Word`, as the extents in the
#! types state. The parameters are refused if they are out of range, and
#! the history if `Timer` is not the number of timer steps, a transition
#! names no counter, the transitions do not end exactly `Saccade` saccades,
#! or a wait, a landing position or the gaze is not finite or a wait is
#! negative.
export define history_score[Word : Nat, Letter : Nat, Step : Nat, Saccade : Nat, Timer : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade],
) : D.Result[HistoryProblem, Real] !{} =
    let valid <- valid_parameters(p)
    if not valid then
        return D.Err(InvalidParameters)
    else
        history_checked[Word, Letter, Step, Saccade, Timer](p, line, gaze, transitions, final_wait, landings)

define history_checked[Word : Nat, Letter : Nat, Step : Nat, Saccade : Nat, Timer : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade],
) : D.Result[HistoryProblem, Real] !{} =
    let counters = length(for k : Fin nat_add(Word, 4). 0)
    let shaped = length(for c : Fin Timer. 0) == p.timer_steps
    let waits = map(transitions, t -> t.elapsed)
    let events = map(transitions, t -> t.event)
    let finite <- M.finite(sum(waits) + final_wait + sum(landings) + gaze)
    let timed = finite && sum(real(waits < 0.0)) == 0.0 && final_wait >= 0.0
    let named = sum(real(events < 0) + real(events >= counters)) == 0.0
    let flags <- landing_flags[Step](p, transitions)
    let landed = sum(real(flags)) == real(length(landings))
    if not shaped || not named || not landed || not timed then
        return D.Err(InvalidHistory)
    else
        let run <- history_weight[Word, Letter, Step, Saccade, Timer](p, line, gaze, transitions, final_wait, landings)
        return D.Ok(weight_value(run[1]))
```

## References

- Seelig, S. A., Rabe, M. M., Malem-Shinitski, N., Risse, S., Reich, S., & Engbert, R. (2020). Bayesian parameter estimation for the SWIFT model of eye-movement control during reading. *Journal of Mathematical Psychology*, 95, 102313. [doi:10.1016/j.jmp.2019.102313](https://doi.org/10.1016/j.jmp.2019.102313) Preprint: [arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)
