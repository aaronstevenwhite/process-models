---
title: "The SWIFT model"
description: "Combines target selection, landing densities, processing rates, and jump scores into the SWIFT likelihood of a fully observed history, with the unobserved saccade targets summed out."
---

The likelihood of a recording of eye movements under SWIFT is an average over the events inside the model that the recording does not show, and each term of that average is the likelihood of a history in which every event is observed. This example computes the likelihood of such a history. It combines the parts of the model that the package provides, and it checks each part, and the likelihood itself, against values computed by hand or by independent code.

SWIFT ([Engbert et al., 2005](https://doi.org/10.1037/0033-295X.112.4.777); [Seelig et al., 2020, §2](https://doi.org/10.1016/j.jmp.2019.102313)) holds that readers process several words in parallel, that a timer largely independent of processing triggers saccades, and that the activations of the words determine the targets. We follow the formulation of [Seelig et al. (2020, §2)](https://doi.org/10.1016/j.jmp.2019.102313), in which the state of the model is a vector of counters: one each for the timer, the two stages of saccade programming and the execution of the saccade, and one for the processing of each word. The section, equation and table numbers that we cite are those of the preprint of that paper ([arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)).

A transition changes one counter by one step, and between transitions each counter has a fixed rate. If the whole history of transitions were observed, its likelihood would thus be the [score of a path](../jumps.qvr.md#a-path), with rates from [`reading.activation`](../activation.qvr.md) and landing positions from [`reading.targeting`](../targeting.qvr.md).

A recording of eye movements shows only the fixations, and so the likelihood of a scanpath must average over the histories that could have produced it. [Seelig et al. (2020, §3)](https://doi.org/10.1016/j.jmp.2019.102313) approximate this average by evaluating the probability of each fixation position on one simulated realization of the activations and by estimating the density of each fixation duration from simulated durations. The example covers only the likelihood given the history.

The imports below bring in the three modules of the package that the example checks, the race score of `chronometry`, the list type that the race score takes, and the modules of `std` that provide infinities and the `weigh` handler.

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

The first test evaluates the target probabilities, the landing density and the score of one event. With activations $(1, 2, 0)$ and $\gamma = 1$, the targets have probabilities $(1/3, 2/3, 0)$. A landing position one character from each of two word centers, with unit spread and no dependence of the shift or the spread on the launch distance, has density $\phi(1)$ whichever word was the target, and so this test does not constrain the terms that are linear in that distance.

With rates $(2, 3, 0)$, the second event after $0.7$ units has log density $\log 3 - 0.7 \times 5$, and the third event is impossible. The same density follows from a race between two exponential finishing times, and the test compares the two scores.

The second test lets the mean and the spread of the landing position depend on the launch distance. With one word, landings at $3.5$ and $4.5$ have log densities $\log \phi(0)$ and $\log \phi(1)$. With two words weighted $1/3$ and $2/3$, a landing at the first center has log density $\log(\phi(0)/3 + 2\phi(4)/3)$.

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

The last test of this part scores a path of two events and a final interval. Let the first event occur after $0.5$ units at rate 2 out of a total of 5, and the second after $0.25$ units at rate 4 out of a total of 4. Nothing then happens for 2 units at total rate 1. The log density is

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

A history consists of the transitions of the counters, each with the time since the one before it, a final interval without a transition, and the landing position of each saccade. No counter records the word at which a saccade was aimed, and so the likelihood of a history sums over the targets of its saccades. We first state the model as the example implements it, then the sum over the targets, and then the programs that compute it.

### Parameters and the line of text

`SwiftParams` holds the parameters of the restricted model that [Seelig et al. (2020, §2.6)](https://doi.org/10.1016/j.jmp.2019.102313) use for their simulations. Table 2 of that paper lists eleven of them: $\alpha$, $\beta$, $\delta_0$, $\eta$, $t_{\mathrm{sac}}$, $h$, $\tau_l$, $\tau_n$, $\tau_x$, $R$ and $M$. The numbers of steps of the counters are those of §2.6, the target power is the exponent $\gamma$ of the selection rule (§2.1, Eq. 6), and the landing law is that of §2.5.

The record gives each of the timer, the labile stage, the nonlabile stage and the execution of the saccade a number of steps and a mean duration, and it gives the activation of a word a number of steps. Its remaining fields are the inhibition $h$ of the timer, the intercept $\alpha$ and the frequency slope $\beta$ of the activation ceilings, the half-width `span` of the processing span, which the example takes to be the same on both sides of the gaze, the length exponent $\eta$, the target power, the refixation factor $R$, the mislocation factor $M$, and a `T.LinearLanding` record for the landing law.

Table 2 lists no decay constant $\omega$. We infer from its absence that the global decay of activation of §2.4 is not part of the restricted model, and the example has none.

A `Line[Word, Letter]` holds the text: the letter positions of each word, padded to a common length with a mask `present`, the center and the log frequency of each word, and the largest log frequency of the corpus.

### Counters, transitions and rates

A `Transition` holds the time `elapsed` since the previous transition and the number `event` of the counter that moved, which is 0 for the timer, 1, 2 and 3 for the labile stage, the nonlabile stage and the execution of the saccade, and $4 + j$ for word $j$. A line of `Word` words thus has `Word + 4` counters, and `chain` states this number in the types as the extent `nat_add(Word, 4)`. A `Counters` record holds the state after a transition, together with the rates that governed that transition.

The counters move as follows.

- The timer advances one step at a time. At its last step it returns to zero and starts a labile stage at its first step, in place of any labile stage that is running.
- When the labile stage ends, the target is selected, with the log weights that `T.target_log_weights` gives the activations at that moment, and the nonlabile stage starts.
- When the nonlabile stage ends, the saccade starts, and its launch site is the gaze at that moment.
- The last step of the execution counter ends the saccade. The eyes are then at the observed landing position, and the fixated word is the word whose center is nearest to it, which `nearest_word` finds.
- The counter of a word rises one step at a time to the number of activation steps and then falls one step at a time to zero, after which the word is done. The activation of the word is its ceiling, from `A.activation_ceiling`, times the fraction of the steps that its counter has reached.

`counter_rates` gives the rate of every counter in a state ([Seelig et al., 2020, Table 1](https://doi.org/10.1016/j.jmp.2019.102313)). The rate of the timer is `A.timer_rate` at the activation of the fixated word. The rate of a running stage is its number of steps divided by its mean duration, where the mean of a labile stage is first multiplied by the factor described in the next section, and the rate of an unfinished word is its processing rate, from `A.word_rates`, times the number of activation steps divided by the intercept.

Two of these rates are zero for part of the time. A labile stage at its last step pauses while a nonlabile stage or a saccade runs ([Seelig et al., 2020, §3.2, case 1](https://doi.org/10.1016/j.jmp.2019.102313)), so that a history in which it ends during that time has probability zero. A word whose activation is still rising pauses during a saccade, while a word whose activation is falling continues ([Seelig et al., 2020, §2.4](https://doi.org/10.1016/j.jmp.2019.102313)).

### Refixations and mislocated fixations

A landing on the word that was fixated before the saccade is a refixation. A landing on a word other than the selected target is a mislocated fixation, in the definition of [Seelig et al. (2020, §3.1)](https://doi.org/10.1016/j.jmp.2019.102313). Section 2.5 of the same paper defines mislocated fixations differently, as events that occur with a stated probability, and we do not use that definition.

Either kind of landing resets the timer and starts a labile stage at once ([Seelig et al., 2020, §3.2, case 3](https://doi.org/10.1016/j.jmp.2019.102313)). The mean duration of that stage is multiplied by $f_r = 1/R$ after a refixation and by $f_m = 1/M$ after a mislocated fixation ([Seelig et al., 2020, §3.2, Eq. 25](https://doi.org/10.1016/j.jmp.2019.102313)), so that its rate is that of an ordinary labile stage times $R$ or $M$. A labile stage that the timer starts has the factor one. [Seelig et al. (2020, §2.5)](https://doi.org/10.1016/j.jmp.2019.102313) take $0 < R \leq 1$ and describe the labile stage as reduced by the factor $R$, though multiplying its mean by $1/R$ lengthens it for $R < 1$, and their Table 2 lists $M = 1.5$ against the range $0 < M \leq 1$ that §2.5 states. We follow §3.2 as written, and the example requires only that $R$ and $M$ be positive.

For a fixation that is both a refixation and mislocated, the source writes $f^{r,m}$ without saying which factor applies. We apply $f_r$, which is our choice: the source lists refixations first where it treats the two together, but it excludes neither the other factor nor the product of the two.

A landing that is neither a refixation nor mislocated leaves the timer at its step and a running labile stage at its step. After any landing, no nonlabile stage and no saccade is running.

### The sum over targets

The target of a saccade enters the likelihood in two places. The landing position is distributed by the landing law of the target, and the target decides whether the landing is mislocated and thus whether it resets the timer. Since a reset changes which later step of the timer is its last, the target of one saccade changes the probability of transitions that follow later saccades, and the sum over the targets does not separate into one sum for each saccade.

We compute the sum with a chain over the saccades. The state of the chain at a landing is the step of the timer, whether a labile stage is running, and the target of the saccade that landed. With `Timer` timer steps and `Word` words there are `2 Timer Word` states, and the types state this number as the extent `nat_mul(2, nat_mul(Timer, Word))`. A `Hidden` record is a state decoded from its index.

The landings divide the transitions into segments, of which the last ends with the final interval. The probability of a segment depends on the counters at its start, and so `chain` runs each segment from every start that the states allow. There is one start for each timer step with no labile stage running, one for each timer step with a labile stage running, and one for the counters that a reset leaves, which makes `2 Timer + 1` runs for each segment. The score of a `Run` is the weight of `J.jump_path` on the transitions of the segment at the rates of `counter_rates`.

A state does not record the step of a running labile stage. `landing_labile` reads that step, for each timer step, from the first of the segment's runs of positive probability that ends at that timer step with a labile stage running, where the runs are taken in the order just given. If no run does, the result is `D.None`, and the chain gives probability zero to the state with that timer step and a running labile stage.

This rule assumes that every such run ends with the labile stage at the same step. The argument is that a labile stage running at a landing was started by the timer after the target of that saccade was selected, and that each labile transition since then has moved it one step, so that its step is determined by the step of the timer. We do not prove this assumption. The tests below support it through twelve histories whose likelihoods agree with enumerations that carry every counter along every sequence of targets.

### The programs and the score

`chain[Word, Letter, Step, Saccade, Timer]` returns the tables of the chain as a `Chain` record. For each saccade and each previous state it holds the score of the segment that the saccade ends, the launch site of the saccade, and the log probability of each next state. The segment is run from the reset counters if the landing before it was a refixation or missed the target of the previous state, and from the carried timer step and labile stage otherwise. The log probability of a next state is the log weight of its target at the selection, if its timer step and labile stage are those with which the run ends, and $-\infty$ otherwise.

`saccade_step` is the cell of the chain. It scores the segment, sums out the next state, and observes the landing position from `T.Swift.law` for the target of that state. At the last saccade it also scores the transitions after the landing and the final interval, from the next state. The landing is observed in the cell, and not through `T.Landings` of [`reading.targeting`](../targeting.qvr.md), because `Landings` sums the target out of each saccade separately, while here the target is part of the state.

`swift_history[Word, Letter, Step, Saccade, Timer]` builds the chain and runs it over the saccades with the program `saccades`. Both are programs into the one-point object `History`. Each returns the point of that object, which carries no information, and the meaning of `swift_history` is the weight that it puts on the history, that is, the likelihood. For a history without a saccade the chain has no step, and `swift_history` scores the transitions and the final interval directly.

`history_score` validates its arguments and returns the weight of `swift_history`, which it reads with the `weigh` handler of `std.weights`. Its result is a `D.Result[HistoryProblem, Real]`, and it has the empty effect row. It returns `D.Err(InvalidParameters)` unless the timer, the three stages and the activation each have at least one step, the four mean durations are positive, the intercept, the span, $R$ and $M$ are positive, the inhibition, the length exponent and the target power are nonnegative, the spread of the landing law has a positive intercept and a nonnegative slope, and every real parameter is finite.

It then returns `D.Err(InvalidHistory)` in four cases: the extent `Timer` differs from the value `p.timer_steps`, a transition names no counter, the transitions do not end exactly `Saccade` saccades, or a wait, a landing position or the gaze is not finite or a wait is negative, where the waits include the final one. A history in which a paused labile stage ends is valid and impossible, and its score is `D.Ok` of $-\infty$. `swift_history` and `chain` validate nothing.

The numbers of counters and of states are stated in the types, and no check of them is made when the score runs. The type checker establishes that the chain has `nat_mul(2, nat_mul(Timer, Word))` states, and it refuses a caller that takes the result of `chain` at any other number. `checks/test_static_extents.py` shows this for two words and one timer step, where a caller at four states checks and callers at six and at two states are refused. Only the comparison of `Timer` with `p.timer_steps`, which relates an extent to a value, is made at run time.

The block below defines the records and families of the model, `counter_rates`, the private transition rules and segment runs, `chain`, the programs, and `history_score`.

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
#! intercept. The mean duration of a labile stage is multiplied by its
#! factor f, which is f_r = 1/R for a stage a refixation started, f_m = 1/M
#! for one a mislocated fixation started, and 1 otherwise (Section 3.2, case
#! 3, Eq. 25). A labile stage at its last step pauses while a nonlabile
#! stage or a saccade runs (Section 3.2, case 1), and a word still rising
#! pauses during a saccade (Section 2.4).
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

#! The counters before any transition: the timer at zero, no stage running,
#! every word unprocessed, and the eyes on the word nearest the gaze.
define initial_counters[Word : Nat, Letter : Nat, Event : Nat](line : Line[Word, Letter], gaze : Real) : Counters[Word, Event] !{} =
    let fixated <- nearest_word[Word](line.centers, gaze)
    let off : D.Option[Int] = D.None
    return {timer = 0, labile = off, nonlabile = off, execution = off, words = for i : Fin Word. 0, falling = for i : Fin Word. false, done = for i : Fin Word. false, gaze = gaze, fixated = fixated, labile_factor = 1.0, launch = gaze, aim = for i : Fin Word. 0.0, applied = for k : Fin Event. 0.0}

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
        J.jump_path[Event, Step](rates, waits, events, terminal, final_wait)

#! A segment of a history run from one starting state: the log probability
#! of its transitions and final interval as a path of the counters' jump
#! process, the counters at its end, and their timer step. The labile
#! stage it ends with is that of the counters, `last.labile`.
export family Run[Word : Nat, Event : Nat] : Type = {score : Real, last : Counters[Word, Event], timer : Int}

#! The segment of the transitions from `first` to `last` of a history, run
#! from `start`, followed by a final interval of `final_wait`. The segment
#! is padded to the length of the history, and a padded position is a jump
#! of a unit rate after no time, of probability one.
define segment_run[Word : Nat, Letter : Nat, Event : Nat, Step : Nat](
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
define first_starts[Word : Nat, Letter : Nat, Event : Nat, Timer : Nat](line : Line[Word, Letter], gaze : Real) : Starts[Word, Event, Timer] !{} =
    let start <- initial_counters[Word, Letter, Event](line, gaze)
    return {idle = for c : Fin Timer. start, running = for c : Fin Timer. start, restart = start, landed = false, word = start.fixated, refixation = false}

#! The runs of a segment from each of its starts.
define segment_runs[Word : Nat, Letter : Nat, Event : Nat, Step : Nat, Timer : Nat](
    p : SwiftParams, line : Line[Word, Letter], ceilings : Real[Fin Word], starts : Starts[Word, Event, Timer],
    transitions : Transition[Fin Step], first : Int, last : Int, final_wait : Real,
) : Runs[Word, Event, Timer] !{} =
    let idle <- traverse(for c : Fin Timer. int(c), c -> segment_run(p, line, ceilings, starts.idle[c], transitions, first, last, final_wait))
    let running <- traverse(for c : Fin Timer. int(c), c -> segment_run(p, line, ceilings, starts.running[c], transitions, first, last, final_wait))
    let restart <- segment_run[Word, Letter, Event, Step](p, line, ceilings, starts.restart, transitions, first, last, final_wait)
    return {idle = idle, running = running, restart = restart}

#! The labile stage that the run at position `k` of the `3 Timer` layout of
#! `landing_labile` ends with, if `found`, and `D.None` otherwise.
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

#! The step of the labile stage running at a landing, for each timer step
#! `c`. If a labile stage runs at the landing, the timer started it after
#! the selection of that saccade, and it has been paused or stepped by every
#! labile transition since, so its step is fixed by the timer step. It is
#! read from the segment's runs of positive probability, among all
#! 2 Timer + 1 of them, that end at timer step `c` with a labile stage
#! running. If no run does, no labile stage runs at timer step `c` when the
#! eyes land, and the result is `D.None`: the chain's state with timer step
#! `c` and a labile stage then has probability zero after the landing,
#! since `rows` gives it negative infinity from every run that ends
#! otherwise. The runs are laid out over `3 Timer` positions, the idle runs,
#! the running runs and then the restart once for each timer step; the
#! repeats of the restart change neither which runs qualify nor which of
#! them comes first.
define landing_labile[Word : Nat, Event : Nat, Timer : Nat](runs : Runs[Word, Event, Timer]) : (D.Option[Int])[Fin Timer] !{} =
    let infinity <- M.inf()
    let width = length(runs.idle)
    let idle_scores = map(runs.idle, r -> r.score)
    let idle_timers = map(runs.idle, r -> r.timer)
    let idle_on <- traverse(runs.idle, r -> running(r.last.labile))
    let running_scores = map(runs.running, r -> r.score)
    let running_timers = map(runs.running, r -> r.timer)
    let running_on <- traverse(runs.running, r -> running(r.last.labile))
    let restart_on <- running(runs.restart.last.labile)
    let group = for k : Fin nat_mul(3, Timer). int(k) / width
    let column = for k : Fin nat_mul(3, Timer). int(k) - (int(k) / width) * width
    let scores = for k : Fin nat_mul(3, Timer). select(group[k] == 0, idle_scores[column[k]], select(group[k] == 1, running_scores[column[k]], runs.restart.score))
    let timers = for k : Fin nat_mul(3, Timer). select(group[k] == 0, idle_timers[column[k]], select(group[k] == 1, running_timers[column[k]], runs.restart.timer))
    let labile_on = for k : Fin nat_mul(3, Timer). (group[k] == 0 && idle_on[column[k]]) || (group[k] == 1 && running_on[column[k]]) || (group[k] == 2 && restart_on)
    let live = scores > 0.0 - infinity && labile_on
    let found = for c : Fin Timer. sum(real(live && timers == int(c))) > 0.0
    let first = for c : Fin Timer. int(argmax(real(live && timers == int(c))))
    traverse(for c : Fin Timer. int(c), c -> labile_at(runs, found[c], first[c]))

#! The starts of the segment after a landing at `landing`, from the runs of
#! the segment the landing ends. A landing on a word other than the target
#! is a mislocated fixation, and a landing on the word fixated before is a
#! refixation; either resets the timer and starts a labile stage at once,
#! with f_r = 1/R for a refixation and f_m = 1/M for a mislocated fixation
#! (Section 3.2, case 3, Eq. 25). For a fixation that is both, the source
#! gives f^{r,m} without saying which factor applies; we apply f_r, treating
#! refixation first, as Section 3 and the caption of its Figure 4(d) list
#! it. A landing that resets nothing carries the timer step and the labile
#! stage of the run it ends, as `landing_labile` reads it.
define next_starts[Word : Nat, Event : Nat, Timer : Nat](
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
    let end_labiles <- traverse(chosen, r -> running(r.last.labile))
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
define landing_flags[Step : Nat](p : SwiftParams, transitions : Transition[Fin Step]) : Bool[Fin Step] !{} =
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

#! The one-point object: a program into it has one value, and what it
#! says of a history is the weight it puts on it.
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
) : Saccade -> History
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
#! The program maps into the one-point object `History`: its one value
#! carries nothing, and its weight is the likelihood of the history.
export program swift_history[Word : Nat, Letter : Nat, Step : Nat, Saccade : Nat, Timer : Nat](
    p : SwiftParams, line : Line[Word, Letter], gaze : Real, transitions : Transition[Fin Step], final_wait : Real, landings : Real[Fin Saccade],
) : History -> History
    let c <- chain[Word, Letter, Step, Saccade, Timer](p, line, gaze, transitions, final_wait, landings)
    let order = for k : Fin Saccade. int(k)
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
        swift_history[Word, Letter, Step, Saccade, Timer](p, line, gaze, transitions, final_wait, landings)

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

### Tests of the likelihood

The tests share two one-letter words centered at 0 and 6, both of log frequency 0, so that both ceilings are 50. In `fixture_params` the timer, each stage and the activation have one step. The means are 250, 100, 50 and 20, and the remaining parameters are $h = 0.6$, $\alpha = 50$, $\beta = 0.75$, a span of 8, $\eta = 0.5$, $\gamma = 1$, $R = 0.9$ and $M = 1.5$, with a landing shift of $0.5 - 0.25d$ and a landing spread of $1 + 0.5d$ at launch distance $d$. Every likelihood below is compared to within $10^{-12}$.

Eight tests score histories of these two words, and `checks/test_reference_values.py` recomputes each value with `swift_enumerated`, which runs the counters once for every sequence of targets and sums the resulting probabilities.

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

The remaining tests check refusals and the rule of `landing_labile`. One test checks that each of six parameters outside its range is refused by itself as `InvalidParameters`: a negative spread slope, an infinite timer mean, a timer of no steps, a spread intercept of zero, a negative target power and a negative inhibition. A second checks that a history is refused for a refixation factor of zero, a mislocation factor of zero, a negative wait, a negative final wait, transitions that end no saccade where one landing is given, and a `Timer` of 2 where the timer has one step.

A third test checks that a history is refused as `InvalidHistory` when a transition names counter 6 of six or counter $-1$, and when a wait, the final wait, a landing position or the gaze is infinite or not a number. A fourth checks that a history in which a labile stage ends while the nonlabile stage of the previous program runs is accepted and has probability zero.

The last test reads `landing_labile` at the first landing of three of the histories above. In the first history no labile stage runs at the landing, and the result is `D.None` at the one timer step. In the history with the paused stage the result is step 0. In the history with two saccades, which has two timer steps, the result is `D.None` at timer step 0 and step 1 at timer step 1.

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
```

## References

- Engbert, R., Nuthmann, A., Richter, E. M., & Kliegl, R. (2005). SWIFT: A dynamical model of saccade generation during reading. *Psychological Review*, 112(4), 777–813. [doi:10.1037/0033-295X.112.4.777](https://doi.org/10.1037/0033-295X.112.4.777)
- Seelig, S. A., Rabe, M. M., Malem-Shinitski, N., Risse, S., Reich, S., & Engbert, R. (2020). Bayesian parameter estimation for the SWIFT model of eye-movement control during reading. *Journal of Mathematical Psychology*, 95, 102313. [doi:10.1016/j.jmp.2019.102313](https://doi.org/10.1016/j.jmp.2019.102313) Preprint: [arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)
