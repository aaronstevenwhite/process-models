---
title: "The SWIFT model"
description: "Checks the parts of the SWIFT model that the package provides, namely target selection, landing densities, processing rates and jump scores, against values computed by hand."
---

A likelihood for a model of eye-movement control such as SWIFT is assembled from several quantities, each with a formula of its own: the probability that a word is the target of a saccade, the density of the landing position, the rates at which words are processed and at which the saccade timer runs, and the density of a sequence of timed events. An error in one of these formulas changes the likelihood without making any computation fail, and so each of them needs a check of its own before they are combined. This example evaluates the parts of SWIFT that the package provides at inputs whose values can be computed by hand.

SWIFT ([Engbert et al., 2005](https://doi.org/10.1037/0033-295X.112.4.777); [Seelig et al., 2020, §2](https://doi.org/10.1016/j.jmp.2019.102313)) holds that readers process several words in parallel, that a timer largely independent of processing triggers saccades, and that the activations of the words determine the targets. We follow the formulation of [Seelig et al. (2020, §2)](https://doi.org/10.1016/j.jmp.2019.102313), in which the state of the model is a vector of counters: one each for the timer, the two stages of saccade programming and the execution of the saccade, and one for the processing of each word. The section, equation and table numbers that we cite are those of the preprint of that paper ([arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)).

A transition changes one counter by one step, and between transitions each counter has a fixed rate. If the whole history of transitions were observed, its likelihood would thus be the [score of a path](../jumps.qvr.md#a-path), with rates from [`reading.activation`](../activation.qvr.md) and landing positions from [`reading.targeting`](../targeting.qvr.md).

A recording of eye movements shows only the fixations, and so the likelihood of a scanpath must average over the histories that could have produced it. [Seelig et al. (2020, §3)](https://doi.org/10.1016/j.jmp.2019.102313) approximate this average by evaluating the probability of each fixation position on one simulated realization of the activations and by estimating the density of each fixation duration from simulated durations. The SWIFT example covers only the likelihood given the history, and it has four pages. This page checks the parts, [The SWIFT counters](swift_counters.qvr.md) states the counters and their rates, [The SWIFT likelihood of a history](swift_likelihood.qvr.md) computes the likelihood with the unobserved targets of the saccades summed out, and [SWIFT histories with enumerated likelihoods](swift_histories.qvr.md) checks that likelihood against enumerated values.

The imports below bring in the three modules of the package that the tests evaluate, the race score of `chronometry`, and `std.data`, which provides the list type that the race score takes and the `Result` type that the scores return.

```qvr
import chronometry.races as R
import reading.activation as A
import reading.jumps as J
import reading.targeting as T
import std.data as D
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

## References

- Engbert, R., Nuthmann, A., Richter, E. M., & Kliegl, R. (2005). SWIFT: A dynamical model of saccade generation during reading. *Psychological Review*, 112(4), 777–813. [doi:10.1037/0033-295X.112.4.777](https://doi.org/10.1037/0033-295X.112.4.777)
- Seelig, S. A., Rabe, M. M., Malem-Shinitski, N., Risse, S., Reich, S., & Engbert, R. (2020). Bayesian parameter estimation for the SWIFT model of eye-movement control during reading. *Journal of Mathematical Psychology*, 95, 102313. [doi:10.1016/j.jmp.2019.102313](https://doi.org/10.1016/j.jmp.2019.102313) Preprint: [arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)
