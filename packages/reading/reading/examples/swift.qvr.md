---
title: "The SWIFT model"
description: "Combines target selection, landing densities, processing rates, and jump scores into the SWIFT likelihood of a fully observed history."
---

SWIFT ([Engbert et al., 2005](https://doi.org/10.1037/0033-295X.112.4.777)) holds that readers process several words in parallel, that a timer largely independent of processing triggers saccades, and that activation determines their targets. This example combines the parts of the model that the package provides and checks each against values computed by hand.

The state of the model is a set of counters, for the stages of saccade preparation and the processing of each word. Between events, each counter advances at a fixed rate. If the whole history of events were observed, its likelihood would be the [score of a path](../jumps.qvr.md#a-path), with rates from [`reading.activation`](../activation.qvr.md) and landing positions from [`reading.targeting`](../targeting.qvr.md).

A recording of eye movements shows only the fixations, and the likelihood of a scanpath must average over the histories that could have produced it. [Seelig et al. (2020)](https://doi.org/10.1016/j.jmp.2019.102313) estimate this average by combining simulations of the activations with an approximate density for fixation durations. The example covers the likelihood given the history and not this average.

```qvr
import chronometry.races as R
import reading.activation as A
import reading.jumps as J
import reading.targeting as T
import std.data as D
```

## Targets, landing positions, and rates

With activations $(1, 2, 0)$ and $\gamma = 1$, the targets have probabilities $(1/3, 2/3, 0)$. A landing position halfway between two words, each at distance 1 with unit spread, has density $\phi(1)$ whichever was the target.

With rates $(2, 3, 0)$, the second event after $0.7$ units has log density $\log 3 - 0.7 \times 5$, and the third is impossible. The same density follows from a race between two exponential finishing times.

A field with extents 2 and 4 has rate $3/(2 \times 6) = 1/4$ at the gaze and zero at 3 letters to the left. A timer with 15 steps, a mean of 250, and inhibition $1/2$ at the maximal activation has rate $(15/250)/1.5 = 0.04$.

```qvr
define swift_fixture() : Bool !{} =
    let log_targets <- T.target_log_weights[3]([1.0, 2.0, 0.0], 1.0)
    let landing <- T.landing_log_density[2]([1.0, 2.0], 1.0, [0.0, 2.0], 0.0, 1.0, [0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 0.0])
    let jump <- J.jump_score[3]([2.0, 3.0, 0.0], 0.7, 1)
    let stopped <- J.jump_score[3]([2.0, 3.0, 0.0], 0.7, 2)
    let laws : D.List[Sampleable[Real]] = D.Cons(Exponential(rate=2.0), D.Cons(Exponential(rate=3.0), D.Nil))
    let race <- R.score(laws, R.Finish(1, 0.7))
    case race
        D.Ok(score) =>
            return sum(abs(exp(log_targets) - [1.0 / 3.0, 2.0 / 3.0, 0.0])) < 1e-12 && abs(landing + 1.4189385332046727) < 1e-12 && abs(jump - log(3.0) + 3.5) < 1e-12 && exp(stopped) == 0.0 && abs(score - jump) < 1e-12
        D.Err(_) =>
            return false

test "a conditional field gives normalized targets and the complete-path jump score" [numbers=float64] =
    expect swift_fixture()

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

Let the first event occur after $0.5$ units at rate 2 out of 5, and the second after $0.25$ units at rate 4 out of 4. Nothing then happens for 2 units at total rate 1. The log density is

$$(\log 2 - 2.5) + (\log 4 - 1) - 2 = \log 8 - 5.5.$$

```qvr
define path_fixture() : Real !{} =
    let first : J.PathStep[2] = {rates = [2.0, 3.0], jump = {elapsed = 0.5, event = 0}}
    let second : J.PathStep[2] = {rates = [0.0, 4.0], jump = {elapsed = 0.25, event = 1}}
    J.path_score[2, 2]([first, second], [1.0, 0.0], 2.0)

test "a complete jump path includes the terminal survival factor" [numbers=float64] =
    expect path_fixture() == -3.4205584583201643 within 1e-14
```

## References

- Engbert, R., Nuthmann, A., Richter, E. M., & Kliegl, R. (2005). SWIFT: A dynamical model of saccade generation during reading. *Psychological Review*, 112(4), 777–813. [doi:10.1037/0033-295X.112.4.777](https://doi.org/10.1037/0033-295X.112.4.777)
- Seelig, S. A., Rabe, M. M., Malem-Shinitski, N., Risse, S., Reich, S., & Engbert, R. (2020). Bayesian parameter estimation for the SWIFT model of eye-movement control during reading. *Journal of Mathematical Psychology*, 95, 102313. [doi:10.1016/j.jmp.2019.102313](https://doi.org/10.1016/j.jmp.2019.102313)
