---
title: "The E-Z Reader model"
description: "The stages, mean durations, inputs and saccade landing law of E-Z Reader 10, with the lexical means checked at fixed inputs and the landing position, its law and its likelihood over candidate targets checked against hand-computed values."
---

E-Z Reader predicts how long the eyes stay on a word and where they move next on the assumption that a reader attends to one word at a time. In the model, attention moves serially from word to word, and moving the eyes and moving attention are separate processes, each triggered by a different stage of recognizing the attended word. This example simulates version 10 of the model, which adds an account of how difficulty in integrating a word with the sentence leads to regressions ([Reichle et al., 2009](https://doi.org/10.3758/PBR.16.1.1)).

The example has three parts. This page defines the mean durations of the lexical stages, the inputs and the landing positions of saccades. [The events](ez_reader_events.qvr.md) define how the end of each stage starts the next, and [the simulation](ez_reader_simulation.qvr.md) applies the events in temporal order and returns the fixations.

## The stages

Recognition of a word proceeds through a familiarity check ($L_1$) and then lexical access ($L_2$), and the end of each stage starts a different process.

1. When $L_1$ is complete, the reader begins to program a saccade to the next word. The program has a labile stage ($M_1$), during which a later program can replace it, and a nonlabile stage ($M_2$), during which the saccade can no longer be cancelled.
2. When $L_2$ is complete, the word begins to be integrated with the sentence ($I$), and attention shifts to the next word ($A$), where $L_1$ then begins.

Because attention can reach the next word before the eyes do, a word may be recognized while the eyes are still on the word before it. If this happens during $M_1$, a program to fixate the following word replaces the current one, and so the recognized word is skipped.

## Durations

Times are in milliseconds and positions are in character spaces. For a word with frequency $f$ per million and predictability $p$, [Reichle et al. (2009, Eqs. 1 and 2, pp. 3–4)](https://doi.org/10.3758/PBR.16.1.1) give $L_1$ the mean

$$t_1 = \big(\alpha_1 - \alpha_2 \log f - \alpha_3\, p\big)\, \varepsilon^{\bar d},$$

where the logarithm is natural and $\bar d$ is the mean absolute distance of the word's letters from the gaze. Since $\varepsilon > 1$, a word seen at a distance is recognized more slowly. With probability $p$, the word is instead guessed from context, in which case $L_1$ takes no time.

The mean of $L_2$ is $\Delta(\alpha_1 - \alpha_2 \log f - \alpha_3\, p)$ ([Reichle et al., 2009, Eq. 3, p. 4](https://doi.org/10.3758/PBR.16.1.1)), which depends on neither the distance of the word nor its length. While the preceding word has not been integrated, the context does not yet support a prediction, and so both stages use zero in place of $p$ ([Reichle et al., 2009, p. 6](https://doi.org/10.3758/PBR.16.1.1)).

`lexical_mean(p, frequency, predicted)` returns the factor $\alpha_1 - \alpha_2 \log f - \alpha_3\, p$ that the two stages share, where `frequency` is $\log f$ and `predicted` is the predictability in use. `familiarity_mean` multiplies it by $\varepsilon^{\bar d}$ for a word and a gaze, and `access_mean` multiplies it by $\Delta$.

Each duration is drawn from a gamma distribution with the stated mean $\mu$ and standard deviation $0.22\mu$ ([Reichle et al., 2009, pp. 3–4](https://doi.org/10.3758/PBR.16.1.1)), that is, with shape $1/0.22^2$ and scale $0.22^2 \mu$, and `gamma_shape` returns the shape. [The simulation](ez_reader_simulation.qvr.md) draws a multiplier with this shape and mean one, which [the events](ez_reader_events.qvr.md) then scale by $\mu$.

## Inputs

The simulator takes the words of one line in reading order as a tensor of `Word` records. Each word has its center and the positions of its letters. Since words differ in length, the letters are padded to a common number `Letter`, and `present` marks the letters that exist. The mean distance $\bar d$ averages over the present letters only, and `log_frequency` is the natural logarithm of $f$.

Each word also has three fields for integration: its mean duration (`integration_mean`), the probability that it ends in failure (`rapid_failure`), and the probability that a regression after a failure is aimed at the word itself and not at the word before it (`return_to_source`). [Reichle et al. (2009, pp. 6, 9–10)](https://doi.org/10.3758/PBR.16.1.1) use a mean of 25 ms and allow no failure when they simulate reading without any particular difficulty, and they set the two probabilities separately for each simulation of a difficulty.

The tests on this page build their words inline with 25 ms, zero, and one for the three fields. The tests of the events and of the simulation take their words from `fixture_word` of [the fixtures](ez_reader_fixtures.qvr.md), which builds a one-letter word with a mean of 25 ms and a return probability of one and takes the probability of failure as an argument.

`default_params` gives the values that [Reichle et al. (2009, pp. 3–9)](https://doi.org/10.3758/PBR.16.1.1) report for version 10. The lexical parameters are $\alpha_1 = 98$, $\alpha_2 = 2$, $\alpha_3 = 27$, $\varepsilon = 1.15$ (`acuity`), and $\Delta = 0.25$. The mean durations are 50 ms for the shift of attention, 125 ms for $M_1$, and 25 ms for $M_2$, and the fixed durations are 50 ms for the delay between the eye and the brain (`visual_delay`), 25 ms for a saccade in flight, and 30 ms added to the program of a regression.

## Saccades

A saccade aimed at distance $\ell$ lands at the center of its target with a systematic and a random error ([Reichle et al., 2009, Eqs. 4 to 6, p. 4](https://doi.org/10.3758/PBR.16.1.1)). After a fixation of duration $D$,

$$\text{error} = \pm\,(\Psi - \ell)\, \frac{\Omega_1 - \log D}{\Omega_2} + (\eta_1 + \eta_2\, \ell)\, z, \qquad z \sim \mathcal{N}(0, 1),$$

where the sign of the first term is that of the direction of movement. The defaults are $\Psi = 7$ characters (`preferred_length`), $\Omega_1 = 7.3$, $\Omega_2 = 3$, $\eta_1 = 0.5$, and $\eta_2 = 0.15$. Thus saccades shorter than seven characters tend to overshoot and longer ones to undershoot, and the systematic error shrinks after longer fixations as long as $\log D < \Omega_1$.

`landing_map(p, launch, center, dwell)` returns the location and the spread of the landing position as a `LandingMap`. Its `loc` is the center of the target plus the signed systematic error, and its `scale` is $\eta_1 + \eta_2\, \ell$. `landing` applies this affine map to a draw `noise` from the standard normal and returns `loc + noise * scale`.

### The landing law

The module `Landing` states the same landing position as a distribution. It has the `LandingLaw` signature of [`reading.targeting`](../targeting.qvr.md), which the type checker establishes, with `Params` as its type of parameters. Its `law` is the standard normal transformed by the affine map of `landing_map`.

`Saccades` is the functor `Landings` of that module applied to `Landing`. A recording shows where a saccade landed but not which word it was aimed at, and `Saccades.landing_score` thus gives the log density of an observed landing position with the target summed out over the candidate words by their log weights.

The simulation lands its saccades with `landing` and does not sample from `Landing.law`. It draws all of its noise on the plate of events before the run, including one standard normal for the landing error of each event, and the events are definitions with the empty effect row. The launch position and the duration of the launch fixation, on which the location and the spread depend, are known only inside the step that launches the saccade, and that step can thus transform a normal that was already drawn but cannot draw from a law. Since `Landing.law` transforms the standard normal by the map that `landing` applies, the two state one law, and the property in the Examples section checks their agreement at nine cases.

### Fixation targets

`nearest` assigns a landing position to the word with the nearest center, and to the first of two words at the same distance. On landing, the reader may plan a second fixation on the same word, with a probability that is proportional to the distance from its center with slope $\lambda = 0.05$ (`refixation_slope`) and that the events cap at one ([Reichle et al., 2009, Eq. 7, p. 4](https://doi.org/10.3758/PBR.16.1.1), with the value of $\lambda$ from p. 9).

The following block defines these records, functions and modules. None of the functions has an effect or a failure case of its own, but `familiarity_mean` assumes a word with at least one present letter, `landing` assumes a positive `dwell`, and `nearest` assumes at least one word. [The simulation](ez_reader_simulation.qvr.md) checks the first and third assumptions before it runs, and the events never pass a `dwell` below one millisecond.

```qvr
import reading.targeting as T

export family Word[Letter : Nat] : Type = {center : Real, letters : Real[Fin Letter], present : Bool[Fin Letter], log_frequency : Real, predictability : Real, integration_mean : Real, rapid_failure : Real, return_to_source : Real}

export record Params {alpha1 : Real, alpha2 : Real, alpha3 : Real, acuity : Real, delta : Real, visual_delay : Real, attention_mean : Real, labile_mean : Real, committed_mean : Real, flight_time : Real, regression_delay : Real, preferred_length : Real, bias_intercept : Real, bias_divisor : Real, error_intercept : Real, error_slope : Real, refixation_slope : Real}

export define default_params() : Params !{} =
    return {alpha1 = 98.0, alpha2 = 2.0, alpha3 = 27.0, acuity = 1.15, delta = 0.25, visual_delay = 50.0, attention_mean = 50.0, labile_mean = 125.0, committed_mean = 25.0, flight_time = 25.0, regression_delay = 30.0, preferred_length = 7.0, bias_intercept = 7.3, bias_divisor = 3.0, error_intercept = 0.5, error_slope = 0.15, refixation_slope = 0.05}

export define gamma_shape() : Real !{} =
    return 1.0 / (0.22 * 0.22)

export define lexical_mean(p : Params, frequency : Real, predicted : Real) : Real !{} =
    return p.alpha1 - p.alpha2 * frequency - p.alpha3 * predicted

export define familiarity_mean[Letter : Nat](p : Params, word : Word[Letter], gaze : Real, predicted : Real) : Real !{} =
    let count = sum(real(word.present))
    let distance = sum(select(word.present, abs(word.letters - gaze), 0.0))
    let mean <- lexical_mean(p, word.log_frequency, predicted)
    return mean * pow(p.acuity, distance / count)

export define access_mean[Letter : Nat](p : Params, word : Word[Letter], predicted : Real) : Real !{} =
    let mean <- lexical_mean(p, word.log_frequency, predicted)
    return p.delta * mean

export record LandingMap {loc : Real, scale : Real}

export define landing_map(p : Params, launch : Real, center : Real, dwell : Real) : LandingMap !{} =
    let signed_length = center - launch
    let size = abs(signed_length)
    let direction = select(signed_length < 0.0, -1.0, 1.0)
    let bias = (p.preferred_length - size) * (p.bias_intercept - log(dwell)) / p.bias_divisor
    return {loc = center + direction * bias, scale = p.error_intercept + p.error_slope * size}

export define landing(p : Params, launch : Real, center : Real, dwell : Real, noise : Real) : Real !{} =
    let map <- landing_map(p, launch, center, dwell)
    return map.loc + noise * map.scale

family Parameters : Type = Params

#! E-Z Reader's landing law, the image of a standard normal draw under the
#! affine map that `landing` applies to `noise`.
export module Landing : T.LandingLaw
    export family Params : Type = Parameters
    export define law(p : Params, launch : Real, center : Real, dwell : Real) : Sampleable[Real] !{} =
        let map <- landing_map(p, launch, center, dwell)
        return Transformed(base=Normal(loc=0.0, scale=1.0), transforms=Affine(loc=map.loc, scale=map.scale))

#! The landing likelihood over candidate targets under E-Z Reader's law.
export module Saccades = T.Landings(Landing)

export define nearest[Count : Nat, Letter : Nat](words : (Word[Letter])[Fin Count], gaze : Real) : Int !{} =
    let centers = map(words, word -> word.center)
    return int(argmin(abs(centers - gaze)))
```

## Examples

The first and last tests below evaluate the definitions at the default parameters, with every draw replaced by its mean. For a one-letter word at the gaze with $\log f = 0$ and $p = 0$, $L_1$ takes 98 ms and $L_2$ takes 24.5 ms, and two characters away $L_1$ takes $98 \times 1.15^2 = 129.605$ ms. The first test also pins the shape of the gamma distribution, $1/0.22^2$, at $20.66115702479339$ to within $10^{-12}$.

In a three-letter word with letters at 0 and 2 and a padded letter at 500, the mean distance is one character, and so $L_1$ takes $98 \times 1.15$ ms whatever the padded position is. A gaze halfway between two centers belongs to the first word.

A saccade of the preferred length with no random error lands at the center of its target, and in that case both error terms are zero. The second test thus uses saccades of four characters, shorter than the preferred length, with a launch fixation of $e^{4.3}$ ms and a unit draw for the random error. A progressive saccade from 0 to 4 lands at $8.1$ and a regressive one from 4 to 0 at $-1.9$, each beyond its target in the direction of movement.

The property compares `landing` and `Landing.law` with a location and a spread computed by hand. After a fixation of $e^{4.3}$ ms, the systematic error of a saccade of length $\ell$ is $7 - \ell$ in the direction of movement, and so a saccade aimed at a word centered at 4 lands about 7 with spread 1.1 from a launch at 0, about 9 with spread 0.8 from 2, and about 1 with spread 1.1 from 8. For each of these three launches and for the draws $z = -1.5$, $0$ and $1$, `landing` must return the location plus the spread times $z$, and the log density of the law at that position must be the log of the standard normal density at $z$ less the log of the spread, each to within $10^{-12}$.

The third test checks `Saccades.landing_score` for a saccade launched from 0 that lands at 8.1. With the word centered at 4 as the only candidate, the log density is $-1.5142487130089977$. With that word at weight $1/4$ and a word centered at 11 at weight $3/4$, whose systematic error is $-4$ and whose spread is 2.15, the log density of the mixture is $-1.7311162986648847$. The test requires both values to within $10^{-12}$.

`checks/test_reference_values.py` recomputes them from the normal density with the Python standard library, and it recomputes the shape of the gamma distribution as well.

```qvr
define lexical_fixture() : Bool !{} =
    let p <- default_params()
    let w : Word[1] = {center = 0.0, letters = [0.0], present = [true], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 0.0, return_to_source = 1.0}
    let centered <- familiarity_mean[1](p, w, 0.0, 0.0)
    let eccentric <- familiarity_mean[1](p, w, 2.0, 0.0)
    let access <- access_mean[1](p, w, 0.0)
    let shape <- gamma_shape()
    let hit <- landing(p, 0.0, 7.0, 298.0, 0.0)
    return centered == 98.0 && abs(eccentric - 129.605) < 1e-10 && access == 24.5 && abs(shape - 20.66115702479339) < 1e-12 && hit == 7.0

test "lexical stages use different acuity terms and gamma scaling" [numbers=float64] =
    expect lexical_fixture()

define landing_fixture() : Bool !{} =
    let p <- default_params()
    let progressive <- landing(p, 0.0, 4.0, exp(4.3), 1.0)
    let regressive <- landing(p, 4.0, 0.0, exp(4.3), 1.0)
    return abs(progressive - 8.1) < 1e-12 && abs(regressive + 1.9) < 1e-12

test "short saccades overshoot in their direction of movement with a growing random error" [numbers=float64] =
    expect landing_fixture()

#! After a fixation of e^4.3 ms, a saccade aimed at the word centered at 4
#! has the systematic error (7 - l) and the spread 0.5 + 0.15 l for a length
#! l: from 0 it lands about 7 with spread 1.1, from 2 about 9 with spread
#! 0.8, and from 8 about 1 with spread 1.1. At those values, computed by
#! hand, `landing` maps a draw z to the center plus the spread times z, and
#! the law's log density there is the standard normal's at z less the log of
#! the spread.
define landing_law(noise : Int, launch : Int) : Bool !{} =
    let p <- default_params()
    let z = 0.5 * real(noise)
    let start = select(launch == 2, 8.0, 2.0 * real(launch))
    let center = select(launch == 0, 7.0, select(launch == 1, 9.0, 1.0))
    let spread = select(launch == 1, 0.8, 1.1)
    let dwell = exp(4.3)
    let landed <- landing(p, start, 4.0, dwell, z)
    let law <- Landing.law(p, start, 4.0, dwell)
    let expected = -0.9189385332046727 - 0.5 * z * z - log(spread)
    let density = weight_value(log_prob(law, center + spread * z))
    return abs(landed - (center + spread * z)) < 1e-12 && abs(density - expected) < 1e-12

property "a mapped draw and the landing law's density agree with the hand-computed center and spread" [numbers=float64] forall (noise : Int in [-3, 0, 2], launch : Int in [0, 1, 2]) =
    expect landing_law(noise, launch)

#! Aimed from 0 at a word centered at 4, or with weight 3/4 at one centered
#! at 11, whose systematic error is -4 and whose spread is 2.15, a saccade
#! that lands at 8.1 has the log density -1.5142487130089977 for the first
#! word alone and -1.7311162986648847 for the mixture, both recomputed from
#! the normal density in checks/test_reference_values.py.
define landing_mixture() : Bool !{} =
    let p <- default_params()
    let dwell = exp(4.3)
    let alone <- Saccades.landing_score[1]([p], [0.0], [4.0], 0.0, dwell, 8.1)
    let mixed <- Saccades.landing_score[2]([p, p], [log(0.25), log(0.75)], [4.0, 11.0], 0.0, dwell, 8.1)
    return abs(alone + 1.5142487130089977) < 1e-12 && abs(mixed + 1.7311162986648847) < 1e-12

test "E-Z Reader's landing law gives a landing likelihood over candidate targets" [numbers=float64] =
    expect landing_mixture()

define padded_fixture() : Bool !{} =
    let p <- default_params()
    let padded : Word[3] = {center = 0.0, letters = [0.0, 2.0, 500.0], present = [true, true, false], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 0.0, return_to_source = 1.0}
    let mean <- familiarity_mean[3](p, padded, 0.0, 0.0)
    let shifted : Word[3] = {center = 7.0, letters = [6.0, 7.0, 8.0], present = [true, true, true], log_frequency = 0.0, predictability = 0.0, integration_mean = 25.0, rapid_failure = 0.0, return_to_source = 1.0}
    let line = [padded, shifted]
    let between <- nearest[2, 3](line, 3.5)
    let right <- nearest[2, 3](line, 3.6)
    return abs(mean - 98.0 * 1.15) < 1e-10 && between == 0 && right == 1

test "padding letters leave the distance unchanged and ties go to the first nearest word" [numbers=float64] =
    expect padded_fixture()
```

## References

- Reichle, E. D., Warren, T., & McConnell, K. (2009). Using E-Z Reader to model the effects of higher level language processing on eye movements during reading. *Psychonomic Bulletin & Review*, 16(1), 1–21. [doi:10.3758/PBR.16.1.1](https://doi.org/10.3758/PBR.16.1.1)
