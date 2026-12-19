---
title: "The E-Z Reader model"
description: "The stages, durations, inputs and saccade targeting of E-Z Reader, with the lexical and landing laws checked at their means."
---

E-Z Reader holds that readers attend to one word at a time, and that moving the eyes and moving attention are separate processes triggered by different stages of recognizing a word. This example simulates version 10 of the model, which adds an account of how difficulty in integrating a word with the sentence leads to regressions ([Reichle et al., 2009](https://doi.org/10.3758/PBR.16.1.1)). It has three parts. This page states the durations of the stages, the inputs and the landing positions of saccades. [The events](ez_reader/events.qvr.md) state how each stage starts the next. [The simulation](ez_reader/simulation.qvr.md) runs the events in order and returns the fixations.

## The stages

Recognition of a word proceeds through a familiarity check ($L_1$) and lexical access ($L_2$).

1. When $L_1$ is complete, the reader begins to program a saccade to the next word. The program has a labile stage ($M_1$), in which a new program can replace it, and a nonlabile stage ($M_2$), in which the saccade can no longer be cancelled.
2. When $L_2$ is complete, the word begins to be integrated with the sentence ($I$), and attention shifts to the next word ($A$), where $L_1$ then begins.

Because attention can reach the next word before the eyes do, a word may be recognized while the eyes are still on the one before it. If this happens during $M_1$, a program to fixate the following word replaces the current one, and the word is skipped.

## Durations

Times are in milliseconds and positions in character spaces. For a word with frequency $f$ per million and predictability $p$, $L_1$ has mean

$$t_1 = \big(\alpha_1 - \alpha_2 \log f - \alpha_3\, p\big)\, \varepsilon^{\bar d},$$

where $\bar d$ is the mean distance of its letters from the gaze, so words seen at a distance are recognized more slowly. With probability $p$, the word is guessed from context, and $L_1$ takes no time. The mean of $L_2$ is $\Delta(\alpha_1 - \alpha_2 \log f - \alpha_3\, p)$, which does not depend on distance. While the preceding word has not been integrated, the context does not yet support a prediction, and $p$ is replaced by zero.

Each duration is drawn from a gamma distribution with the stated mean $\mu$ and standard deviation $0.22\mu$, that is, with shape $1/0.22^2$ and scale $0.22^2 \mu$.

## Inputs

The simulator takes the words of one line in reading order as a tensor of `Word` records. Each word has its center and the positions of its letters. Words differ in length, so the letters are padded to a common number `Letter`, and `present` marks the letters that exist. The mean distance $\bar d$ averages over the present letters only. `log_frequency` is the natural logarithm of $f$. Each word also has a mean integration time, a probability that integration fails, and the probability that a regression after a failure is aimed at the word itself and not the one before it. These are 25 ms, zero, and one in the absence of any particular difficulty. `default_params` gives the lexical and motor parameters on p. 9 of Reichle et al. (2009).

## Saccades

A saccade aimed at distance $\ell$ lands at the center of its target with a systematic and a random error. After a fixation of duration $D$,

$$\text{error} = \pm\,(\Psi - \ell)\, \frac{\Omega_1 - \log D}{\Omega_2} + (\eta_1 + \eta_2\, \ell)\, z, \qquad z \sim \mathcal{N}(0, 1),$$

where the sign is that of the direction of movement. The preferred length is $\Psi = 7$ characters, so short saccades tend to overshoot and long ones to undershoot, and the bias decreases after longer fixations. A landing position belongs to the word with the nearest center, and to the first of two words at the same distance. On landing, the reader may plan a second fixation on the same word, with a probability proportional to the distance from its center.

```qvr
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

export define landing(p : Params, launch : Real, center : Real, dwell : Real, noise : Real) : Real !{} =
    let signed_length = center - launch
    let size = abs(signed_length)
    let direction = select(signed_length < 0.0, -1.0, 1.0)
    let bias = (p.preferred_length - size) * (p.bias_intercept - log(dwell)) / p.bias_divisor
    let error = noise * (p.error_intercept + p.error_slope * size)
    return center + direction * bias + error

export define nearest[Count : Nat, Letter : Nat](words : (Word[Letter])[Fin Count], gaze : Real) : Int !{} =
    let centers = map(words, word -> word.center)
    return argmin(abs(centers - gaze))
```

## Examples

For a one-letter word at the gaze with $\log f = 0$ and $p = 0$, $L_1$ takes 98 ms and $L_2$ 24.5 ms. Two characters away, $L_1$ takes $98 \times 1.15^2 = 129.605$ ms. A padded letter far from the gaze changes neither. A saccade of the preferred length that lands without random error lands at the center of its target.

```qvr
export define fixture_word(center : Real, predicted : Real, failure : Real) : Word[1] !{} =
    return {center = center, letters = [center], present = [true], log_frequency = 0.0, predictability = predicted, integration_mean = 25.0, rapid_failure = failure, return_to_source = 1.0}

define lexical_fixture() : Bool !{} =
    let p <- default_params()
    let w <- fixture_word(0.0, 0.0, 0.0)
    let centered <- familiarity_mean[1](p, w, 0.0, 0.0)
    let eccentric <- familiarity_mean[1](p, w, 2.0, 0.0)
    let access <- access_mean[1](p, w, 0.0)
    let shape <- gamma_shape()
    let hit <- landing(p, 0.0, 7.0, 298.0, 0.0)
    return centered == 98.0 && abs(eccentric - 129.605) < 1e-10 && access == 24.5 && abs(shape * 0.22 * 0.22 - 1.0) < 1e-12 && hit == 7.0

test "lexical stages use different acuity terms and gamma scaling" [numbers=float64] =
    expect lexical_fixture()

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
