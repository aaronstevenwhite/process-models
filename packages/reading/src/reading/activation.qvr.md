---
title: "Visual processing and word activation"
description: "SWIFT processing rates across an asymmetric visual field, frequency-dependent activation ceilings, and the inhibited rate of the saccade timer."
---

A model of eye-movement control must say how fast each word is processed during a fixation and how the fixated word delays the next saccade. In the SWIFT model of reading ([Engbert et al., 2005](https://doi.org/10.1037/0033-295X.112.4.777)), several words are processed at once, each at a rate that depends on its distance from the point of gaze. The activation of a word rises and falls as it is processed, and it determines where the eyes move.

This module gives the processing rates of letters and words, the maximal activation of a word and the rate of the timer that triggers saccades, each in the form in which [Seelig et al. (2020)](https://doi.org/10.1016/j.jmp.2019.102313) state it. The section and equation numbers that we cite are those of the preprint of that paper ([arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)).

## Processing across the visual field

Let $\epsilon$ be the position of a letter relative to the gaze, negative to the left, and let the visual field extend $\delta_L$ letters to the left and $\delta_R$ to the right. The letter is processed at the rate ([Seelig et al., 2020, §2.3, Eqs. 10 and 11](https://doi.org/10.1016/j.jmp.2019.102313))

$$
\lambda(\epsilon) = \frac{3}{2(\delta_L + \delta_R)}\, \max\Big(0,\; 1 - \frac{\epsilon^2}{\delta^2}\Big), \qquad
\delta = \begin{cases} \delta_L & \epsilon < 0\\ \delta_R & \epsilon \geq 0,\end{cases}
$$

whose integral over the field is one. In reading from left to right, the field usually extends further to the right. The two extents are spatial, so that for right-to-left text the larger one is on the left.

`character_rate(eccentricity, left, right)` returns $\lambda$ at the eccentricity $\epsilon$ for the extents $\delta_L$ and $\delta_R$, which must both be positive.

A word of $M$ letters is processed at the rate $M^{-\eta} \sum_j \lambda(\epsilon_j)$, where the exponent $\eta$ sets how much longer words are penalized ([Seelig et al., 2020, §2.4, Eq. 12](https://doi.org/10.1016/j.jmp.2019.102313)). `word_rates` gives the rates of all words from a table of letter positions padded to a common length, in which `present` marks the actual letters. It subtracts `gaze` from each position to obtain the eccentricity, and so the positions and the gaze must be measured from the same origin, in letters.

A padded entry adds nothing to the sum and is not counted in $M$, and a word with no present letter is given a rate of zero. The type checker establishes that the table and the mask have the same two extents and that the result has one rate for each word.

## Frequency and the timer

The maximal activation of word $n$ is lower for frequent words, which need less processing ([Seelig et al., 2020, §2.4, Eq. 13](https://doi.org/10.1016/j.jmp.2019.102313), where it is written $D_i$),

$$\alpha_n = \alpha \Big(1 - \beta\, \frac{\log f_n}{\log f_{\max}}\Big).$$

`activation_ceiling` computes it from the logarithms of the frequencies, and so the logarithm of the largest frequency must not be zero.

A timer, which advances through a fixed number of steps at random times, triggers the saccades, and `timer_rate` gives the rate of each step ([Seelig et al., 2020, §2.2, Eq. 9](https://doi.org/10.1016/j.jmp.2019.102313)),

$$\frac{s}{\tau}\, \Big(1 + h\, \frac{a}{\alpha}\Big)^{-1},$$

where $s$ is the number of steps, $\tau$ the mean interval between saccades without inhibition, and $a$ the activation of the fixated word. The rate is in events per unit of $\tau$. A word that is difficult, and thus highly activated, delays the next saccade by an amount that depends on $h$. Seelig et al. write $N_t$ for $s$ and $t_{\mathrm{sac}}$ for $\tau$.

None of the four functions has an effect, and none checks its arguments. The first test in this module checks `activation_ceiling` for two words, where the more frequent word has the lower ceiling. The second checks that `word_rates` gives a one-letter word at the gaze the rate $\lambda(0) = 0.375$ when both extents are 2, and gives a word with no present letter the rate zero. [The SWIFT example](examples/swift.qvr.md) checks `character_rate` at the gaze and outside the field, `word_rates` on a padded table, and `timer_rate` at one setting.

The block below defines the four functions and the two tests, together with the private `letter_rates`, which applies `character_rate` to the letters of one word and which `word_rates` applies in turn to every word.

The block below defines the four functions and the test, together with the private `letter_rates`, which applies `character_rate` to the letters of one word and which `word_rates` applies in turn to every word.

```qvr
export define character_rate(
    eccentricity : Real, left : Real, right : Real,
) : Real !{} =
    let width = select(eccentricity < 0.0, left, right)
    let relative = eccentricity / width
    return 1.5 * max(0.0, 1.0 - relative * relative) / (left + right)

export define word_rates[Word : Nat, Letter : Nat](
    characters : Real[Fin Word, Fin Letter], present : Bool[Fin Word, Fin Letter],
    gaze : Real, left : Real, right : Real, length_exponent : Real,
) : Real[Fin Word] !{} =
    let profile <- traverse(characters, letters -> letter_rates(letters, gaze, left, right))
    let counts = sum(real(present), axis=1)
    let lettered = counts > 0.0
    return select(lettered, sum(select(present, profile, 0.0), axis=1) / pow(select(lettered, counts, 1.0), length_exponent), 0.0)

define letter_rates[Letter : Nat](letters : Real[Fin Letter], gaze : Real, left : Real, right : Real) : Real[Fin Letter] !{} =
    traverse(letters, letter -> character_rate(letter - gaze, left, right))

export define activation_ceiling[Word : Nat](
    log_frequency : Real[Fin Word], max_log_frequency : Real,
    baseline : Real, slope : Real,
) : Real[Fin Word] !{} =
    return baseline * (1.0 - slope * log_frequency / max_log_frequency)

export define timer_rate(
    steps : Int, mean_uninhibited : Real, activation : Real, baseline : Real, inhibition : Real,
) : Real !{} =
    return real(steps) / mean_uninhibited / (1.0 + inhibition * activation / baseline)

define ceiling_fixture() : Bool !{} =
    let ceilings <- activation_ceiling[2]([0.0, 2.0], 4.0, 50.0, 0.75)
    return sum(abs(ceilings - [50.0, 31.25])) < 1e-12

test "frequent words have a lower activation ceiling" [numbers=float64] =
    expect ceiling_fixture()

#! A word with no present letter has nothing to process and a rate of
#! zero, beside a one-letter word at the gaze with the foveal rate.
define empty_word_fixture() : Bool !{} =
    let rates <- word_rates[2, 1]([[0.0], [0.0]], [[true], [false]], 0.0, 2.0, 2.0, 0.5)
    return rates[0] == 0.375 && rates[1] == 0.0

test "a word with no letters is processed at rate zero" [numbers=float64] =
    expect empty_word_fixture()
```

## References

- Engbert, R., Nuthmann, A., Richter, E. M., & Kliegl, R. (2005). SWIFT: A dynamical model of saccade generation during reading. *Psychological Review*, 112(4), 777–813. [doi:10.1037/0033-295X.112.4.777](https://doi.org/10.1037/0033-295X.112.4.777)
- Seelig, S. A., Rabe, M. M., Malem-Shinitski, N., Risse, S., Reich, S., & Engbert, R. (2020). Bayesian parameter estimation for the SWIFT model of eye-movement control during reading. *Journal of Mathematical Psychology*, 95, 102313. [doi:10.1016/j.jmp.2019.102313](https://doi.org/10.1016/j.jmp.2019.102313) Preprint: [arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)
