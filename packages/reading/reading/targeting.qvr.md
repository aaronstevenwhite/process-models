---
title: "Targeting and landing"
description: "Saccade amplitude bias, SWIFT target selection from word activations, and the landing position density summed over possible targets."
---

A saccade has a target, usually a word, and a landing position that only approximates it. Readers tend to land near the center of words, but they undershoot distant targets and overshoot near ones, and the error varies more at larger distances ([McConkie et al., 1988](https://doi.org/10.1016/0042-6989(88)90137-X)). This module describes the choice of the target and the distribution of the landing position.

## Systematic error

One explanation of the systematic error is that the eyes combine an uncertain estimate of the target's distance with knowledge of the distances that saccades usually cover. If the estimate is $x$ with variance $\sigma_s^2$ and usual distances have mean $\mu$ and variance $\sigma_p^2$, all normal, then the expected distance is

$$\frac{\sigma_p^2\, x + \sigma_s^2\, \mu}{\sigma_p^2 + \sigma_s^2},$$

which is closer to $\mu$ than $x$ is. `bayesian_amplitude` computes it. `launch_bias` instead states the error as a linear function of the launch distance, $b_0 + b_1(\ell - \ell_0)$.

```qvr
import std.math as M

export define bayesian_amplitude(
    sensory : Real, sensory_variance : Real, prior : Real, prior_variance : Real,
) : Real !{} =
    return (sensory * prior_variance + prior * sensory_variance) / (sensory_variance + prior_variance)

export define launch_bias(
    nominal : Real, launch_distance : Real, reference_distance : Real, slope : Real,
) : Real !{} =
    return nominal + slope * (launch_distance - reference_distance)

test "equal precision weights both landing estimates equally" [numbers=float64] =
    expect bayesian_amplitude(2.0, 1.0, 4.0, 1.0) == 3.0 within 1e-12
```

## Target and landing position

In SWIFT ([Engbert et al., 2005](https://doi.org/10.1037/0033-295X.112.4.777); [Seelig et al., 2020](https://doi.org/10.1016/j.jmp.2019.102313)), a word is chosen as the target with a probability that depends on its [activation](activation.qvr.md) $a_i \geq 0$,

$$\pi_i = \frac{a_i^{\gamma}}{\sum_j a_j^{\gamma}}.$$

A large $\gamma$ makes the most activated word nearly certain to be chosen. `target_log_weights` returns $\log \pi_i$. Every word is equally likely if none is activated, and also if $\gamma = 0$.

Let $c_i$ be the center of word $i$ and $d_i$ its distance from the launch position. The landing position is normal, with a shift and a spread that are linear in the distance:

$$x \mid i \sim \mathcal{N}\big(c_i + s_i - \kappa_i d_i,\; (\sigma_i + \rho_i d_i)^2\big).$$

A recording shows where the eyes landed but not where they were aimed, so `landing_log_density` sums over the possible targets,

$$\log p(x) = \log \sum_i \pi_i\, \mathcal{N}\big(x;\, c_i + s_i - \kappa_i d_i,\, (\sigma_i + \rho_i d_i)^2\big).$$

The four parameters are given for each word, since they can depend on the kind of saccade, for instance whether it skips a word or returns to an earlier one.

```qvr
export define target_log_weights[Word : Nat](
    activation : Real[Fin Word], power : Real,
) : Real[Fin Word] !{} =
    let active = activation > 0.0
    let safe = select(active, activation, 1.0)
    let infinity <- M.inf()
    let impossible = -infinity
    if power == 0.0 || sum(real(active)) == 0.0 then
        return log_softmax(0.0 * safe)
    else
        return log_softmax(select(active, power * log(safe), impossible))

export define landing_log_density[Word : Nat](
    activation : Real[Fin Word], power : Real,
    centers : Real[Fin Word], launch : Real, observed : Real,
    shift_intercept : Real[Fin Word], shift_slope : Real[Fin Word],
    spread_intercept : Real[Fin Word], spread_slope : Real[Fin Word],
) : Real !{} =
    let log_weights <- target_log_weights[Word](activation, power)
    let distance = abs(centers - launch)
    let mean = centers + shift_intercept - shift_slope * distance
    let spread = spread_intercept + spread_slope * distance
    let standardized = (observed - mean) / spread
    return logsumexp(log_weights - 0.5 * standardized * standardized - log(spread)) - 0.9189385332046727
```

## References

- Engbert, R., Nuthmann, A., Richter, E. M., & Kliegl, R. (2005). SWIFT: A dynamical model of saccade generation during reading. *Psychological Review*, 112(4), 777–813. [doi:10.1037/0033-295X.112.4.777](https://doi.org/10.1037/0033-295X.112.4.777)
- McConkie, G. W., Kerr, P. W., Reddix, M. D., & Zola, D. (1988). Eye movement control during reading: I. The location of initial eye fixations on words. *Vision Research*, 28(10), 1107–1118. [doi:10.1016/0042-6989(88)90137-X](https://doi.org/10.1016/0042-6989(88)90137-X)
- Seelig, S. A., Rabe, M. M., Malem-Shinitski, N., Risse, S., Reich, S., & Engbert, R. (2020). Bayesian parameter estimation for the SWIFT model of eye-movement control during reading. *Journal of Mathematical Psychology*, 95, 102313. [doi:10.1016/j.jmp.2019.102313](https://doi.org/10.1016/j.jmp.2019.102313)
