---
title: "Targeting and landing"
description: "Saccade amplitude bias, SWIFT target selection from word activations, and the landing position density summed over possible targets."
---

A saccade has a target, usually a word, and a landing position that only approximates it. Readers tend to land near the center of words, but they undershoot distant targets and overshoot near ones, and the error varies more at larger distances ([McConkie et al., 1988](https://doi.org/10.1016/0042-6989(88)90137-X)). This module describes the systematic part of that error, the choice of the target, and the distribution of the landing position.

## Systematic error

One explanation of the systematic error is that the eyes combine an uncertain estimate of the target's distance with knowledge of the distances that saccades usually cover ([Engbert & Krügel, 2010](https://doi.org/10.1177/0956797610362060)). If the estimate is $x$ with variance $\sigma_s^2$ and usual distances have mean $\mu$ and variance $\sigma_p^2$, all normal, then the expected distance given the estimate is

$$\frac{\sigma_p^2\, x + \sigma_s^2\, \mu}{\sigma_p^2 + \sigma_s^2},$$

which lies between $x$ and $\mu$ and is closer to $\mu$ the less precise the estimate is. `bayesian_amplitude` computes it, with the arguments in the order $x$, $\sigma_s^2$, $\mu$, $\sigma_p^2$. At least one of the two variances must be positive.

`launch_bias` instead states the error as a linear function of the launch distance $\ell$, that is, $b_0 + b_1(\ell - \ell_0)$ for an error $b_0$ at the reference distance $\ell_0$. The caller chooses the sign of the slope $b_1$.

The test in the fence below gives both sources the same variance and checks that the expected distance is the midpoint of 2 and 4. Since the variances are equal, that test would also pass if the two weights were exchanged. The second test thus gives the sensory estimate a variance of 1 and the prior a variance of 3, for which the expected distance is $2.5$, and the third checks that a sensory estimate with zero variance is returned unchanged. The fourth checks `launch_bias` at one point, where a launch distance two characters beyond the preferred one, with intercept $0.5$ and slope $-0.2$, gives a bias of $0.1$.

```qvr
import std.weights as weights
import reading as R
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

test "the more precise source receives the larger weight" [numbers=float64] =
    expect bayesian_amplitude(2.0, 1.0, 4.0, 3.0) == 2.5 within 1e-12

test "an exact sensory estimate is returned unchanged" [numbers=float64] =
    expect bayesian_amplitude(2.0, 0.0, 4.0, 3.0) == 2.0 within 1e-12

test "the launch bias is linear in the launch distance" [numbers=float64] =
    expect launch_bias(0.5, 7.0, 5.0, -0.2) == 0.1 within 1e-12
```

## Target and landing position

In SWIFT ([Engbert et al., 2005](https://doi.org/10.1037/0033-295X.112.4.777)), a word is chosen as the target with a probability that depends on its [activation](activation.qvr.md) $a_i \geq 0$. We follow the statement of the rule in [Seelig et al. (2020, §2.1, eq. 6)](https://doi.org/10.1016/j.jmp.2019.102313),

$$\pi_i = \frac{a_i^{\gamma}}{\sum_j a_j^{\gamma}}.$$

A large $\gamma$ makes the most activated word nearly certain to be chosen. `target_log_weights` returns $\log \pi_i$ for $\gamma \geq 0$, which is $-\infty$ for a word without activation when some other word has one. Every word is equally likely if none is activated, and also if $\gamma = 0$. An activation that is not positive is treated as zero.

Let $c_i$ be the center of word $i$ and $d_i = |c_i - \ell|$ its distance from the launch position $\ell$. Given the target, the landing position is normal, with a shift and a spread that are linear in the distance (Seelig et al., 2020, §2.5, eqs. 15 to 17, who follow McConkie et al., 1988):

$$x \mid i \sim \mathcal{N}\big(c_i + s_i - \kappa_i d_i,\; (\sigma_i + \rho_i d_i)^2\big).$$

A recording shows where the eyes landed but not where they were aimed, so `landing_log_density` sums over the possible targets (Seelig et al., 2020, §3.1, eq. 20),

$$\log p(x) = \log \sum_i \pi_i\, \mathcal{N}\big(x;\, c_i + s_i - \kappa_i d_i,\, (\sigma_i + \rho_i d_i)^2\big).$$

The four parameters are given for each word, since they can depend on the kind of saccade, for instance whether it skips a word or returns to an earlier one. The distance $d_i$ is unsigned, and so a positive $\kappa_i$ moves the mean toward smaller positions whichever way the saccade goes. For a saccade toward smaller positions, as in a regression in left-to-right text, an undershoot thus needs a negative $\kappa_i$. Every spread $\sigma_i + \rho_i d_i$ must be positive.

The two tests in the fence below check the landing density. With one target centered at 4, a launch from 0, and a shift of $0.5 + 0.25d$ and a spread of $1 + 0.25d$ at launch distance $d$, a landing at $5.5$ lies one spread from the shifted center, and its log density is $-\tfrac12 - \log 2 - \tfrac12 \log 2\pi$. With two targets of unequal weights and spreads, the log density is $-1.911415018302467$, which `checks/test_reference_values.py` computes independently. [The SWIFT example](examples/swift.qvr.md) checks the target probabilities for one vector of activations.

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
    let parameters : LinearLanding[Fin Word] = for k : Fin Word. {shift_intercept = shift_intercept[k], shift_slope = shift_slope[k], spread_intercept = spread_intercept[k], spread_slope = spread_slope[k]}
    SwiftLandings.landing_score[Word](parameters, log_weights, centers, launch, 0.0, observed)

object Landing : FinSet 1

#! A law of the landing position of a saccade launched from `launch` at the
#! word centered at `center`, after a fixation of duration `dwell`.
export signature LandingLaw
    family Params : Type
    define law(p : Params, launch : Real, center : Real, dwell : Real) : Sampleable[Real] !{}

export record LinearLanding {shift_intercept : Real, shift_slope : Real, spread_intercept : Real, spread_slope : Real}

#! SWIFT's landing law: normal about the target center, with a shift and a
#! spread that are linear in the launch distance. It does not use the dwell.
export module Swift : LandingLaw
    export family Params : Type = LinearLanding
    export define law(p : Params, launch : Real, center : Real, dwell : Real) : Sampleable[Real] !{} =
        let distance = abs(center - launch)
        return Normal(loc=center + p.shift_intercept - p.shift_slope * distance, scale=p.spread_intercept + p.spread_slope * distance)

#! The landing position under any landing law: the target is one of the
#! candidate words, drawn by its log weight and summed out, and the landing
#! position is scored by the law of the word aimed at, with that word's
#! parameters. The block scores each word's log density, computed before
#! it, since a summed block cannot hold a law value of a module parameter
#! (code-fixes c13).
export module Landings(L : LandingLaw)
    export program landing[Word : Nat](
        parameters : (L.Params)[Fin Word], log_weights : Real[Fin Word], centers : Real[Fin Word],
        launch : Real, dwell : Real, observed : Real,
    ) : Landing -> Landing
        let densities <- landing_densities(parameters, centers, launch, dwell, observed)
        marginalize target : Word <- Categorical(logits=log_weights)
            score landed = densities[target]
        return observed

    define landing_density(p : L.Params, launch : Real, center : Real, dwell : Real, observed : Real) : Real !{} =
        let law <- L.law(p, launch, center, dwell)
        return weight_value(log_prob(law, observed))

    define landing_densities[Word : Nat](
        parameters : (L.Params)[Fin Word], centers : Real[Fin Word], launch : Real, dwell : Real, observed : Real,
    ) : Real[Fin Word] !{} =
        traverse(for k : Fin Word. k, k -> landing_density(parameters[k], launch, centers[k], dwell, observed))

    export define landing_score[Word : Nat](
        parameters : (L.Params)[Fin Word], log_weights : Real[Fin Word], centers : Real[Fin Word],
        launch : Real, dwell : Real, observed : Real,
    ) : Real !{} =
        let run <- weighed[Word](parameters, log_weights, centers, launch, dwell, observed)
        return weight_value(run[1])

    define weighed[Word : Nat](
        parameters : (L.Params)[Fin Word], log_weights : Real[Fin Word], centers : Real[Fin Word],
        launch : Real, dwell : Real, observed : Real,
    ) : Real * LogWeight !{} =
        handle score with weights.weigh in
            landing[Word](parameters, log_weights, centers, launch, dwell, observed)

export module SwiftLandings = Landings(Swift)

define one_target() : Bool !{} =
    let density <- landing_log_density[1]([1.0], 1.0, [4.0], 0.0, 5.5, [0.5], [0.25], [1.0], [0.25])
    return abs(density - (-0.5 - log(2.0) - 0.9189385332046727)) < 1e-12

define two_targets() : Real !{} =
    landing_log_density[2]([1.0, 2.0], 1.0, [0.0, 6.0], 2.0, 2.0, [0.5, -0.5], [0.25, 0.5], [1.0, 0.5], [0.5, 0.25])

test "one target gives the normal log density with distance-dependent shift and spread" [numbers=float64] =
    expect one_target()

test "two targets with unequal spreads give the weighted mixture density" [numbers=float64] =
    expect two_targets() == -1.911415018302467 within 1e-12
```

```qvr
define mixture_law(observed : Int, launch : Int, power : Int, third : Int) : Bool !{} =
    let activation = [1.0, 2.0, 0.5 * real(third)]
    let centers = [0.0, 6.0, 9.0]
    let shift_intercept = [0.5, -0.5, 0.25]
    let shift_slope = [0.25, 0.5, 0.125]
    let spread_intercept = [1.0, 0.5, 0.75]
    let spread_slope = [0.5, 0.25, 0.125]
    let at = real(observed)
    let from = real(launch)
    let density <- landing_log_density[3](activation, real(power), centers, from, at, shift_intercept, shift_slope, spread_intercept, spread_slope)
    let log_weights <- target_log_weights[3](activation, real(power))
    let distance = abs(centers - from)
    let mean = centers + shift_intercept - shift_slope * distance
    let spread = spread_intercept + spread_slope * distance
    let standardized = (at - mean) / spread
    let closed = logsumexp(log_weights - 0.5 * standardized * standardized - log(spread)) - 0.9189385332046727
    return abs(density - closed) < 1e-12

property "the marginalized landing program has the weighted normal mixture density" [numbers=float64] forall (observed : Int in [-2, 3, 7, 12], launch : Int in [0, 5], power : Int in [0, 1, 2], third : Int in [0, 1]) =
    expect mixture_law(observed, launch, power, third)
```

## References

- Engbert, R., & Krügel, A. (2010). Readers use Bayesian estimation for eye movement control. *Psychological Science*, 21(3), 366–371. [doi:10.1177/0956797610362060](https://doi.org/10.1177/0956797610362060)
- Engbert, R., Nuthmann, A., Richter, E. M., & Kliegl, R. (2005). SWIFT: A dynamical model of saccade generation during reading. *Psychological Review*, 112(4), 777–813. [doi:10.1037/0033-295X.112.4.777](https://doi.org/10.1037/0033-295X.112.4.777)
- McConkie, G. W., Kerr, P. W., Reddix, M. D., & Zola, D. (1988). Eye movement control during reading: I. The location of initial eye fixations on words. *Vision Research*, 28(10), 1107–1118. [doi:10.1016/0042-6989(88)90137-X](https://doi.org/10.1016/0042-6989(88)90137-X)
- Seelig, S. A., Rabe, M. M., Malem-Shinitski, N., Risse, S., Reich, S., & Engbert, R. (2020). Bayesian parameter estimation for the SWIFT model of eye-movement control during reading. *Journal of Mathematical Psychology*, 95, 102313. [doi:10.1016/j.jmp.2019.102313](https://doi.org/10.1016/j.jmp.2019.102313)
