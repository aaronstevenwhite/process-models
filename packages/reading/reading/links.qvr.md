---
title: "Spillover and reader effects"
description: "Lagged spillover predictors that stop at sentence boundaries, and response probabilities averaged over a new reader's random intercept."
---

This module provides two constructions that regressions on reading data often need: predictors from earlier words, and predictions for a reader who was not in the sample.

## Spillover

The time spent on a word depends in part on the words before it, because their processing continues after the reader has moved on ([Just et al., 1982](https://doi.org/10.1037/0096-3445.111.2.228)). Let $x_i$ be a predictor for region $i$, such as its surprisal, and let $s_i$ identify the sentence or trial. `lagged` returns the matrix

$$X_{ik} = \begin{cases} x_{i-k} & i \geq k \text{ and } s_{i-k} = s_i\\ 0 & \text{otherwise,} \end{cases}$$

whose first column is the current region's predictor. The zeros ensure that the end of one sentence does not predict reading times at the start of the next. If zero is not a neutral value of the predictor, the predictor should be centered first.

```qvr
import std.quadrature as Q

export define lagged[Region : Nat, Lag : Nat](
    values : Real[Fin Region], segment : Int[Fin Region],
) : Real[Fin Region, Fin Lag] !{} =
    return for i : Fin Region, k : Fin Lag. select(int(i) >= int(k) && segment[i] == segment[max(0, int(i) - int(k))], values[max(0, int(i) - int(k))], 0.0)
```

## Averaging over readers

Suppose that the probability of a response depends on a reader's own intercept, with log odds $\mu + b$ and $b \sim \mathcal{N}(0, \sigma^2)$. For a new reader, $b$ is unknown, and the probability of the response is the average

$$\int \operatorname{logit}^{-1}(\mu + \sigma z)\, \phi(z)\, \mathrm{d}z,$$

where $\phi$ is the standard normal density. This is closer to one half than $\operatorname{logit}^{-1}(\mu)$, the probability for a typical reader. `reader_probability` computes it with a nine-point Gauss–Hermite rule, and `reader_probabilities` does so for several regions. The average is for one response. The joint probability of several responses from the same new reader is not the product of their averages, since the responses share $b$.

In the examples, a predictor is carried within each of two sentences but not across them. The average probability is $1/2$ when $\mu = 0$, and it equals the ordinary logistic function when $\sigma = 0$.

```qvr
export define reader_probability(mean : Real, deviation : Real) : Real !{} =
    Q.logistic_normal_mean[9](mean, deviation)

export define reader_probabilities[Region : Nat](means : Real[Fin Region], deviation : Real) : Real[Fin Region] !{} =
    traverse(means, mean -> reader_probability(mean, deviation))

define segments_fixture() : Bool !{} =
    let actual <- lagged[4, 3]([2.0, 3.0, 5.0, 7.0], [0, 0, 1, 1])
    let expected = [[2.0, 0.0, 0.0], [3.0, 2.0, 0.0], [5.0, 0.0, 0.0], [7.0, 5.0, 0.0]]
    return sum(sum(abs(actual - expected))) == 0.0

test "a new segment starts with no prior predictors" [numbers=float64] =
    expect segments_fixture()

define reader_fixture() : Bool !{} =
    let centered <- reader_probability(0.0, 1.5)
    let degenerate <- reader_probabilities[2]([0.8, -0.8], 0.0)
    return abs(centered - 0.5) < 1e-12 && abs(degenerate[0] - sigmoid(0.8)) < 1e-12 && abs(degenerate[1] - sigmoid(-0.8)) < 1e-12

test "reader averaging preserves symmetry and recovers the fixed link at zero spread" [numbers=float64] =
    expect reader_fixture()
```

## References

- Just, M. A., Carpenter, P. A., & Woolley, J. D. (1982). Paradigms and processes in reading comprehension. *Journal of Experimental Psychology: General*, 111(2), 228–238. [doi:10.1037/0096-3445.111.2.228](https://doi.org/10.1037/0096-3445.111.2.228)
