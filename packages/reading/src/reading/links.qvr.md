---
title: "Spillover and reader effects"
description: "Lagged spillover predictors that stop at sentence boundaries, and response probabilities averaged over a new reader's random intercept."
---

A regression on reading data must represent the words before the current one, and its prediction for a reader outside the sample must average over readers. This module provides one construction for each need: a matrix of lagged predictors, and the average of a logistic prediction over a normally distributed reader intercept.

## Spillover

[Just et al. (1982, pp. 232–233)](https://doi.org/10.1037/0096-3445.111.2.228) call an effect of the properties of one word on the time spent on later words a spill-over effect, and they report it in two of their three button-pressing conditions, though not in the moving-window condition or in gaze durations. This module assumes that the predictors of earlier words may contribute to the time spent on the current word, and it represents them as lagged columns of a matrix.

Let $x_i$ be a predictor for region $i$, such as its surprisal, and let $s_i$ identify the sentence or trial that contains the region. With regions and lags both counted from zero, `lagged` returns the matrix

$$X_{ik} = \begin{cases} x_{i-k} & i \geq k \text{ and } s_j = s_i \text{ for all } i - k \leq j \leq i\\ 0 & \text{otherwise,} \end{cases}$$

whose first column is the current region's predictor. The zeros ensure that the end of one sentence does not predict reading times at the start of the next. If zero is not a neutral value of the predictor, center the predictor first.

Every region from $i - k$ to $i$ must share the identifier of region $i$. An identifier that recurs after an intervening sentence thus does not carry a predictor across that sentence.

`lagged[Region, Lag](values, segment)` takes the predictors and the identifiers as tensors over the same regions and the number of columns `Lag` as a static dimension. It has no effect and no failure case, and the type checker establishes that the result has one row for each region and one column for each lag. The block below defines it, and its two tests are in the block that ends the module.

```qvr
import std.quadrature as Q

export define lagged[Region : Nat, Lag : Nat](
    values : Real[Fin Region], segment : Int[Fin Region],
) : Real[Fin Region, Fin Lag] !{} =
    let changes = for i : Fin Region. select(int(i) > 0, real(segment[max(0, int(i) - 1)] != segment[i]), 0.0)
    let boundaries = cumsum(changes)
    return for i : Fin Region, k : Fin Lag. select(int(i) >= int(k) && boundaries[max(0, int(i) - int(k))] == boundaries[i], values[max(0, int(i) - int(k))], 0.0)
```

## Averaging over readers

Suppose that the probability of a response depends on a reader's own intercept, with log odds $\mu + b$ and $b \sim \mathcal{N}(0, \sigma^2)$. For a new reader, $b$ is unknown, and the probability of the response is the average

$$\int \operatorname{logit}^{-1}(\mu + \sigma z)\, \phi(z)\, \mathrm{d}z,$$

where $\phi$ is the standard normal density. For $\sigma > 0$ and $\mu \neq 0$, this average is closer to one half than $\operatorname{logit}^{-1}(\mu)$, the probability for a reader whose intercept is zero.

Since the integral has no closed form, `reader_probability(mean, deviation)` approximates it with the nine-point [Gauss–Hermite rule](https://en.wikipedia.org/wiki/Gauss%E2%80%93Hermite_quadrature) of `std.quadrature`, and `reader_probabilities` does so for the means of several regions with a common $\sigma$. Neither function has an effect, and neither checks its arguments.

The average is for one response. The joint probability of several responses from the same new reader is not the product of their averages, since the responses share $b$.

The block below defines both functions and five tests. In the first test, a predictor is carried within each of two sentences but not across them, with every entry of the matrix compared exactly. In the second, the identifiers are $(0, 1, 0)$, and no predictor is carried from the first region to the third. The third test checks that the average is $1/2$ when $\mu = 0$ and that it equals the logistic function when $\sigma = 0$, each to within $10^{-12}$.

A quadrature rule with symmetric nodes and weights that sum to one passes the third test whatever its accuracy, and so the last two tests measure the rule at $\mu = 1$ and $\sigma = 2$. The fourth compares the average with $0.6480238755333352$, the value of an independently constructed nine-point Gauss–Hermite rule, to within $10^{-12}$. The fifth requires the average to be within $5 \times 10^{-4}$ of $0.6477264385258688$, the integral computed by the trapezoidal rule on a fine grid.

The actual error of the nine-point rule at this setting is about $3.0 \times 10^{-4}$, and a rule whose nodes were scaled by $\sqrt 2$ or $1/\sqrt 2$ would miss by about $2.7 \times 10^{-2}$. Both reference values come from `checks/test_reference_values.py`, which computes them with the Python standard library.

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

define recurring_fixture() : Bool !{} =
    let actual <- lagged[3, 3]([2.0, 3.0, 5.0], [0, 1, 0])
    let expected = [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
    return sum(sum(abs(actual - expected))) == 0.0

test "a predictor is not carried across an intervening segment with another identifier" [numbers=float64] =
    expect recurring_fixture()

define reader_fixture() : Bool !{} =
    let centered <- reader_probability(0.0, 1.5)
    let degenerate <- reader_probabilities[2]([0.8, -0.8], 0.0)
    return abs(centered - 0.5) < 1e-12 && abs(degenerate[0] - sigmoid(0.8)) < 1e-12 && abs(degenerate[1] - sigmoid(-0.8)) < 1e-12

test "reader averaging preserves symmetry and recovers the fixed link at zero spread" [numbers=float64] =
    expect reader_fixture()

test "the nine-point rule matches an independently constructed nine-point rule" [numbers=float64] =
    expect reader_probability(1.0, 2.0) == 0.6480238755333352 within 1e-12

test "the nine-point average is within its stated error of the integral" [numbers=float64] =
    expect reader_probability(1.0, 2.0) == 0.6477264385258688 within 5e-4
```

## References

- Just, M. A., Carpenter, P. A., & Woolley, J. D. (1982). Paradigms and processes in reading comprehension. *Journal of Experimental Psychology: General*, 111(2), 228–238. [doi:10.1037/0096-3445.111.2.228](https://doi.org/10.1037/0096-3445.111.2.228)
