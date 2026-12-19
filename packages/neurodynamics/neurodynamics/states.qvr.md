---
title: "Switching states"
description: "Scaled forward algorithm for the log likelihood of a recording under a hidden Markov model of discrete neural states."
---

Some models describe neural activity as a sequence of discrete states, each lasting for some time and producing its own pattern of measurements. Because the states are not observed, the likelihood of a recording sums over every sequence of states. This module computes the sum in a hidden Markov model ([Rabiner, 1989](https://doi.org/10.1109/5.18626)).

Let $\pi$ be the distribution over the first state, $A_{ij}$ the probability of moving from state $i$ to state $j$, and $e_t(j)$ the likelihood of the observation at time $t$ in state $j$. With $S$ states and $T$ times, there are $S^T$ sequences. The forward algorithm avoids enumerating them by carrying the distribution of the current state given the earlier observations. Starting from $q_1 = \pi$,

$$c_t = \sum_j q_t(j)\, e_t(j), \qquad q_{t+1}(j) = \sum_i \frac{q_t(i)\, e_t(i)}{c_t}\, A_{ij}.$$

Each $c_t$ is the probability, or density, of observation $t$ given the earlier ones, so the log likelihood of the recording is $\sum_t \log c_t$. Dividing by $c_t$ at each step avoids forming a product that may underflow in a long recording.

Each row of `likelihoods` gives the vector $e_t$ for one observation, with one column per state. These likelihoods can come from any measurement model. The `fold` carries the prediction $q_t$ and the sum of the log likelihoods of the earlier observations. For an empty recording this sum is zero. If some $c_t$ is zero, then the observations are impossible under the model, and the result is $-\infty$.

```qvr
define forward_step[State : Nat](
    transition : Real[Fin State, Fin State],
    state : {prediction : Real[Fin State], total : Real},
    emission : Real[Fin State],
) : {prediction : Real[Fin State], total : Real} !{} =
    let weighted = state.prediction * emission
    let evidence = sum(weighted)
    if evidence > 0.0 then
        return {prediction = matmul(weighted / evidence, transition), total = state.total + log(evidence)}
    else
        return {prediction = 0.0 * state.prediction, total = log_probability(0.0)}

export define forward_log_likelihood[State : Nat, Time : Nat](
    initial : Real[Fin State], transition : Real[Fin State, Fin State],
    likelihoods : Real[Fin Time, Fin State],
) : Real !{} =
    let start = {prediction = initial, total = 0.0}
    let result <- fold(likelihoods, start, state -> row -> forward_step(transition, state, row))
    return result.total
```

## Example

Let the two states be equally likely at first and persist with probability $0.9$, and let the observations have likelihoods $(0.8, 0.2)$ and then $(0.2, 0.8)$. Summing over the four sequences gives

$$\tfrac12\big(0.8 \cdot 0.9 \cdot 0.2 + 0.8 \cdot 0.1 \cdot 0.8 + 0.2 \cdot 0.1 \cdot 0.2 + 0.2 \cdot 0.9 \cdot 0.8\big) = 0.178.$$

```qvr
define hidden_fixture() : Real !{} =
    let emissions = [[0.8, 0.2], [0.2, 0.8]]
    let evidence <- forward_log_likelihood[2, 2]([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], emissions)
    return exp(evidence)

test "forward evidence equals summation over two-state paths" [numbers=float64] =
    expect hidden_fixture() == 0.178 within 1e-12

define edge_cases() : Bool !{} =
    let initial = [0.5, 0.5]
    let transition = [[0.9, 0.1], [0.1, 0.9]]
    let empty = for t : Fin 0, j : Fin 2. 0.0
    let nothing <- forward_log_likelihood[2, 0](initial, transition, empty)
    let impossible <- forward_log_likelihood[2, 3](initial, transition, [[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    return nothing == 0.0 && impossible == log_probability(0.0)

test "empty recordings have unit likelihood and an impossible observation gives zero likelihood" [numbers=float64] =
    expect edge_cases()

define two_observations(p : Real, a : Real, b : Real) : Real !{} =
    let transition = [[a, 1.0 - a], [b, 1.0 - b]]
    let evidence <- forward_log_likelihood[2, 2]([p, 1.0 - p], transition, [[0.8, 0.2], [0.2, 0.8]])
    return exp(evidence)

property "scaling preserves the sum over the four paths" [numbers=float64] forall (p : Real in [0, 0.5, 1], a : Real in [0, 0.5, 1], b : Real in [0, 0.5, 1]) =
    let first = p * 0.8 * (a * 0.2 + (1.0 - a) * 0.8)
    let second = (1.0 - p) * 0.2 * (b * 0.2 + (1.0 - b) * 0.8)
    expect two_observations(p, a, b) == first + second within 1e-12
```

## References

- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2), 257–286. [doi:10.1109/5.18626](https://doi.org/10.1109/5.18626)
