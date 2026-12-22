---
title: "Switching states"
description: "Scaled forward algorithm for the log likelihood of a recording under a hidden Markov model of discrete neural states."
---

Some models of a recording hold that neural activity moves among a small number of discrete states, each lasting for some time and producing its own pattern of measurements. Because the states are not observed, the likelihood of a recording under such a model sums over every sequence of states. This module computes that sum for a hidden Markov model with the forward algorithm, as presented by [Rabiner (1989)](https://doi.org/10.1109/5.18626).

## The scaled forward recursion

Let $\pi$ be the distribution over the first state, $A_{ij}$ the probability of moving from state $i$ to state $j$, and $e_t(j)$ the likelihood of the observation at time $t$ in state $j$. With $S$ states and $T$ times, there are $S^T$ sequences. The forward algorithm avoids enumerating them by carrying the distribution $q_t$ of the current state given the earlier observations. Starting from $q_1 = \pi$,

$$c_t = \sum_j q_t(j)\, e_t(j), \qquad q_{t+1}(j) = \sum_i \frac{q_t(i)\, e_t(i)}{c_t}\, A_{ij}.$$

Each $c_t$ is the probability, or density, of observation $t$ given the earlier ones, and so the log likelihood of the recording is $\sum_t \log c_t$. Dividing by $c_t$ at each step avoids forming a product over the whole recording, which may underflow when the recording is long.

## The exported function

`forward_log_likelihood[State, Time]` takes $\pi$ as `initial`, $A$ as `transition`, and a matrix `likelihoods` whose row $t$ is the vector $e_t$, with one column per state. It returns $\sum_t \log c_t$ and has no effects. The likelihoods can come from any measurement model, since the function never inspects an observation itself.

The type checker establishes that the three arguments agree on the number of states and that `likelihoods` has one row per time. It does not establish that `initial` and the rows of `transition` are probability vectors or that the likelihoods are nonnegative, and the function checks none of these.

Two boundary cases have defined results. For an empty recording, the sum is zero. If some $c_t$ is zero, the observations are impossible under the model, and the result is $-\infty$. The step returns $-\infty$ whenever $c_t$ is not positive, and so an invalid negative likelihood that makes $c_t$ negative produces $-\infty$ as well.

The block below defines the private step and the exported function. The `fold` carries the prediction $q_t$ and the sum of the log likelihoods of the earlier observations.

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

The block below contains three checks. The first compares the exponential of the forward result with $0.178$ to within $10^{-12}$. The second checks the two boundary cases: a recording with no observations, and a recording of three observations whose second has likelihood zero in both states.

The third is a property over 27 models, which enumerates the values $0$, $0.5$, and $1$ for the initial probability of the first state and for the two transition probabilities into it. For each model, it compares the forward result with the explicit sum over the four sequences to within $10^{-12}$. These models include deterministic transitions, but they all have two states and two observations with positive likelihoods, and so the property does not address the long recordings for which the scaling is needed.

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

```qvr
object SwitchState : FinSet 2
object Symbol : FinSet 2
object Recording : Real 1

handler weigh[A : Type] for Score : A -> A * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    add(w : LogWeight) resumes 1 =>
        resume() with (total + weight_value(w))

program switch_step(symbol, z_prev) : Symbol * SwitchState -> SwitchState
    marginalize z : SwitchState <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
    return z

define switching_chain = scan(switch_step, init=start)

export program switching(start : Real[Fin 2], transition : Real[Fin 2, Fin 2], emission : Real[Fin 2, Fin 2]) : Symbol -> Recording
    let path <- apply switching_chain [transition, emission, start]
    let total = sum(start)
    return total

define switching_weight[Time : Nat](symbols : Int[Fin Time], start : Real[Fin 2], transition : Real[Fin 2, Fin 2], emission : Real[Fin 2, Fin 2]) : Real * Real !{} =
    handle score with weigh[Real](0.0) in
        switching(symbols, start, transition, emission)

export define two_state_evidence[Time : Nat](
    symbols : Int[Fin Time], start : Real[Fin 2], transition : Real[Fin 2, Fin 2], emission : Real[Fin 2, Fin 2],
) : Real !{} =
    let run <- switching_weight[Time](symbols, start, transition, emission)
    return run[1]

define chain_agrees(p : Real, a : Real, b : Real) : Bool !{} =
    let start = [p, 1.0 - p]
    let transition = [[a, 1.0 - a], [b, 1.0 - b]]
    let emission = [[0.8, 0.2], [0.2, 0.8]]
    let first = matmul(start, transition)
    let chain <- two_state_evidence[2]([0, 1], start, transition, emission)
    let forward <- forward_log_likelihood[2, 2](first, transition, [[0.8, 0.2], [0.2, 0.8]])
    return abs(exp(chain) - exp(forward)) < 1e-12

property "the marginalized chain's evidence is the forward recursion's" [numbers=float64] forall (p : Real in [0, 0.5, 1], a : Real in [0, 0.5, 1], b : Real in [0, 0.5, 1]) =
    expect chain_agrees(p, a, b)

define chain_fixture() : Real !{} =
    let evidence <- two_state_evidence[2]([0, 1], [0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], [[0.8, 0.2], [0.2, 0.8]])
    return exp(evidence)

test "the chain gives the evidence of the two-path example" [numbers=float64] =
    expect chain_fixture() == 0.178 within 1e-12
```

## References

- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2), 257–286. [doi:10.1109/5.18626](https://doi.org/10.1109/5.18626)
