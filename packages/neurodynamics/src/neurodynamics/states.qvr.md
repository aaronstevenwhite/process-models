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
import std.data as D
import std.math as M
import std.weights as weights

#! The one-point object: a program into it has one value, and what it
#! says of a recording is the weight it puts on it.
object Recording : FinSet 1

#! Why a recording is refused. `InvalidInitial`: an entry of `initial` is
#! negative or not a finite number, or the entries total zero.
#! `InvalidTransition`: the same of an entry or of a row of `transition`,
#! whether or not the chain can reach that row's state.
#! `InvalidLikelihoods`: an entry of the likelihood table is negative or not
#! a finite number. `InvalidEmission`: an entry or a row of the emission
#! matrix of `switching_log_likelihood` is as `InvalidTransition` describes.
#! `InvalidSymbol(t, k)`: the symbol `k` at time `t` of the recording given
#! to `switching_log_likelihood` is not one of `0, ..., K - 1`, and `t` is
#! the first such time.
export family ChainProblem : Type
    constructor InvalidInitial : ChainProblem
    constructor InvalidTransition : ChainProblem
    constructor InvalidLikelihoods : ChainProblem
    constructor InvalidEmission : ChainProblem
    constructor InvalidSymbol : Int * Int -> ChainProblem

#! The chain over a recording of per-state likelihoods: at time `t` the
#! state moves from `z_prev` by row `z_prev` of `moves[t]` and the row
#! `likelihoods[t]` adds the factor e_t(z) as a score. Summing the state
#! out at each time is the forward recursion, normalized at each step.
program likelihood_step[Time : Nat, S : Nat](t, z_prev) : Time * S -> S
    let row = likelihoods[t]
    let move = moves[t, z_prev]
    marginalize z : S <- Categorical(probs=move)
        score evidence_of_row = log(row[z])
    return z

define likelihood_chain = scan(likelihood_step, init=start)

#! A program into the one-point object `Recording`: the chain draws the
#! state at each time and sums it out, so the program's one value carries
#! nothing and its weight is the likelihood of the recording.
program likelihood_switching[S : Nat, Time : Nat](
    start : Real[Fin S], moves : Real[Fin Time, Fin S, Fin S], likelihoods : Real[Fin Time, Fin S],
) : Time -> Recording
    let path <- apply likelihood_chain [moves, likelihoods, start]
    let point = 0
    return point

define moved_weight[S : Nat, Time : Nat](
    start : Real[Fin S], moves : Real[Fin Time, Fin S, Fin S], likelihoods : Real[Fin Time, Fin S],
) : Int * LogWeight !{} =
    let order = for t : Fin Time. int(t)
    handle score with weights.weigh in
        likelihood_switching[S, Time, Time](order, start, moves, likelihoods)

#! The number of faults that keep `weights` from being a weighting: each
#! entry that is negative or not a finite number, and one more if the
#! entries total zero.
define weight_faults[S : Nat](weights : Real[Fin S]) : Real !{} =
    let infinity <- M.inf()
    return sum(1.0 - real(weights >= 0.0 && weights < infinity)) + (1.0 - real(sum(weights) > 0.0))

#! The faults of `weight_faults` summed over the rows of `rows`.
define row_faults[R : Nat, S : Nat](rows : Real[Fin R, Fin S]) : Real !{} =
    let infinity <- M.inf()
    let totals = matmul(rows, for j : Fin S. 1.0)
    return sum(sum(1.0 - real(rows >= 0.0 && rows < infinity))) + sum(1.0 - real(totals > 0.0))

#! The first argument that is no weighting of the states, in the order of
#! the arguments: `start` and each row of `transition` need entries that
#! are finite and not negative with a positive total, and the likelihoods
#! need entries that are finite and not negative. Zero likelihoods are
#! valid: a row of zero likelihoods gives minus infinity.
define refusal[S : Nat, Time : Nat](
    start : Real[Fin S], transition : Real[Fin S, Fin S], likelihoods : Real[Fin Time, Fin S],
) : D.Option[ChainProblem] !{} =
    let infinity <- M.inf()
    let bad_start <- weight_faults[S](start)
    let bad_transition <- row_faults[S, S](transition)
    let bad_likelihoods = sum(sum(1.0 - real(likelihoods >= 0.0 && likelihoods < infinity)))
    if bad_start > 0.0 then
        return D.Some(InvalidInitial)
    else
        if bad_transition > 0.0 then
            return D.Some(InvalidTransition)
        else
            if bad_likelihoods > 0.0 then
                return D.Some(InvalidLikelihoods)
            else
                return D.None

#! The log evidence of the chain from `start` under the moves `moves`, once
#! `start`, `transition` and `likelihoods` are checked.
define moved_log_likelihood[S : Nat, Time : Nat](
    start : Real[Fin S], transition : Real[Fin S, Fin S], moves : Real[Fin Time, Fin S, Fin S], likelihoods : Real[Fin Time, Fin S],
) : D.Result[ChainProblem, Real] !{} =
    let problem <- refusal[S, Time](start, transition, likelihoods)
    case problem
        D.Some(found) =>
            return D.Err(found)
        D.None =>
            let run <- moved_weight[S, Time](start, moves, likelihoods)
            return D.Ok(weight_value(run[1]))

#! The chain whose state at the first row is distributed as `initial`: the
#! first move is the identity and every later move is `transition`.
#! `initial` and each row of `transition` are weights, each normalized to a
#! distribution by its total, and the result is the log likelihood of the
#! recording under the chain of the normalized weights. The likelihoods are
#! not normalized. The observations enter only through the likelihood
#! table, so no observation indexes a row here; `switching_log_likelihood`
#! is the entry whose symbols do.
export define forward_log_likelihood[State : Nat, Time : Nat](
    initial : Real[Fin State], transition : Real[Fin State, Fin State],
    likelihoods : Real[Fin Time, Fin State],
) : D.Result[ChainProblem, Real] !{} =
    let moves = for t : Fin Time, i : Fin State, j : Fin State. select(int(t) == 0, select(int(i) == int(j), 1.0, 0.0), transition[i, j])
    moved_log_likelihood[State, Time](initial, transition, moves, likelihoods)
```

## Example

Let the two states be equally likely at first and persist with probability $0.9$, and let the observations have likelihoods $(0.8, 0.2)$ and then $(0.2, 0.8)$. Summing over the four sequences gives

$$\tfrac12\big(0.8 \cdot 0.9 \cdot 0.2 + 0.8 \cdot 0.1 \cdot 0.8 + 0.2 \cdot 0.1 \cdot 0.2 + 0.2 \cdot 0.9 \cdot 0.8\big) = 0.178.$$

The block below contains three checks. The first compares the exponential of the forward result with $0.178$ to within $10^{-12}$. The second checks the two boundary cases: a recording with no observations, and a recording of three observations whose second has likelihood zero in both states.

The third is a property over 27 models, which enumerates the values $0$, $0.5$, and $1$ for the initial probability of the first state and for the two transition probabilities into it. For each model, it compares the forward result with the explicit sum over the four sequences to within $10^{-12}$. These models include deterministic transitions, but they all have two states and two observations with positive likelihoods, and so the property does not address the long recordings for which the scaling is needed.

```qvr
#! The log evidence of a scored recording, or not a number if it was
#! refused, so that a test comparing it with a value fails.
define scored(result : D.Result[ChainProblem, Real]) : Real !{} =
    case result
        D.Ok(value) =>
            return value
        D.Err(_) =>
            let undefined <- M.nan()
            return undefined

define hidden_fixture() : Real !{} =
    let emissions = [[0.8, 0.2], [0.2, 0.8]]
    let result <- forward_log_likelihood[2, 2]([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], emissions)
    let evidence <- scored(result)
    return exp(evidence)

test "forward evidence equals summation over two-state paths" [numbers=float64] =
    expect hidden_fixture() == 0.178 within 1e-12

define edge_cases() : Bool !{} =
    let initial = [0.5, 0.5]
    let transition = [[0.9, 0.1], [0.1, 0.9]]
    let empty = for t : Fin 0, j : Fin 2. 0.0
    let none <- forward_log_likelihood[2, 0](initial, transition, empty)
    let blocked <- forward_log_likelihood[2, 3](initial, transition, [[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    let nothing <- scored(none)
    let impossible <- scored(blocked)
    return nothing == 0.0 && impossible == log_probability(0.0)

#! A negative likelihood and a likelihood that is not finite are refused
#! before the chain runs; each sits in one entry of an otherwise valid
#! table.
define refusals() : Bool !{} =
    let initial = [0.5, 0.5]
    let transition = [[0.9, 0.1], [0.1, 0.9]]
    let infinity <- M.inf()
    let undefined <- M.nan()
    let negative <- forward_log_likelihood[2, 2](initial, transition, [[0.8, 0.2], [-0.1, 0.8]])
    let unbounded <- forward_log_likelihood[2, 2](initial, transition, [[0.8, infinity], [0.2, 0.8]])
    let missing <- forward_log_likelihood[2, 2](initial, transition, [[0.8, 0.2], [0.2, undefined]])
    let chained <- chain_log_likelihood[2, 2](initial, transition, [[0.8, 0.2], [-0.1, 0.8]])
    case (negative, unbounded, missing, chained)
        (D.Err(InvalidLikelihoods), D.Err(InvalidLikelihoods), D.Err(InvalidLikelihoods), D.Err(InvalidLikelihoods)) =>
            return true
        _ =>
            return false

test "a negative or non-finite likelihood is refused" [numbers=float64] =
    expect refusals()

#! A negative, an infinite and an undefined entry of the initial
#! distribution are each refused, as is the same negative entry in the
#! distribution before the first row of `chain_log_likelihood`.
define initial_refusals() : Bool !{} =
    let transition = [[0.9, 0.1], [0.1, 0.9]]
    let likelihoods = [[0.8, 0.2], [0.2, 0.8]]
    let infinity <- M.inf()
    let undefined <- M.nan()
    let negative <- forward_log_likelihood[2, 2]([-0.5, 1.5], transition, likelihoods)
    let unbounded <- forward_log_likelihood[2, 2]([infinity, 0.5], transition, likelihoods)
    let missing <- forward_log_likelihood[2, 2]([0.5, undefined], transition, likelihoods)
    let chained <- chain_log_likelihood[2, 2]([-0.5, 1.5], transition, likelihoods)
    case (negative, unbounded, missing, chained)
        (D.Err(InvalidInitial), D.Err(InvalidInitial), D.Err(InvalidInitial), D.Err(InvalidInitial)) =>
            return true
        _ =>
            return false

test "a negative or non-finite initial probability is refused" [numbers=float64] =
    expect initial_refusals()

#! A negative, an infinite and an undefined transition probability are each
#! refused, through either entry point; the likelihoods are valid.
define transition_refusals() : Bool !{} =
    let initial = [0.5, 0.5]
    let likelihoods = [[0.8, 0.2], [0.2, 0.8]]
    let infinity <- M.inf()
    let undefined <- M.nan()
    let negative <- forward_log_likelihood[2, 2](initial, [[1.1, -0.1], [0.1, 0.9]], likelihoods)
    let unbounded <- forward_log_likelihood[2, 2](initial, [[0.9, 0.1], [infinity, 0.9]], likelihoods)
    let missing <- forward_log_likelihood[2, 2](initial, [[0.9, undefined], [0.1, 0.9]], likelihoods)
    let chained <- chain_log_likelihood[2, 2](initial, [[1.1, -0.1], [0.1, 0.9]], likelihoods)
    case (negative, unbounded, missing, chained)
        (D.Err(InvalidTransition), D.Err(InvalidTransition), D.Err(InvalidTransition), D.Err(InvalidTransition)) =>
            return true
        _ =>
            return false

test "a negative or non-finite transition probability is refused" [numbers=float64] =
    expect transition_refusals()

#! The arguments are checked in order, so a call with several invalid
#! arguments is refused for the first: with an invalid initial, transition
#! and likelihood table the initial is named, and with a valid initial the
#! transition is.
define refusal_order() : Bool !{} =
    let bad_initial = [-0.5, 1.5]
    let bad_transition = [[1.1, -0.1], [0.1, 0.9]]
    let bad_likelihoods = [[0.8, 0.2], [-0.1, 0.8]]
    let all_three <- forward_log_likelihood[2, 2](bad_initial, bad_transition, bad_likelihoods)
    let last_two <- forward_log_likelihood[2, 2]([0.5, 0.5], bad_transition, bad_likelihoods)
    let chained <- chain_log_likelihood[2, 2]([0.5, 0.5], bad_transition, bad_likelihoods)
    case (all_three, last_two, chained)
        (D.Err(InvalidInitial), D.Err(InvalidTransition), D.Err(InvalidTransition)) =>
            return true
        _ =>
            return false

test "a call with several invalid arguments is refused for the first" [numbers=float64] =
    expect refusal_order()

#! `initial` and each row of `transition` are weights normalized by their
#! totals. Doubling `initial` or scaling a row of `transition` leaves the
#! log evidence log 0.178 of the two-path example unchanged. The weights
#! (2, 1) and rows (2.7, 0.3) and (0.2, 1.8) normalize to (2/3, 1/3) and
#! the rows (0.9, 0.1) and (0.1, 0.9): the sum over paths of the normalized
#! chain in `checks/test_reference_values.py` gives -1.6713133161521876,
#! where the unnormalized weights would give 0.4343764516025846.
define normalized_weights() : Bool !{} =
    let likelihoods = [[0.8, 0.2], [0.2, 0.8]]
    let doubled <- forward_log_likelihood[2, 2]([1.0, 1.0], [[0.9, 0.1], [0.1, 0.9]], likelihoods)
    let scaled <- forward_log_likelihood[2, 2]([0.5, 0.5], [[2.7, 0.3], [0.1, 0.9]], likelihoods)
    let weighted <- forward_log_likelihood[2, 2]([2.0, 1.0], [[2.7, 0.3], [0.2, 1.8]], likelihoods)
    let a <- scored(doubled)
    let b <- scored(scaled)
    let c <- scored(weighted)
    return abs(a - log(0.178)) < 1e-12 && abs(b - log(0.178)) < 1e-12 && abs(c - (-1.6713133161521876)) < 1e-12

test "initial and transition weights are normalized row by row" [numbers=float64] =
    expect normalized_weights()

#! A weighting whose total is zero is no distribution and is refused: an
#! initial of zeros, a transition row of zeros from a state the chain
#! reaches, and the same row when the initial gives that state no weight,
#! through either entry point.
define zero_total_refusals() : Bool !{} =
    let transition = [[0.9, 0.1], [0.1, 0.9]]
    let likelihoods = [[0.8, 0.2], [0.2, 0.8]]
    let no_initial <- forward_log_likelihood[2, 2]([0.0, 0.0], transition, likelihoods)
    let reached <- forward_log_likelihood[2, 2]([0.5, 0.5], [[0.0, 0.0], [0.1, 0.9]], likelihoods)
    let unreached <- forward_log_likelihood[2, 2]([0.0, 1.0], [[0.0, 0.0], [0.1, 0.9]], likelihoods)
    let no_start <- chain_log_likelihood[2, 2]([0.0, 0.0], transition, likelihoods)
    let chained <- chain_log_likelihood[2, 2]([0.0, 1.0], [[0.0, 0.0], [0.1, 0.9]], likelihoods)
    case (no_initial, reached, unreached, no_start, chained)
        (D.Err(InvalidInitial), D.Err(InvalidTransition), D.Err(InvalidTransition), D.Err(InvalidInitial), D.Err(InvalidTransition)) =>
            return true
        _ =>
            return false

test "an initial or a transition row of zero total is refused" [numbers=float64] =
    expect zero_total_refusals()

#! Four hundred rows of likelihoods 0.01 and 0.02, whose product over any
#! path underflows double precision: the exact rational sum over paths in
#! `checks/test_reference_values.py` gives the log evidence pinned here.
define long_recording() : Real !{} =
    let likelihoods = for t : Fin 400, j : Fin 2. select(int(j) == 0, 0.01, 0.02)
    let result <- forward_log_likelihood[2, 400]([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], likelihoods)
    scored(result)

test "four hundred rows give the log evidence of exact rational arithmetic without underflow" [numbers=float64] =
    expect long_recording() == -1602.5772613470078 within 1e-9

test "empty recordings have unit likelihood and an impossible observation gives zero likelihood" [numbers=float64] =
    expect edge_cases()

define two_observations(p : Real, a : Real, b : Real) : Real !{} =
    let transition = [[a, 1.0 - a], [b, 1.0 - b]]
    let result <- forward_log_likelihood[2, 2]([p, 1.0 - p], transition, [[0.8, 0.2], [0.2, 0.8]])
    let evidence <- scored(result)
    return exp(evidence)

property "scaling preserves the sum over the four paths" [numbers=float64] forall (p : Real in [0, 0.5, 1], a : Real in [0, 0.5, 1], b : Real in [0, 0.5, 1]) =
    let first = p * 0.8 * (a * 0.2 + (1.0 - a) * 0.8)
    let second = (1.0 - p) * 0.2 * (b * 0.2 + (1.0 - b) * 0.8)
    expect two_observations(p, a, b) == first + second within 1e-12
```

```qvr
#! The hidden Markov model of `S` states over a recording of `Time`
#! symbols, each one of `K`: the state moves by `transition` and emits each
#! symbol by its row of `emission`, and the chain sums the states out.
#! `start` is the distribution of the state before the first symbol, and the
#! chain runs over the times `0, ..., Time - 1` and reads the symbol of each.
#! `start` and each row of `transition` and of `emission` are weights, each
#! normalized to a distribution by its total. The program does not check
#! them: `switching_log_likelihood` refuses weights that are no weighting
#! before it runs the program. `switching` is a program into the one-point
#! object `Recording`: its one value carries nothing, and its weight is the
#! probability of the symbols.
program switch_step[Time : Nat, S : Nat](t, z_prev) : Time * S -> S
    let symbol = symbols[t]
    marginalize z : S <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
    return z

define switching_chain = scan(switch_step, init=start)

export program switching[S : Nat, K : Nat, Time : Nat](
    symbols : Int[Fin Time], start : Real[Fin S], transition : Real[Fin S, Fin S], emission : Real[Fin S, Fin K],
) : Time -> Recording
    let path <- apply switching_chain [symbols, transition, emission, start]
    let point = 0
    return point

#! The first time whose symbol is not one of `0, ..., K - 1`, with that
#! symbol. The symbols are `Int`s, and every integer is one; this function
#! is what restricts them to the alphabet. An empty recording has no such
#! time.
define symbol_refusal[K : Nat, Time : Nat](symbols : Int[Fin Time]) : D.Option[ChainProblem] !{} =
    let size = sum(for k : Fin K. 1.0)
    let outside = for t : Fin Time. select(symbols[t] < 0 || real(symbols[t]) >= size, 1.0, 0.0)
    if sum(outside) > 0.0 then
        let beyond = sum(for t : Fin Time. 1.0)
        let first = int(min(for t : Fin Time. select(outside[t] > 0.0, real(int(t)), beyond)))
        return D.Some(InvalidSymbol(first, symbols[first]))
    else
        return D.None

#! The first argument of `switching_log_likelihood` that is refused, in the
#! order of the arguments: a symbol outside `0, ..., K - 1`, then `start`,
#! `transition` and `emission` when one is no weighting of the states or of
#! the symbols. Each weighting needs entries that are finite and not
#! negative, `start` with a positive total and every row of the two
#! matrices with a positive total.
define switching_refusal[S : Nat, K : Nat, Time : Nat](
    symbols : Int[Fin Time], start : Real[Fin S], transition : Real[Fin S, Fin S], emission : Real[Fin S, Fin K],
) : D.Option[ChainProblem] !{} =
    let bad_symbol <- symbol_refusal[K, Time](symbols)
    let bad_start <- weight_faults[S](start)
    let bad_transition <- row_faults[S, S](transition)
    let bad_emission <- row_faults[S, K](emission)
    case bad_symbol
        D.Some(found) =>
            return D.Some(found)
        D.None =>
            if bad_start > 0.0 then
                return D.Some(InvalidInitial)
            else
                if bad_transition > 0.0 then
                    return D.Some(InvalidTransition)
                else
                    if bad_emission > 0.0 then
                        return D.Some(InvalidEmission)
                    else
                        return D.None

define switching_weight[S : Nat, K : Nat, Time : Nat](
    symbols : Int[Fin Time], start : Real[Fin S], transition : Real[Fin S, Fin S], emission : Real[Fin S, Fin K],
) : Int * LogWeight !{} =
    let order = for t : Fin Time. int(t)
    handle score with weights.weigh in
        switching[S, K, Time, Time](order, symbols, start, transition, emission)

#! The log evidence of `symbols` under `switching`, once the symbols are
#! checked to lie in `0, ..., K - 1` and `start`, `transition` and
#! `emission` to be weightings: the weights are normalized as in
#! `switching`, and a refused argument gives the `ChainProblem` that
#! `switching_refusal` names. An empty recording has log evidence zero.
export define switching_log_likelihood[S : Nat, K : Nat, Time : Nat](
    symbols : Int[Fin Time], start : Real[Fin S], transition : Real[Fin S, Fin S], emission : Real[Fin S, Fin K],
) : D.Result[ChainProblem, Real] !{} =
    let problem <- switching_refusal[S, K, Time](symbols, start, transition, emission)
    case problem
        D.Some(found) =>
            return D.Err(found)
        D.None =>
            let run <- switching_weight[S, K, Time](symbols, start, transition, emission)
            return D.Ok(weight_value(run[1]))

#! The chain's evidence when `start` is the distribution of the state
#! before the first row, so that every move, the first included, is
#! `transition`. As in `forward_log_likelihood`, `start` and each row of
#! `transition` are weights normalized by their totals, and the likelihoods
#! are not normalized.
export define chain_log_likelihood[State : Nat, Time : Nat](
    start : Real[Fin State], transition : Real[Fin State, Fin State], likelihoods : Real[Fin Time, Fin State],
) : D.Result[ChainProblem, Real] !{} =
    let moves = for t : Fin Time, i : Fin State, j : Fin State. transition[i, j]
    moved_log_likelihood[State, Time](start, transition, moves, likelihoods)

define chain_agrees(p : Real, a : Real, b : Real) : Bool !{} =
    let start = [p, 1.0 - p]
    let transition = [[a, 1.0 - a], [b, 1.0 - b]]
    let likelihoods = [[0.8, 0.2], [0.2, 0.8]]
    let first = matmul(start, transition)
    let chained <- chain_log_likelihood[2, 2](start, transition, likelihoods)
    let forwarded <- forward_log_likelihood[2, 2](first, transition, likelihoods)
    let chain <- scored(chained)
    let forward <- scored(forwarded)
    return abs(exp(chain) - exp(forward)) < 1e-12

property "the marginalized chain's evidence is the forward recursion's" [numbers=float64] forall (p : Real in [0, 0.5, 1], a : Real in [0, 0.5, 1], b : Real in [0, 0.5, 1]) =
    expect chain_agrees(p, a, b)

define chain_fixture() : Real !{} =
    let result <- chain_log_likelihood[2, 2]([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], [[0.8, 0.2], [0.2, 0.8]])
    let evidence <- scored(result)
    return exp(evidence)

test "the chain gives the evidence of the two-path example" [numbers=float64] =
    expect chain_fixture() == 0.178 within 1e-12

#! The weights of `normalized_weights` before the first row: the chain moves
#! from (2/3, 1/3) by the normalized rows, and the sum over paths in
#! `checks/test_reference_values.py` gives -1.6820086052689356.
define chain_weights() : Real !{} =
    let result <- chain_log_likelihood[2, 2]([2.0, 1.0], [[2.7, 0.3], [0.2, 1.8]], [[0.8, 0.2], [0.2, 0.8]])
    scored(result)

test "the chain normalizes its start and transition weights" [numbers=float64] =
    expect chain_weights() == -1.6820086052689356 within 1e-12

#! Three states over two rows of likelihoods: enumerating the nine paths
#! from the distribution after the first transition gives the log evidence
#! -1.458908065632403, recomputed in `checks/test_reference_values.py`, and
#! the forward recursion gives the same.
define three_state_likelihoods() : Bool !{} =
    let start = [0.2, 0.3, 0.5]
    let transition = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]]
    let likelihoods = [[0.8, 0.3, 0.5], [0.2, 0.7, 0.5]]
    let chained <- chain_log_likelihood[3, 2](start, transition, likelihoods)
    let forwarded <- forward_log_likelihood[3, 2](matmul(start, transition), transition, likelihoods)
    let chain <- scored(chained)
    let forward <- scored(forwarded)
    return abs(chain - (-1.458908065632403)) < 1e-12 && abs(chain - forward) < 1e-12

test "the likelihood chain at three states matches the enumeration and the forward recursion" [numbers=float64] =
    expect three_state_likelihoods()

#! Three states over three symbols with a transition that reaches every
#! state: enumerating the 27 paths gives the evidence 0.11407872499999998,
#! and the forward recursion over the emission columns of the symbols, from
#! the distribution after the first transition, gives the same.
define symbols_weight[K : Nat](symbols : Int[Fin 3], emission : Real[Fin 3, Fin K]) : Int * LogWeight !{} =
    let start = [0.2, 0.3, 0.5]
    let transition = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]]
    let order = for t : Fin 3. int(t)
    handle score with weights.weigh in
        switching[3, K, 3, 3](order, symbols, start, transition, emission)

define three_states() : Bool !{} =
    let emission = [[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]]
    let run <- symbols_weight[2]([0, 1, 1], emission)
    let start = [0.2, 0.3, 0.5]
    let transition = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]]
    let likelihoods = for t : Fin 3, j : Fin 3. emission[j, select(int(t) == 0, 0, 1)]
    let forwarded <- forward_log_likelihood[3, 3](matmul(start, transition), transition, likelihoods)
    let forward <- scored(forwarded)
    let chain = weight_value(run[1])
    return abs(exp(chain) - 0.11407872499999998) < 1e-12 && abs(chain - forward) < 1e-12

test "the size-parametric chain at three states matches the enumeration and the forward recursion" [numbers=float64] =
    expect three_states()

#! The same three states emitting three symbols: enumerating the 27 paths
#! for the symbols 0, 1, 2 gives the log evidence -3.709441409626831,
#! recomputed in `checks/test_reference_values.py`.
define three_symbols() : Bool !{} =
    let run <- symbols_weight[3]([0, 1, 2], [[0.8, 0.1, 0.1], [0.3, 0.6, 0.1], [0.5, 0.2, 0.3]])
    return abs(weight_value(run[1]) - (-3.709441409626831)) < 1e-12

test "the chain at three symbols matches the enumeration" [numbers=float64] =
    expect three_symbols()

#! A start of zeros, a transition row of zeros, an emission row of zeros and
#! a negative emission entry are each refused by `switching_log_likelihood`,
#! with the other two weightings valid.
define switching_refusals() : Bool !{} =
    let symbols = [0, 1, 1]
    let start = [0.2, 0.3, 0.5]
    let transition = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]]
    let emission = [[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]]
    let no_start <- switching_log_likelihood[3, 2, 3](symbols, [0.0, 0.0, 0.0], transition, emission)
    let no_row <- switching_log_likelihood[3, 2, 3](symbols, start, [[0.6, 0.3, 0.1], [0.0, 0.0, 0.0], [0.25, 0.25, 0.5]], emission)
    let no_emission <- switching_log_likelihood[3, 2, 3](symbols, start, transition, [[0.8, 0.2], [0.3, 0.7], [0.0, 0.0]])
    let negative_emission <- switching_log_likelihood[3, 2, 3](symbols, start, transition, [[0.8, 0.2], [-0.3, 1.3], [0.5, 0.5]])
    case (no_start, no_row, no_emission, negative_emission)
        (D.Err(InvalidInitial), D.Err(InvalidTransition), D.Err(InvalidEmission), D.Err(InvalidEmission)) =>
            return true
        _ =>
            return false

test "a start, transition row or emission row of zero total is refused" [numbers=float64] =
    expect switching_refusals()

#! An emission entry that is infinite or not a number is refused, and with
#! an invalid start, transition and emission the start is named, then the
#! transition once the start is valid.
define emission_refusals() : Bool !{} =
    let symbols = [0, 1, 1]
    let start = [0.2, 0.3, 0.5]
    let transition = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]]
    let infinity <- M.inf()
    let undefined <- M.nan()
    let unbounded <- switching_log_likelihood[3, 2, 3](symbols, start, transition, [[0.8, 0.2], [infinity, 0.7], [0.5, 0.5]])
    let missing <- switching_log_likelihood[3, 2, 3](symbols, start, transition, [[0.8, 0.2], [0.3, 0.7], [undefined, 0.5]])
    let bad_transition = [[0.6, 0.3, 0.1], [0.0, 0.0, 0.0], [0.25, 0.25, 0.5]]
    let bad_emission = [[0.8, 0.2], [0.3, 0.7], [0.0, 0.0]]
    let all_three <- switching_log_likelihood[3, 2, 3](symbols, [0.0, 0.0, 0.0], bad_transition, bad_emission)
    let last_two <- switching_log_likelihood[3, 2, 3](symbols, start, bad_transition, bad_emission)
    case (unbounded, missing, all_three, last_two)
        (D.Err(InvalidEmission), D.Err(InvalidEmission), D.Err(InvalidInitial), D.Err(InvalidTransition)) =>
            return true
        _ =>
            return false

test "a non-finite emission entry is refused, and the weightings are checked in order" [numbers=float64] =
    expect emission_refusals()

#! Doubling `start` and scaling each row of `transition` and of `emission`
#! by its own factor leaves the log evidence -3.709441409626831 of
#! `three_symbols` unchanged: `checks/test_reference_values.py` recomputes
#! it from the normalized weights, where the weights as given would give
#! 4.114573422197637.
define switching_scaled() : Bool !{} =
    let symbols = [0, 1, 2]
    let plain <- switching_log_likelihood[3, 3, 3](symbols, [0.2, 0.3, 0.5], [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]], [[0.8, 0.1, 0.1], [0.3, 0.6, 0.1], [0.5, 0.2, 0.3]])
    let scaled <- switching_log_likelihood[3, 3, 3](symbols, [0.4, 0.6, 1.0], [[1.8, 0.9, 0.3], [0.1, 0.25, 0.15], [1.0, 1.0, 2.0]], [[8.0, 1.0, 1.0], [0.6, 1.2, 0.2], [0.5, 0.2, 0.3]])
    let a <- scored(plain)
    let b <- scored(scaled)
    return abs(a - (-3.709441409626831)) < 1e-12 && abs(b - (-3.709441409626831)) < 1e-12

test "scaled start, transition and emission weights give the same log evidence" [numbers=float64] =
    expect switching_scaled()

#! Whether `result` is the refusal of symbol `symbol` at time `position`.
define refused_symbol(result : D.Result[ChainProblem, Real], position : Int, symbol : Int) : Bool !{} =
    case result
        D.Err(InvalidSymbol(t, k)) =>
            return t == position && k == symbol
        _ =>
            return false

#! Symbols outside the two-symbol alphabet: a negative symbol, the symbol
#! `K = 2`, the first of two bad symbols, and a bad symbol with a start of
#! zeros, which is refused for the symbol because the symbols come first.
#! An empty recording is accepted and has log evidence zero.
define symbol_refusals() : Bool !{} =
    let start = [0.2, 0.3, 0.5]
    let transition = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]]
    let emission = [[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]]
    let negative <- switching_log_likelihood[3, 2, 3]([0, -1, 1], start, transition, emission)
    let size <- switching_log_likelihood[3, 2, 3]([0, 1, 2], start, transition, emission)
    let first <- switching_log_likelihood[3, 2, 4]([1, 5, -1, 0], start, transition, emission)
    let before_weights <- switching_log_likelihood[3, 2, 3]([0, 2, 1], [0.0, 0.0, 0.0], transition, emission)
    let empty <- switching_log_likelihood[3, 2, 0](for t : Fin 0. 0, start, transition, emission)
    let a <- refused_symbol(negative, 1, -1)
    let b <- refused_symbol(size, 2, 2)
    let c <- refused_symbol(first, 1, 5)
    let d <- refused_symbol(before_weights, 1, 2)
    case empty
        D.Ok(value) =>
            return a && b && c && d && value == 0.0
        D.Err(_) =>
            return false

test "a symbol outside the alphabet is refused with its time, and an empty recording scores zero" [numbers=float64] =
    expect symbol_refusals()
```

## References

- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2), 257–286. [doi:10.1109/5.18626](https://doi.org/10.1109/5.18626)
