---
title: "Continuous neural dynamics"
description: "Linear, bilinear, and nonlinear rates of change for interacting brain regions, with the modulated connectivity and the linear equilibrium."
---

A model of interacting brain regions must say how regional activity changes from one moment to the next and how an experimental input alters the influence that one region has on another. This module gives the rate of change of the regional state under three nested models, the path of the state under any of them, the connectivity in effect at a particular state and input, and the rest point of the simplest of the three.

## State equations

Let $z$ be the state, with one entry per region, and $u$ the input, with one entry per experimental input. In the linear model, the activity of each region changes as a linear function of the activity of every region and of the input,

$$\dot z = Az + Cu,$$

where $A_{ik}$ is the effect of region $k$ on region $i$ and $C_{ij}$ is the effect of input $j$ on region $i$.

An experiment may also change how regions affect one another. The bilinear model of [Friston et al. (2003)](https://doi.org/10.1016/S1053-8119(03)00202-7) adds a matrix $B_j$ for each input. The nonlinear model of [Stephan et al. (2008, Eq. 4)](https://doi.org/10.1016/j.neuroimage.2008.04.262) further adds a matrix $D_k$ for each region, whose activity then changes the connections among the others:

$$\dot z = Az + Cu + \sum_j u_j B_j z + \sum_k z_k D_k z.$$

[Stephan et al. (2008, Eq. 2)](https://doi.org/10.1016/j.neuroimage.2008.04.262) give the bilinear model in the same form, as the case in which every $D_k$ is zero. They write the neural state as $x$ where this module writes $z$.

## The signature of a state equation

The three models share one interface. A module with the signature `StateEquation` has a type `Coupling[State, Input]` for its matrices and a function `rate(p, state, input)` that returns $\dot z$. `Linear`, `Bilinear`, and `Nonlinear` are the three models, and the rate of each calls the rate of the one before it and adds a term.

The fields of the coupling records are `dynamics` for $A$, `drive` for $C$, `input_changes` for the $B_j$ with the input as its first index, and `state_changes` for the $D_k$ with the modulating region as its first index. The type checker establishes the shapes. No rate has an effect or a failure case, and none checks that its arguments are finite.

`trajectory(E, p, initial, times, input)` integrates any `StateEquation` under a constant input, from the state `initial` at the first of `times`, and returns the state at each of the times. It uses the `tsit5` method of the builtin `odeint` with a relative tolerance of $10^{-10}$ and an absolute tolerance of $10^{-12}$, and it has no effect and does not check `times`.

### Nesting

Each model contains the one before it as the case in which the added matrices are zero. The signature `Nesting` states this relation between a `Base` and an `Extended` state equation. It has a function `restrict`, which maps a coupling of the base model to a coupling of the extended one, and the equation `restricted_rate`, which requires `Extended.rate(restrict(p), x, u)` to equal `Base.rate(p, x, u)`.

`LinearInBilinear` and `BilinearInNonlinear` are the two nestings, and the `restrict` of each fills the added matrices with zeros. The equation is a law of the signature, and Quivers tests a law of this kind at each module that is given the signature, on cases that it draws ([signatures and functors](https://quivers.dev/reference/qvr/signatures-and-functors/)). The two nestings are thus tested at drawn couplings, states, and inputs when the module is checked, which supports the law at those cases.

The first block below defines the two signatures, the five modules, and `trajectory`.

```qvr
export signature StateEquation
    family Coupling[State : Nat, Input : Nat] : Type
    define rate[State : Nat, Input : Nat](p : Coupling[State, Input], state : Real[Fin State], input : Real[Fin Input]) : Real[Fin State] !{}

export module Linear : StateEquation
    export family Coupling[State : Nat, Input : Nat] : Type = {dynamics : Real[Fin State, Fin State], drive : Real[Fin State, Fin Input]}
    export define rate[State : Nat, Input : Nat](p : Coupling[State, Input], state : Real[Fin State], input : Real[Fin Input]) : Real[Fin State] !{} =
        return matmul(p.dynamics, state) + matmul(p.drive, input)

export module Bilinear : StateEquation
    export family Coupling[State : Nat, Input : Nat] : Type = {dynamics : Real[Fin State, Fin State], drive : Real[Fin State, Fin Input], input_changes : Real[Fin Input, Fin State, Fin State]}
    export define rate[State : Nat, Input : Nat](p : Coupling[State, Input], state : Real[Fin State], input : Real[Fin Input]) : Real[Fin State] !{} =
        let base : Linear.Coupling[State, Input] = {dynamics = p.dynamics, drive = p.drive}
        let baseline <- Linear.rate[State, Input](base, state, input)
        let change <- modulated[State, Input](state, input, p.input_changes)
        return baseline + change

export module Nonlinear : StateEquation
    export family Coupling[State : Nat, Input : Nat] : Type = {dynamics : Real[Fin State, Fin State], drive : Real[Fin State, Fin Input], input_changes : Real[Fin Input, Fin State, Fin State], state_changes : Real[Fin State, Fin State, Fin State]}
    export define rate[State : Nat, Input : Nat](p : Coupling[State, Input], state : Real[Fin State], input : Real[Fin Input]) : Real[Fin State] !{} =
        let base : Bilinear.Coupling[State, Input] = {dynamics = p.dynamics, drive = p.drive, input_changes = p.input_changes}
        let baseline <- Bilinear.rate[State, Input](base, state, input)
        let change <- modulated[State, State](state, state, p.state_changes)
        return baseline + change

export signature Nesting
    module Base : StateEquation
    module Extended : StateEquation
    define restrict[State : Nat, Input : Nat](p : Base.Coupling[State, Input]) : Extended.Coupling[State, Input] !{}
    equations
        restricted_rate : Extended.rate(restrict(p), x, u) = Base.rate(p, x, u)

export module LinearInBilinear : Nesting
    export module Base = Linear
    export module Extended = Bilinear
    export define restrict[State : Nat, Input : Nat](p : Linear.Coupling[State, Input]) : Bilinear.Coupling[State, Input] !{} =
        let input_changes = for k : Fin Input, i : Fin State, j : Fin State. 0.0
        return {dynamics = p.dynamics, drive = p.drive, input_changes = input_changes}

export module BilinearInNonlinear : Nesting
    export module Base = Bilinear
    export module Extended = Nonlinear
    export define restrict[State : Nat, Input : Nat](p : Bilinear.Coupling[State, Input]) : Nonlinear.Coupling[State, Input] !{} =
        let state_changes = for k : Fin State, i : Fin State, j : Fin State. 0.0
        return {dynamics = p.dynamics, drive = p.drive, input_changes = p.input_changes, state_changes = state_changes}

#! The path of any state equation under a constant input, integrated from
#! `initial` at the first of `times` and returned at each of them.
export define trajectory[State : Nat, Input : Nat, Time : Nat](
    module E : StateEquation, p : E.Coupling[State, Input], initial : Real[Fin State], times : Real[Fin Time], input : Real[Fin Input],
) : Real[Fin Time, Fin State] !{} =
    return odeint(field, initial, times, method="tsit5", rtol=1e-10, atol=1e-12)
where
    define field(time : Real, state : Real[Fin State]) : Real[Fin State] !{} =
        E.rate[State, Input](p, state, input)
```

## Rates, modulated connectivity, and equilibrium

`linear`, `bilinear`, and `nonlinear` return $\dot z$ under the three models from the matrices passed as separate arguments. Each builds the coupling record of its model and calls the `rate` of the corresponding module, and none has an effect or a failure case.

`modulated_matrix` returns the connectivity in effect at a state and input, $A + \sum_j u_j B_j + \sum_k z_k D_k$. Pass arrays of zeros for `state_changes` to obtain the bilinear case.

Under a constant input, the linear model is at rest where $Az + Cu = 0$, and `equilibrium` returns $z_* = -A^{-1} C u$ by solving that linear system. The state approaches this point from any start if every eigenvalue of $A$ has a negative real part. The function checks neither this condition nor that $A$ is invertible, and so a caller that needs a stable rest point must establish both.

The block below defines the five exported functions, along with a private helper, `modulated`, that multiplies a stack of matrices by the state and then weights the resulting vectors by an amplitude. The rates of `Bilinear` and `Nonlinear` call this helper for their added terms.

```qvr
export define linear[State : Nat, Input : Nat](
    state : Real[Fin State], input : Real[Fin Input],
    dynamics : Real[Fin State, Fin State], drive : Real[Fin State, Fin Input],
) : Real[Fin State] !{} =
    let p : Linear.Coupling[State, Input] = {dynamics = dynamics, drive = drive}
    Linear.rate[State, Input](p, state, input)

define modulated[State : Nat, Input : Nat](
    state : Real[Fin State], amplitude : Real[Fin Input],
    changes : Real[Fin Input, Fin State, Fin State],
) : Real[Fin State] !{} =
    let response = matmul(changes, state)
    return matmul(amplitude, response)

export define bilinear[State : Nat, Input : Nat](
    state : Real[Fin State], input : Real[Fin Input], dynamics : Real[Fin State, Fin State],
    drive : Real[Fin State, Fin Input], input_changes : Real[Fin Input, Fin State, Fin State],
) : Real[Fin State] !{} =
    let p : Bilinear.Coupling[State, Input] = {dynamics = dynamics, drive = drive, input_changes = input_changes}
    Bilinear.rate[State, Input](p, state, input)

export define nonlinear[State : Nat, Input : Nat](
    state : Real[Fin State], input : Real[Fin Input], dynamics : Real[Fin State, Fin State],
    drive : Real[Fin State, Fin Input], input_changes : Real[Fin Input, Fin State, Fin State],
    state_changes : Real[Fin State, Fin State, Fin State],
) : Real[Fin State] !{} =
    let p : Nonlinear.Coupling[State, Input] = {dynamics = dynamics, drive = drive, input_changes = input_changes, state_changes = state_changes}
    Nonlinear.rate[State, Input](p, state, input)

export define modulated_matrix[State : Nat, Input : Nat](
    state : Real[Fin State], input : Real[Fin Input], dynamics : Real[Fin State, Fin State],
    input_changes : Real[Fin Input, Fin State, Fin State], state_changes : Real[Fin State, Fin State, Fin State],
) : Real[Fin State, Fin State] !{} =
    let from_input = for i : Fin State, j : Fin State. sum(for k : Fin Input. input[k] * input_changes[k, i, j])
    let from_state = for i : Fin State, j : Fin State. sum(for k : Fin State. state[k] * state_changes[k, i, j])
    return dynamics + from_input + from_state

export define equilibrium[State : Nat, Input : Nat](
    dynamics : Real[Fin State, Fin State], drive : Real[Fin State, Fin Input],
    input : Real[Fin Input],
) : Real[Fin State] !{} =
    return solve(dynamics, 0.0 - matmul(drive, input))
```

## Example

With one region and one input, let $A = -2$, $C = 3$, and $u = 1$. The linear rate at $z = 1$ is then $-2 + 3 = 1$, and the equilibrium is $3/2$.

The first test below checks these two values, and it checks that `bilinear` and `nonlinear` return the linear rate when every entry of $B$ and $D$ is zero. Since the modulation is zero throughout, this test cannot detect an error in the modulation terms themselves, which the property after it addresses.

The second test integrates the `Linear` state equation with `trajectory`. From the state 1 with $A = -1$, $C = 0$, and $u = 0$, the state at time 1 must be $e^{-1} = 0.36787944117144233$ to within $10^{-8}$.

```qvr
define nested_models() : Bool !{} =
    let a <- linear[1, 1]([1.0], [1.0], [[-2.0]], [[3.0]])
    let b <- bilinear[1, 1]([1.0], [1.0], [[-2.0]], [[3.0]], [[[0.0]]])
    let c <- nonlinear[1, 1]([1.0], [1.0], [[-2.0]], [[3.0]], [[[0.0]]], [[[0.0]]])
    let fixed <- equilibrium[1, 1]([[-2.0]], [[3.0]], [1.0])
    return a[0] == 1.0 && b[0] == a[0] && c[0] == a[0] && fixed[0] == 1.5

test "zero modulation recovers the linear network" [numbers=float64] =
    expect nested_models()

#! From 1 with A = -1, C = 0 and u = 0, the linear state is e^-1 at time 1.
define decay() : Real !{} =
    let p : Linear.Coupling[1, 1] = {dynamics = [[-1.0]], drive = [[0.0]]}
    let path <- trajectory[1, 1, 2](Linear, p, [1.0], [0.0, 1.0], [0.0])
    return path[1, 0]

test "the trajectory of the linear state equation decays exponentially" [numbers=float64] =
    expect decay() == 0.36787944117144233 within 1e-8
```

Factoring the state out of the nonlinear equation gives $\dot z = \big(A + \sum_j u_j B_j + \sum_k z_k D_k\big) z + Cu$. The nonlinear rate must thus equal the product of the modulated matrix with the state, plus the direct drive. Since `nonlinear` computes its modulation by two matrix products and `modulated_matrix` computes it by an explicit sum over the first index, agreement between them constrains the index order of both.

The property below checks this equality on two regions and one input, building every matrix entry from seven drawn integers so that the floating-point arithmetic is exact. It supports the identity for the 100 assignments that this generator draws at these dimensions. With a single input, it does not exercise a sum over several $B_j$.

```qvr
define expanded(z0 : Int, z1 : Int, u : Int, a : Int, b : Int, c : Int, d : Int) : Bool !{} =
    let state = [real(z0), real(z1)]
    let input = [real(u)]
    let dynamics = [[real(a), real(b)], [real(c), real(d)]]
    let drive = [[real(a - d)], [real(b + c)]]
    let input_changes = [[[real(b), 0.0], [real(u), real(a)]]]
    let state_changes = [[[real(c), real(d)], [0.0, real(z1)]], [[real(a), 0.0], [real(b), real(u)]]]
    let rate <- nonlinear[2, 1](state, input, dynamics, drive, input_changes, state_changes)
    let matrix <- modulated_matrix[2, 1](state, input, dynamics, input_changes, state_changes)
    let expected = matmul(matrix, state) + matmul(drive, input)
    return rate[0] == expected[0] && rate[1] == expected[1]

property "the nonlinear rate is the modulated matrix applied to the state" [cases=100, seed=53, size=6] forall (z0 : Int, z1 : Int, u : Int, a : Int, b : Int, c : Int, d : Int) =
    expect expanded(z0, z1, u, a, b, c, d)
```

## References

- Friston, K. J., Harrison, L., & Penny, W. (2003). Dynamic causal modelling. *NeuroImage*, 19(4), 1273–1302. [doi:10.1016/S1053-8119(03)00202-7](https://doi.org/10.1016/S1053-8119(03)00202-7)
- Stephan, K. E., Kasper, L., Harrison, L. M., Daunizeau, J., den Ouden, H. E. M., Breakspear, M., & Friston, K. J. (2008). Nonlinear dynamic causal models for fMRI. *NeuroImage*, 42(2), 649–662. [doi:10.1016/j.neuroimage.2008.04.262](https://doi.org/10.1016/j.neuroimage.2008.04.262)
