---
title: "Continuous neural dynamics"
description: "Linear, bilinear, and nonlinear rates of change for interacting brain regions, with the modulated connectivity and the linear equilibrium."
---

This module gives rates of change for a set of interacting regions. Let $z$ be the state, with one entry per region, and $u$ the input. In the simplest model, each region's activity changes as a linear function of the activity everywhere and of the input,

$$\dot z = Az + Cu,$$

where $A_{ik}$ is the effect of region $k$ on region $i$ and $C_{ij}$ the effect of input $j$.

An experiment may also change how regions affect one another. The bilinear model ([Friston et al., 2003](https://doi.org/10.1016/S1053-8119(03)00202-7)) adds a matrix $B_j$ for each input, and the nonlinear model ([Stephan et al., 2008](https://doi.org/10.1016/j.neuroimage.2008.04.262)) a matrix $D_k$ for each region, whose activity then changes the connections between others:

$$\dot z = Az + Cu + \sum_j u_j B_j z + \sum_k z_k D_k z.$$

These are `linear`, `bilinear`, and `nonlinear`, each of which adds a term to the one before. `modulated_matrix` gives the connections in effect at a state and input, $A + \sum_j u_j B_j + \sum_k z_k D_k$.

Under a constant input, the linear model is at rest where $Az + Cu = 0$, and `equilibrium` returns $z_* = -A^{-1} C u$. The state approaches this point from any start if every eigenvalue of $A$ has a negative real part. The function solves for the point without checking this condition.

```qvr
export define linear[State : Nat, Input : Nat](
    state : Real[Fin State], input : Real[Fin Input],
    dynamics : Real[Fin State, Fin State], drive : Real[Fin State, Fin Input],
) : Real[Fin State] !{} =
    return matmul(dynamics, state) + matmul(drive, input)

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
    let baseline <- linear[State, Input](state, input, dynamics, drive)
    let change <- modulated[State, Input](state, input, input_changes)
    return baseline + change

export define nonlinear[State : Nat, Input : Nat](
    state : Real[Fin State], input : Real[Fin Input], dynamics : Real[Fin State, Fin State],
    drive : Real[Fin State, Fin Input], input_changes : Real[Fin Input, Fin State, Fin State],
    state_changes : Real[Fin State, Fin State, Fin State],
) : Real[Fin State] !{} =
    let baseline <- bilinear[State, Input](state, input, dynamics, drive, input_changes)
    let change <- modulated[State, State](state, state, state_changes)
    return baseline + change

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

With $A = -2$, $C = 3$, and $u = 1$, the rate at $z = 1$ is $-2 + 3 = 1$, and the equilibrium is $3/2$. With zero modulation, the bilinear and nonlinear models give the same rate.

```qvr
define nested_models() : Bool !{} =
    let a <- linear[1, 1]([1.0], [1.0], [[-2.0]], [[3.0]])
    let b <- bilinear[1, 1]([1.0], [1.0], [[-2.0]], [[3.0]], [[[0.0]]])
    let c <- nonlinear[1, 1]([1.0], [1.0], [[-2.0]], [[3.0]], [[[0.0]]], [[[0.0]]])
    let fixed <- equilibrium[1, 1]([[-2.0]], [[3.0]], [1.0])
    return a[0] == 1.0 && b[0] == a[0] && c[0] == a[0] && fixed[0] == 1.5

test "zero modulation recovers the linear network" [numbers=float64] =
    expect nested_models()
```

The nonlinear rate is the product of the modulated matrix with the state, plus the direct drive. The property checks this on two regions and one input, with integer entries so that the arithmetic is exact.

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
