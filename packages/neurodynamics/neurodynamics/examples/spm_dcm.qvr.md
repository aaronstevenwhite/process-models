---
title: "Dynamic causal models for fMRI"
description: "States the SPM12 neural equations and connection priors for one-state DCM, pairing modulated regional dynamics with a revised vascular model."
---

Dynamic causal modeling (DCM; [Friston et al., 2003](https://doi.org/10.1016/S1053-8119(03)00202-7)) estimates how regions influence one another and how an experiment changes those influences. It couples a differential equation for neural activity to a vascular model in each region. This example states the equations and priors of the model with one neural state per region, as implemented in revision 7771 of SPM12.

## Neural and vascular equations

Let $z$ be the neural state, with one entry per region, and $u$ the inputs. The connections depend on both,

$$
L(z,u)=A + \sum_j u_j B_j + \sum_k z_k D_k,
$$

where $A$ gives the connections without input, $B_j$ the change that input $j$ produces, and $D_k$ the change that activity in region $k$ produces. Entry $(i, j)$ of each matrix is the effect of region $j$ on region $i$. The state then follows ([`spm_fx_fmri.m`](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_fx_fmri.m))

$$\dot z=\widetilde L(z,u)\,z+\tfrac{1}{16}\, C u, \qquad
\widetilde{L}_{ij} = \begin{cases} -\tfrac12 \exp(L_{ii}) & i = j\\ L_{ij} & i \neq j.\end{cases}$$

The exponential keeps each region's connection to itself negative, so that its activity decays. Modulation of a self-connection thus multiplies the rate of decay instead of adding to it.

```qvr
import fmri.vascular as V
import neurodynamics.dynamics as Dynamics
import fmri.vascular.coupling as Coupling
import fmri.vascular.balloon as Balloon
import fmri.vascular.readout as Readout

family Connections[Region : Nat, Input : Nat] : Type = {intrinsic : Real[Fin Region, Fin Region], input_gain : Real[Fin Input, Fin Region, Fin Region], drive : Real[Fin Region, Fin Input], state_gain : Real[Fin Region, Fin Region, Fin Region]}

define effective_matrix[Region : Nat, Input : Nat](
    p : Connections[Region, Input], state : Real[Fin Region], input : Real[Fin Input],
) : Real[Fin Region, Fin Region] !{} =
    let raw <- Dynamics.modulated_matrix[Region, Input](state, input, p.intrinsic, p.input_gain, p.state_gain)
    return for i : Fin Region, j : Fin Region. select(i == j, -0.5 * exp(raw[i, j]), raw[i, j])

define neural_rates[Region : Nat, Input : Nat](
    p : Connections[Region, Input], state : Real[Fin Region], input : Real[Fin Input],
) : Real[Fin Region] !{} =
    let matrix <- effective_matrix[Region, Input](p, state, input)
    return matmul(matrix, state) + matmul(p.drive, input) / 16.0

module RegionalVascular = V.Compose(Coupling.FlowInducing, Balloon.Windkessel, Readout.RevisedReadout)

define vascular_parameters(log_decay : Real, log_transit : Real, log_signal_ratio : Real) : RegionalVascular.Parameters !{} =
    let baseline : V.Baseline = {extraction = 0.4, resting_volume = 0.04}
    let coupling : Coupling.FlowInducing.Parameters = {efficacy = 1.0, signal_decay = 1.0 / (0.64 * exp(log_decay)), feedback = 1.0 / 0.32}
    let balloon : Balloon.Windkessel.Parameters = {transit = 2.0 * exp(log_transit), stiffness = 0.32}
    let readout : Readout.RevisedReadout.Parameters = {echo_time = 0.04, ratio = exp(log_signal_ratio), relaxation_slope = 25.0, frequency_offset = 40.3}
    return {baseline = baseline, coupling = coupling, balloon = balloon, readout = readout}
```

The state $z_i$ is the drive to `RegionalVascular.rates` for region $i$. Two conventions differ from SPM12's. SPM12 integrates the logarithms of flow, volume, and deoxyhemoglobin, while this model uses the quantities themselves. And [`spm_gx_fmri.m`](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_gx_fmri.m) returns the signal change in percent, while `RegionalVascular.readout` returns a fraction.

## Priors

The priors are independent normal distributions, with the following means and variances ([`spm_dcm_fmri_priors.m`](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_dcm_fmri_priors.m)).

| Parameter | Mean | Variance |
|---|---|---|
| $A_{ij}$, $i \neq j$, included | $1/128$ | $e^{-p}$ |
| $A_{ii}$ | $0$ | $e^{-p}$ |
| entries of $B$, $C$, and $D$, included | $0$ | $1$ |
| log transit time of each region | $0$ | $1/256$ |
| log signal decay and log signal ratio | $0$ | $1/256$ |

The default log precision is $p = \log 64$. A connection that is not included has mean and variance zero, which fixes it at zero. For a single region, SPM12 interprets the connection mask differently, so a comparison with its output requires at least two regions.

```qvr
family ConnectionMask[Region : Nat, Input : Nat] : Type = {intrinsic : Bool[Fin Region, Fin Region], input_gain : Bool[Fin Input, Fin Region, Fin Region], drive : Bool[Fin Region, Fin Input], state_gain : Bool[Fin Region, Fin Region, Fin Region]}

family Parameters[Region : Nat, Input : Nat] : Type = {connections : Connections[Region, Input], log_transit : Real[Fin Region], log_decay : Real, log_signal_ratio : Real}

family PriorMoments[Region : Nat, Input : Nat] : Type = {mean : Parameters[Region, Input], variance : Parameters[Region, Input]}

define spm_default_log_precision() : Real !{} =
    return log(64.0)

define spm_matrix_priors[Region : Nat, Input : Nat](
    mask : ConnectionMask[Region, Input], log_precision : Real,
) : PriorMoments[Region, Input] !{} =
    let included = for i : Fin Region, j : Fin Region. real(i != j && mask.intrinsic[i, j])
    let allowed = for i : Fin Region, j : Fin Region. real(i == j || mask.intrinsic[i, j])
    let input_gain = for k : Fin Input, i : Fin Region, j : Fin Region. real(mask.input_gain[k, i, j])
    let drive = for i : Fin Region, j : Fin Input. real(mask.drive[i, j])
    let state_gain = for k : Fin Region, i : Fin Region, j : Fin Region. real(mask.state_gain[k, i, j])
    let zero_b = for k : Fin Input, i : Fin Region, j : Fin Region. 0.0
    let zero_c = for i : Fin Region, j : Fin Input. 0.0
    let zero_d = for k : Fin Region, i : Fin Region, j : Fin Region. 0.0
    let mean_edges : Connections[Region, Input] = {intrinsic = included / 128.0, input_gain = zero_b, drive = zero_c, state_gain = zero_d}
    let var_edges : Connections[Region, Input] = {intrinsic = allowed * exp(-log_precision), input_gain = input_gain, drive = drive, state_gain = state_gain}
    let transit_mean = for r : Fin Region. 0.0
    let transit_variance = for r : Fin Region. 1.0 / 256.0
    let mean : Parameters[Region, Input] = {connections = mean_edges, log_transit = transit_mean, log_decay = 0.0, log_signal_ratio = 0.0}
    let variance : Parameters[Region, Input] = {connections = var_edges, log_transit = transit_variance, log_decay = 1.0 / 256.0, log_signal_ratio = 1.0 / 256.0}
    return {mean = mean, variance = variance}
```

## Examples

In the first test, the input doubles the decay of the first region and the activity of the first region doubles that of the second. With $z = (2, -1)$ and $u = 2$, the rates are $(-1.25, -0.5)$. The second checks the prior moments for two regions with one connection between them.

```qvr
define neural_example() : Bool !{} =
    let p : Connections[2, 1] = {intrinsic = [[0.0, 0.25], [-0.5, 0.0]], input_gain = [[[0.34657359027997264, 0.0], [0.0, 0.0]]], drive = [[8.0], [-4.0]], state_gain = [[[0.0, 0.0], [0.0, 0.34657359027997264]], [[0.0, 0.0], [0.0, 0.0]]]}
    let rate <- neural_rates[2, 1](p, [2.0, -1.0], [2.0])
    return abs(rate[0] + 1.25) < 1e-14 && abs(rate[1] + 0.5) < 1e-14

test "modulation changes self-inhibition before the regional neural derivative" [numbers=float64] =
    expect neural_example()

define prior_example() : Bool !{} =
    let mask : ConnectionMask[2, 1] = {intrinsic = [[false, true], [false, true]], input_gain = [[[true, false], [false, false]]], drive = [[true], [false]], state_gain = [[[false, false], [false, false]], [[false, false], [true, false]]]}
    let precision <- spm_default_log_precision()
    let p <- spm_matrix_priors[2, 1](mask, precision)
    let a_mean : Real[Fin 2, Fin 2] = [[0.0, 0.0078125], [0.0, 0.0]]
    let a_var : Real[Fin 2, Fin 2] = [[0.015625, 0.015625], [0.0, 0.015625]]
    let d_var : Real[Fin 2, Fin 2, Fin 2] = [[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]]
    let difference = sum(sum(abs(p.mean.connections.intrinsic - a_mean))) + sum(sum(abs(p.variance.connections.intrinsic - a_var))) + sum(sum(sum(abs(p.variance.connections.state_gain - d_var))))
    return difference < 1e-14 && p.variance.connections.drive[0, 0] == 1.0 && p.variance.connections.drive[1, 0] == 0.0 && p.variance.connections.input_gain[0, 0, 0] == 1.0 && p.variance.log_decay == 0.00390625 && p.variance.log_transit[1] == 0.00390625 && p.variance.log_signal_ratio == 0.00390625

test "the SPM12 matrix priors match the included edges and mandatory self-connections" [numbers=float64] =
    expect prior_example()
```

## References

- Friston, K. J., Harrison, L., & Penny, W. (2003). Dynamic causal modelling. *NeuroImage*, 19(4), 1273–1302. [doi:10.1016/S1053-8119(03)00202-7](https://doi.org/10.1016/S1053-8119(03)00202-7)
