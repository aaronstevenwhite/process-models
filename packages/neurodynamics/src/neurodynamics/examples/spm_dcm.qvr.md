---
title: "Dynamic causal models for fMRI"
description: "States the SPM12 neural equations and connection priors for one-state DCM, pairing modulated regional dynamics with a revised vascular model."
---

A dynamic causal model of fMRI data is specified by its neural equation, its vascular model, and the priors on its parameters, and a comparison with a fit by SPM12 requires all three exactly as SPM12 states them. Dynamic causal modeling (DCM), introduced by [Friston et al. (2003)](https://doi.org/10.1016/S1053-8119(03)00202-7), estimates how regions influence one another and how an experiment changes those influences. It couples a differential equation for neural activity to a vascular model in each region.

This example states the equations and priors of the model with one neural state per region, as implemented in revision 7771 of SPM12. We read them from three files of that revision.

## Neural and vascular equations

Let $z$ be the neural state, with one entry per region, and $u$ the inputs. The connections depend on both,

$$
L(z,u)=A + \sum_j u_j B_j + \sum_k z_k D_k,
$$

where $A$ gives the connections without input, $B_j$ the change that input $j$ produces, and $D_k$ the change that activity in region $k$ produces. The term in $D_k$ is the nonlinear term of [Stephan et al. (2008, Eq. 4)](https://doi.org/10.1016/j.neuroimage.2008.04.262). Entry $(i, j)$ of each matrix is the effect of region $j$ on region $i$. The state then follows ([`spm_fx_fmri.m`](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_fx_fmri.m))

$$\dot z=\widetilde L(z,u)\,z+\tfrac{1}{16}\, C u, \qquad
\widetilde{L}_{ij} = \begin{cases} -\tfrac12 \exp(L_{ii}) & i = j\\ L_{ij} & i \neq j.\end{cases}$$

The exponential keeps each region's connection to itself negative, so that its activity decays in the absence of other influences. Since SPM12 adds the modulation to $L$ before it takes the exponential, modulation of a self-connection multiplies the rate of decay, whereas modulation of any other connection adds to the strength of that connection.

The vascular model is `RegionalVascular`, which composes three parts of [`fmri`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/fmri/src/fmri.qvr.md): the flow-inducing coupling, the balloon, and the revised readout. `vascular_parameters` fills in the constants of SPM12 and takes the three quantities that SPM12 estimates on a log scale. With log signal decay $\delta$ and log transit $\tau$, SPM12 uses a signal decay rate of $0.64\,e^{\delta}$ per second, a feedback rate of $0.32$ per second squared, and a transit time of $2\,e^{\tau}$ seconds. Since the coupling in `fmri` takes time constants, `vascular_parameters` passes the reciprocals of the two rates.

The neural equation is a state equation in the sense of [`neurodynamics.dynamics`](../dynamics.qvr.md). The module `Spm` has the signature `StateEquation` of that module, with the record `Connections` as its coupling and the equation above as its rate. `neural_rates` returns that rate, and `neural_trajectory` integrates the neural state under a constant input by passing `Spm` to the generic `trajectory`. The type checker establishes that `Spm` has the signature, and none of these functions has an effect or validates its arguments.

The block below defines the record of connections, `effective_matrix` for $\widetilde L$, the module `Spm` with the two functions that call it, the composed vascular model, and its parameters.

```qvr
import fmri.vascular as V
import neurodynamics.dynamics as Dynamics
import fmri.vascular.coupling as Coupling
import fmri.vascular.balloon as Balloon
import fmri.vascular.readout as Readout
import std.data as D

family Connections[Region : Nat, Input : Nat] : Type = {intrinsic : Real[Fin Region, Fin Region], input_gain : Real[Fin Input, Fin Region, Fin Region], drive : Real[Fin Region, Fin Input], state_gain : Real[Fin Region, Fin Region, Fin Region]}

define effective_matrix[Region : Nat, Input : Nat](
    p : Connections[Region, Input], state : Real[Fin Region], input : Real[Fin Input],
) : Real[Fin Region, Fin Region] !{} =
    let raw <- Dynamics.modulated_matrix[Region, Input](state, input, p.intrinsic, p.input_gain, p.state_gain)
    return for i : Fin Region, j : Fin Region. select(i == j, -0.5 * exp(raw[i, j]), raw[i, j])

#! SPM12's neural state equation, a module of `Dynamics.StateEquation` whose
#! couplings are the connections above.
module Spm : Dynamics.StateEquation
    export family Coupling[State : Nat, Input : Nat] : Type = Connections[State, Input]
    export define rate[State : Nat, Input : Nat](p : Coupling[State, Input], state : Real[Fin State], input : Real[Fin Input]) : Real[Fin State] !{} =
        let matrix <- effective_matrix[State, Input](p, state, input)
        return matmul(matrix, state) + matmul(p.drive, input) / 16.0

define neural_rates[Region : Nat, Input : Nat](
    p : Connections[Region, Input], state : Real[Fin Region], input : Real[Fin Input],
) : Real[Fin Region] !{} =
    Spm.rate[Region, Input](p, state, input)

#! The neural states of the regions under a constant input, through the
#! generic trajectory of a state equation.
define neural_trajectory[Region : Nat, Input : Nat, Time : Nat](
    p : Connections[Region, Input], initial : Real[Fin Region], times : Real[Fin Time], input : Real[Fin Input],
) : Real[Fin Time, Fin Region] !{} =
    Dynamics.trajectory[Region, Input, Time](Spm, p, initial, times, input)

module RegionalVascular = V.Compose(Coupling.FlowInducing, Balloon.Windkessel, Readout.RevisedReadout)

define vascular_parameters(log_decay : Real, log_transit : Real, log_signal_ratio : Real) : RegionalVascular.Parameters !{} =
    let baseline : V.Baseline = {extraction = 0.4, resting_volume = 0.04}
    let coupling : Coupling.FlowInducing.Parameters = {efficacy = 1.0, signal_decay = 1.0 / (0.64 * exp(log_decay)), feedback = 1.0 / 0.32}
    let balloon : Balloon.Windkessel.Parameters = {transit = 2.0 * exp(log_transit), stiffness = 0.32}
    let readout : Readout.RevisedReadout.Parameters = {echo_time = 0.04, ratio = exp(log_signal_ratio), relaxation_slope = 25.0, frequency_offset = 40.3}
    return {baseline = baseline, coupling = coupling, balloon = balloon, readout = readout}
```

The state $z_i$ is the drive to `RegionalVascular.rates` for region $i$. No definition in this example composes the neural and vascular rates into one system. The last test of this example evaluates `vascular_parameters` and drives the vascular rates with a neural state.

Two conventions differ from those of SPM12. First, SPM12 integrates the logarithms of flow, volume, and deoxyhemoglobin, while this model uses the quantities themselves. Second, [`spm_gx_fmri.m`](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_gx_fmri.m) returns the signal change in percent, with a resting venous volume of $4$, while `RegionalVascular.readout` returns a fraction, with a resting volume of $0.04$.

## Priors

The priors are independent normal distributions. The table below gives their means and variances for the model with one neural state per region ([`spm_dcm_fmri_priors.m`](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_dcm_fmri_priors.m)), where *included* means that the caller's mask marks the connection as present. Every region has a self-connection whether or not the mask includes it.

| Parameter | Mean | Variance |
|---|---|---|
| $A_{ij}$, $i \neq j$, included | $1/128$ | $e^{-p}$ |
| $A_{ii}$ | $0$ | $e^{-p}$ |
| entries of $B$, $C$, and $D$, included | $0$ | $1$ |
| log transit time of each region | $0$ | $1/256$ |
| log signal decay and log signal ratio | $0$ | $1/256$ |

The default log precision is $p = \log 64$, and so the default variance of each entry of $A$ is $1/64$. A connection that is not included has mean and variance zero, which fixes it at zero. The log signal decay and the log signal ratio are each a single parameter shared by all regions.

For a single region, the mask on $A$ is a scalar, which satisfies MATLAB's `isvector`. SPM12 then takes the branch that it otherwise reserves for a vector-valued $A$, and that branch assigns different moments. A comparison with its output thus requires at least two regions.

`spm_matrix_priors` computes the table from a mask and a log precision, and it has no effect. `spm_prior[Region, Input]` states the same prior as a program. It samples an independent standard normal variable for every parameter and returns each parameter as its prior mean plus its prior standard deviation times its draw, which the private `standardized` computes. An included connection is thus normal with the moments of the table, and a connection that the mask leaves out has a standard deviation of zero and stays at exactly zero.

The block below defines the mask, the parameters, the prior moments, `spm_matrix_priors`, and the prior program.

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

object Prior : FinSet 1
object Statistic : Real 1

#! The parameters at `moments` moved by standard normal draws: each is its
#! mean plus its standard deviation times its draw.
define standardized[Region : Nat, Input : Nat](
    moments : PriorMoments[Region, Input], intrinsic : Real[Fin Region, Fin Region], input_gain : Real[Fin Input, Fin Region, Fin Region],
    drive : Real[Fin Region, Fin Input], state_gain : Real[Fin Region, Fin Region, Fin Region], transit : Real[Fin Region], decay : Real, ratio : Real,
) : Parameters[Region, Input] !{} =
    let mean = moments.mean
    let deviation = moments.variance
    let connections : Connections[Region, Input] = {intrinsic = mean.connections.intrinsic + sqrt(deviation.connections.intrinsic) * intrinsic, input_gain = mean.connections.input_gain + sqrt(deviation.connections.input_gain) * input_gain, drive = mean.connections.drive + sqrt(deviation.connections.drive) * drive, state_gain = mean.connections.state_gain + sqrt(deviation.connections.state_gain) * state_gain}
    return {connections = connections, log_transit = mean.log_transit + sqrt(deviation.log_transit) * transit, log_decay = mean.log_decay + sqrt(deviation.log_decay) * decay, log_signal_ratio = mean.log_signal_ratio + sqrt(deviation.log_signal_ratio) * ratio}

#! The prior as a program: every parameter is its prior mean plus its prior
#! standard deviation times an independent standard normal draw, so that an
#! included connection is normal with the moments of the table and a
#! connection the mask leaves out stays at zero.
program spm_prior[Region : Nat, Input : Nat](mask : ConnectionMask[Region, Input], log_precision : Real) : Prior -> Parameters[Region, Input]
    let moments <- spm_matrix_priors(mask, log_precision)
    let mean = moments.mean
    let zero_a = 0.0 * mean.connections.intrinsic
    let zero_b = 0.0 * mean.connections.input_gain
    let zero_c = 0.0 * mean.connections.drive
    let zero_d = 0.0 * mean.connections.state_gain
    let zero_r = 0.0 * mean.log_transit
    let z_intrinsic <- sample Normal(loc=zero_a, scale=1.0)
    let z_input_gain <- sample Normal(loc=zero_b, scale=1.0)
    let z_drive <- sample Normal(loc=zero_c, scale=1.0)
    let z_state_gain <- sample Normal(loc=zero_d, scale=1.0)
    let z_transit <- sample Normal(loc=zero_r, scale=1.0)
    let z_decay <- sample Normal(loc=0.0, scale=1.0)
    let z_ratio <- sample Normal(loc=0.0, scale=1.0)
    let drawn <- standardized(moments, z_intrinsic, z_input_gain, z_drive, z_state_gain, z_transit, z_decay, z_ratio)
    return drawn
```

## Examples

In the first test, the input doubles the rate of decay of the first region, and the activity of the first region doubles that of the second. Both modulations equal $\tfrac12 \log 2$ per unit, and they are applied at $u = 2$ and $z_1 = 2$, so that each adds $\log 2$ to a diagonal entry of $L$ that starts at zero. With $z = (2, -1)$, the rates are $(-1.25, -0.5)$, which the test checks to within $10^{-14}$.

The second test integrates one region with `neural_trajectory`. With $A = \log 2$ the self-connection is $-\tfrac12 \times 2 = -1$, and a drive of 8 under an input of 1 enters as $8/16$, so that the state follows $\dot z = -z + \tfrac12$. From zero it reaches $(1 - e^{-1})/2 = 0.31606027941427883$ at time 1, which the test checks to within $10^{-8}$.

The third test checks the prior moments for two regions with one included connection between them, from the second region to the first. It compares the mean and variance of $A$ and the variance of $D$ entry by entry, and it checks selected variances of $B$ and $C$ and the three vascular variances.

The fourth test draws `spm_prior` once for the same mask under a fixed seed. It requires seven of the connections that the mask leaves out to be exactly zero, and it requires six included connections and self-connections and the log signal decay to differ from their prior means. The test thus checks which parameters vary in a draw.

The fifth test checks the spread of a draw. For 20 regions with every connection in $A$ included, it draws `spm_prior` once under a fixed seed and takes the mean square of the deviations of the 400 entries of $A$ from their prior means. That mean square must lie within $0.00442$ of the prior variance $1/64$, a tolerance of four standard errors, where the standard error is $(1/64)\sqrt{2/400}$. A standard deviation half or twice that of the prior would fall outside the tolerance, as would the variance taken as the standard deviation, which `checks/test_reference_values.py` confirms.

The sixth test evaluates the vascular model. With the three log parameters at zero, `vascular_parameters` gives a signal decay of $1.5625$, a feedback of $3.125$, a transit time of $2$, and a ratio of $1$, and `RegionalVascular.valid` accepts them. At rest, with each component of the neural state $z = (2, -1)$ of the first test as a drive, the vascular rates equal the drive in the vasodilatory signal and are zero in every other component. With the three log parameters at $(\log 2, \log 0.5, \log 1.5)$, the signal decay is $0.78125$, the transit time is $1$, and the ratio is $1.5$.

```qvr
define neural_example() : Bool !{} =
    let p : Connections[2, 1] = {intrinsic = [[0.0, 0.25], [-0.5, 0.0]], input_gain = [[[0.34657359027997264, 0.0], [0.0, 0.0]]], drive = [[8.0], [-4.0]], state_gain = [[[0.0, 0.0], [0.0, 0.34657359027997264]], [[0.0, 0.0], [0.0, 0.0]]]}
    let rate <- neural_rates[2, 1](p, [2.0, -1.0], [2.0])
    return abs(rate[0] + 1.25) < 1e-14 && abs(rate[1] + 0.5) < 1e-14

test "modulation changes self-inhibition before the regional neural derivative" [numbers=float64] =
    expect neural_example()

#! One region with log self-inhibition log 2, so that its self-connection is
#! -0.5 * 2 = -1, and drive 8 under input 1, scaled by 1/16: the state obeys
#! z' = -z + 1/2 and from 0 reaches (1 - e^-1) / 2 at time 1.
define neural_path() : Real !{} =
    let p : Connections[1, 1] = {intrinsic = [[log(2.0)]], input_gain = [[[0.0]]], drive = [[8.0]], state_gain = [[[0.0]]]}
    let path <- neural_trajectory[1, 1, 2](p, [0.0], [0.0, 1.0], [1.0])
    return path[1, 0]

test "the neural trajectory of one self-inhibited region approaches half the drive" [numbers=float64] =
    expect neural_path() == 0.31606027941427883 within 1e-8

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

define two_region_mask() : ConnectionMask[2, 1] !{} =
    return {intrinsic = [[false, true], [false, true]], input_gain = [[[true, false], [false, false]]], drive = [[true], [false]], state_gain = [[[false, false], [false, false]], [[false, false], [true, false]]]}

#! A seeded draw from the prior of the two-region mask: the connections the
#! mask leaves out are exactly zero, and the included ones and the
#! self-connections are drawn away from their means.
program prior_draw() : Prior -> Statistic
    let mask <- two_region_mask()
    let precision <- spm_default_log_precision()
    let p <- program spm_prior[2, 1](mask, precision)
    let a = p.connections.intrinsic
    let b = p.connections.input_gain
    let c = p.connections.drive
    let d = p.connections.state_gain
    let excluded = a[1, 0] == 0.0 && b[0, 0, 1] == 0.0 && b[0, 1, 0] == 0.0 && b[0, 1, 1] == 0.0 && c[1, 0] == 0.0 && d[0, 0, 0] == 0.0 && d[1, 1, 1] == 0.0
    let drawn = a[0, 1] != 0.0078125 && a[0, 0] != 0.0 && a[1, 1] != 0.0 && b[0, 0, 0] != 0.0 && c[0, 0] != 0.0 && d[1, 1, 0] != 0.0 && p.log_decay != 0.0
    let outcome = real(excluded && drawn)
    return outcome

test "a draw from the prior leaves out the connections the mask excludes" [numbers=float64, seed=7] =
    expect prior_draw() == 1.0 within 1e-12

define full_mask() : ConnectionMask[20, 1] !{} =
    return {intrinsic = for i : Fin 20, j : Fin 20. true, input_gain = for k : Fin 1, i : Fin 20, j : Fin 20. false, drive = for i : Fin 20, j : Fin 1. false, state_gain = for k : Fin 20, i : Fin 20, j : Fin 20. false}

#! Twenty regions with every intrinsic connection included: the 400
#! intrinsic connections are independent with prior variance 1/64, so the
#! mean square of their deviations from the prior means has mean 1/64 =
#! 0.015625 and standard error (1/64) sqrt(2/400) = 0.0011049. The
#! tolerance is four standard errors, 0.00442, so that half or twice the
#! prior's standard deviation (mean square 0.0039 or 0.0625), or the
#! variance taken as the standard deviation (1/4096), fails
#! (checks/test_reference_values.py).
program prior_spread() : Prior -> Statistic
    let mask <- full_mask()
    let precision <- spm_default_log_precision()
    let moments <- spm_matrix_priors[20, 1](mask, precision)
    let p <- program spm_prior[20, 1](mask, precision)
    let deviation = p.connections.intrinsic - moments.mean.connections.intrinsic
    let spread = sum(sum(deviation * deviation)) / 400.0
    return spread

test "the intrinsic connections of a prior draw spread with the prior variance" [numbers=float64, seed=11] =
    expect prior_spread() == 0.015625 within 0.00442

define vascular_example() : Bool !{} =
    let p <- vascular_parameters(0.0, 0.0, 0.0)
    let q <- vascular_parameters(log(2.0), log(0.5), log(1.5))
    let valid <- RegionalVascular.valid(p)
    let rest <- RegionalVascular.rest(p)
    let first <- RegionalVascular.rates(p, rest, 2.0)
    let second <- RegionalVascular.rates(p, rest, -1.0)
    let first_signal : Real[Coupling.FlowInducing.Component] = [2.0, 0.0]
    let second_signal : Real[Coupling.FlowInducing.Component] = [-1.0, 0.0]
    let first_at = case { coupled(c) => first_signal[c], venous(_) => 0.0 }
    let second_at = case { coupled(c) => second_signal[c], venous(_) => 0.0 }
    let first_expected = for k : RegionalVascular.Component. first_at(k)
    let second_expected = for k : RegionalVascular.Component. second_at(k)
    let constants = abs(p.coupling.signal_decay - 1.5625) < 1e-12 && abs(p.coupling.feedback - 3.125) < 1e-12 && p.balloon.transit == 2.0 && p.readout.ratio == 1.0
    let scaled = abs(q.coupling.signal_decay - 0.78125) < 1e-12 && abs(q.balloon.transit - 1.0) < 1e-12 && abs(q.readout.ratio - 1.5) < 1e-12
    case (first, second)
        (D.Ok(a), D.Ok(b)) =>
            return valid && constants && scaled && sum(abs(a - first_expected)) == 0.0 && sum(abs(b - second_expected)) == 0.0
        _ =>
            return false

test "the SPM12 vascular constants are valid and a neural state drives only the vasodilatory signal at rest" [numbers=float64] =
    expect vascular_example()
```

## References

- Friston, K. J., Harrison, L., & Penny, W. (2003). Dynamic causal modelling. *NeuroImage*, 19(4), 1273–1302. [doi:10.1016/S1053-8119(03)00202-7](https://doi.org/10.1016/S1053-8119(03)00202-7)
- Stephan, K. E., Kasper, L., Harrison, L. M., Daunizeau, J., den Ouden, H. E. M., Breakspear, M., & Friston, K. J. (2008). Nonlinear dynamic causal models for fMRI. *NeuroImage*, 42(2), 649–662. [doi:10.1016/j.neuroimage.2008.04.262](https://doi.org/10.1016/j.neuroimage.2008.04.262)
