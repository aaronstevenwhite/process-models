---
title: "The Jansen–Rit cortical column"
description: "Builds the three-population Jansen–Rit column from synaptic filters and checks its drive rates and impulse response against hand calculations."
---

[Jansen and Rit (1995)](https://doi.org/10.1007/BF00199471) model a cortical column as three populations: pyramidal cells, whose activity dominates the electroencephalogram, and the excitatory (spiny stellate) and inhibitory interneurons that they project to and receive input from. This example builds the model from the [synaptic filters](../synapses.qvr.md), in the form given in equations 4–8 of [Aburn et al. (2012)](https://doi.org/10.3389/fphys.2012.00331).

Let $v_s$ and $v_i$ be the potentials of the stellate and inhibitory cells. The potential of the pyramidal cells is the difference $v_p = v_e - v_h$ between an excitatory and an inhibitory contribution, and each of the four follows a filter $F$ with the gain and rate constant of its synapse, where $\dot x = F(x, r)$ for input rate $r$:

$$
\begin{aligned}
\dot x_s &= F_e\big(x_s,\; c_1 S(v_p) + d_s\big) & \dot x_e &= F_e\big(x_e,\; c_2 S(v_s) + d_p\big)\\
\dot x_i &= F_e\big(x_i,\; c_3 S(v_p)\big) & \dot x_h &= F_i\big(x_h,\; c_4 S(v_i)\big).
\end{aligned}
$$

Here, $x$ is a potential with its velocity, $F_e$ and $F_i$ are the excitatory and inhibitory filters, and $S$ is the sigmoid. The constants $c_1$ to $c_4$ are the strengths of the connections, in the order `to_stellate`, `from_stellate`, `to_interneuron`, and `from_interneuron`. Input from outside the column can reach the stellate cells ($d_s$), the pyramidal cells ($d_p$), or both. The parameters are those of table 1 of Aburn et al. (2012), with potentials in millivolts and time in seconds.

```qvr
import neurodynamics.synapses as S

record ColumnParameters {excitatory : S.Synapse, inhibitory : S.Synapse, firing : S.Population, to_stellate : Real, from_stellate : Real, to_interneuron : Real, from_interneuron : Real}

record ColumnState {stellate : S.FilterState, pyramidal_excitation : S.FilterState, pyramidal_inhibition : S.FilterState, interneuron : S.FilterState}

record ColumnDrive {stellate : Real, pyramidal : Real}

define cortical_column_parameters() : ColumnParameters !{} =
    return {excitatory = {gain = 3.25, rate = 100.0}, inhibitory = {gain = 22.0, rate = 50.0}, firing = {maximum = 5.0, midpoint = 6.0, slope = 0.56}, to_stellate = 135.0, from_stellate = 108.0, to_interneuron = 33.75, from_interneuron = 33.75}

define pyramidal_voltage(state : ColumnState) : Real !{} =
    return state.pyramidal_excitation.voltage - state.pyramidal_inhibition.voltage

define column_rates(p : ColumnParameters, x : ColumnState, drive : ColumnDrive) : ColumnState !{} =
    let voltage <- pyramidal_voltage(x)
    let pyramidal <- S.firing_rate(p.firing, voltage)
    let stellate <- S.firing_rate(p.firing, x.stellate.voltage)
    let interneuron <- S.firing_rate(p.firing, x.interneuron.voltage)
    let to_stellate <- S.filter_rate(p.excitatory, x.stellate, p.to_stellate * pyramidal + drive.stellate)
    let to_pyramidal <- S.filter_rate(p.excitatory, x.pyramidal_excitation, p.from_stellate * stellate + drive.pyramidal)
    let inhibition <- S.filter_rate(p.inhibitory, x.pyramidal_inhibition, p.from_interneuron * interneuron)
    let to_interneuron <- S.filter_rate(p.excitatory, x.interneuron, p.to_interneuron * pyramidal)
    return {stellate = to_stellate, pyramidal_excitation = to_pyramidal, pyramidal_inhibition = inhibition, interneuron = to_interneuron}

define drive_rates(p : ColumnParameters, drive : ColumnDrive) : ColumnState !{} =
    let stellate <- S.drive_rate(p.excitatory, drive.stellate)
    let pyramidal <- S.drive_rate(p.excitatory, drive.pyramidal)
    let zero : S.FilterState = {voltage = 0.0, velocity = 0.0}
    return {stellate = stellate, pyramidal_excitation = pyramidal, pyramidal_inhibition = zero, interneuron = zero}
```

`column_rates` gives the rates of all eight components and can be passed to a solver for ordinary differential equations. If the external input includes noise, `drive_rates` gives the coefficients with which the noise enters those components.

## Examples

With the sigmoid's midpoint at zero and all potentials at zero, every population fires at half its maximum of 5, and each acceleration is the product of gain, rate constant, and input. For the stellate cells, with $d_s = 3$, it is $3.25 \times 100 \times (135 \times 2.5 + 3) = 110662.5$.

The excitatory impulse response peaks at $1/\kappa = 0.01$ seconds with height $3.25/e \approx 1.196$ millivolts, and it is zero before the input.

```qvr
define stationary_fixture() : Bool !{} =
    let p <- cortical_column_parameters()
    let params : ColumnParameters = {excitatory = p.excitatory, inhibitory = p.inhibitory, firing = {maximum = 5.0, midpoint = 0.0, slope = 1.0}, to_stellate = p.to_stellate, from_stellate = p.from_stellate, to_interneuron = p.to_interneuron, from_interneuron = p.from_interneuron}
    let zero : S.FilterState = {voltage = 0.0, velocity = 0.0}
    let state : ColumnState = {stellate = zero, pyramidal_excitation = zero, pyramidal_inhibition = zero, interneuron = zero}
    let rate <- column_rates(params, state, {stellate = 3.0, pyramidal = 6.0})
    let injection <- drive_rates(params, {stellate = 3.0, pyramidal = 6.0})
    return rate.stellate.velocity == 110662.5 && rate.pyramidal_excitation.velocity == 89700.0 && rate.pyramidal_inhibition.velocity == 92812.5 && rate.interneuron.velocity == 27421.875 && injection.stellate.velocity == 975.0 && injection.pyramidal_excitation.velocity == 1950.0 && injection.pyramidal_inhibition.velocity == 0.0

test "each cortical population receives the stated local and external drive" [numbers=float64] =
    expect stationary_fixture()

define excitatory_impulse(lag : Real) : Real !{} =
    let p <- cortical_column_parameters()
    S.impulse(p.excitatory, lag)

test "the synaptic impulse peaks at one time constant" [numbers=float64] =
    expect excitatory_impulse(0.01) == 1.1956081838071875 within 1e-14

test "a synaptic impulse cannot precede its drive" [numbers=float64] =
    expect excitatory_impulse(-0.01) == 0.0 within 1e-15
```

## References

- Aburn, M. J., Holmes, C. A., Roberts, J. A., Boonstra, T. W., & Breakspear, M. (2012). Critical fluctuations in cortical models near instability. *Frontiers in Physiology*, 3, 331. [doi:10.3389/fphys.2012.00331](https://doi.org/10.3389/fphys.2012.00331)
- Jansen, B. H., & Rit, V. G. (1995). Electroencephalogram and visual evoked potential generation in a mathematical model of coupled cortical columns. *Biological Cybernetics*, 73(4), 357–366. [doi:10.1007/BF00199471](https://doi.org/10.1007/BF00199471)
