---
title: "The Jansen–Rit cortical column"
description: "Builds and integrates the three-population Jansen–Rit column with a time-varying external drive."
---

This example integrates the response of a cortical column to a drive that varies from moment to moment. [Jansen and Rit (1995)](https://doi.org/10.1007/BF00199471) model a column as three populations: pyramidal cells, whose activity dominates the electroencephalogram, and the excitatory (spiny stellate) and inhibitory interneurons that they project to and receive input from.

This example builds that model from the [synaptic filters](../synapses.qvr.md) and integrates it under a deterministic drive. We follow the form that [Aburn et al. (2012, eqs. 4–8)](https://doi.org/10.3389/fphys.2012.00331) give the model: four second-order filters, written as a first-order system with eight components.

## The column equations

Let $v_s$ and $v_i$ be the potentials of the stellate cells and the inhibitory interneurons. The potential of the pyramidal cells is the difference $v_p = v_e - v_h$ between an excitatory and an inhibitory contribution. Each of the four potentials follows a filter $F$ with the gain and rate constant of its synapse, where $\dot x = F(x, r)$ for an input rate $r$:

$$
\begin{aligned}
\dot x_s &= F_e\big(x_s,\; c_1 S(v_p) + d_s\big) & \dot x_e &= F_e\big(x_e,\; c_2 S(v_s) + d_p\big)\\
\dot x_i &= F_e\big(x_i,\; c_3 S(v_p)\big) & \dot x_h &= F_i\big(x_h,\; c_4 S(v_i)\big).
\end{aligned}
$$

Here, each $x$ is a potential together with its velocity, $F_e$ and $F_i$ are the excitatory and inhibitory filters (`filter_rate` in the synapse module), and $S$ is the sigmoid (`firing_rate`). The constants $c_1$ to $c_4$ are the strengths of the connections, in the order `to_stellate`, `from_stellate`, `to_interneuron`, and `from_interneuron`. Input from outside the column can reach the stellate cells ($d_s$), the pyramidal cells ($d_p$), or both, and the record `ColumnDrive` holds one rate for each.

`cortical_column_parameters` returns the values in Table 1 of Aburn et al. (2012), with potentials in millivolts and time in seconds. The two gains are $3.25$ and $22$ millivolts, the two rate constants are $100$ and $50$ per second, and the connection strengths are $135$, $108$, $33.75$, and $33.75$. The sigmoid has its midpoint at $6$ millivolts and a slope of $0.56$ per millivolt, and its maximum of $5$ per second is twice the half-maximum rate $e_0 = 2.5$ that the table lists.

The block below defines the records for the parameters, the state, and the drive, along with three functions. `pyramidal_voltage` returns $v_p$, and `column_rates` returns the derivatives of the eight components of the column state. If the external drive includes noise, `drive_rates` returns the coefficients with which the noise enters those components.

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

## Driven trajectories

For a deterministic drive, `column_trajectory` takes a function from time to the two drive rates and integrates `column_rates` with the builtin `odeint`. The time grid must be nonempty and strictly increasing or strictly decreasing, and the initial state is the state at its first time. The adaptive Tsit5 solver evaluates the drive at intermediate stages and returns one column state for each requested time.

```qvr
define column_trajectory[Time : Nat](
    p : ColumnParameters, initial : ColumnState, times : Real[Fin Time],
    drive_at : Real -> ColumnDrive !{},
) : ColumnState[Fin Time] !{} =
    return odeint(field, initial, times, method="tsit5")
where
    define field(time : Real, state : ColumnState) : ColumnState !{} =
        let drive <- drive_at(time)
        column_rates(p, state, drive)
```

```qvr
object Column : FinSet 1

#! A noisy drive: `noise` scales two independent white noises added to the
#! stellate and pyramidal drives, which enter the column as `drive_rates`
#! says. Row k of `innovations` holds the standard normal draws of step k.
define column_path[Step : Nat, Time : Nat](
    p : ColumnParameters, initial : ColumnState, times : Real[Fin Time],
    drive : ColumnDrive, noise : ColumnDrive, innovations : Real[Fin Step, Fin 2],
) : ColumnState[Fin Time] !{} =
    return sdeint(field, intensity, initial, times, innovations, noise="general", additive=true)
where
    define field(time : Real, state : ColumnState) : ColumnState !{} =
        column_rates(p, state, drive)
    define intensity(time : Real, state : ColumnState) : ColumnState[Fin 2] !{} =
        let stellate_noise : ColumnDrive = {stellate = noise.stellate, pyramidal = 0.0}
        let pyramidal_noise : ColumnDrive = {stellate = 0.0, pyramidal = noise.pyramidal}
        let stellate <- drive_rates(p, stellate_noise)
        let pyramidal <- drive_rates(p, pyramidal_noise)
        return [stellate, pyramidal]

#! The mean square stellate potential over the second half of the times,
#! along the path that `innovations` drive.
define stellate_power[Step : Nat, Time : Nat](
    p : ColumnParameters, initial : ColumnState, times : Real[Fin Time], drive : ColumnDrive, noise : ColumnDrive,
    first : Real[Fin Step], second : Real[Fin Step],
) : Real !{} =
    let innovations = for k : Fin Step, j : Fin 2. select(j == 0, first[k], second[k])
    let path <- column_path[Step, Time](p, initial, times, drive, noise, innovations)
    let voltages = map(path, state -> state.stellate.voltage)
    let later = for t : Fin Time. real(2 * int(t) >= length(times))
    return sum(later * voltages * voltages) / sum(later)
```

## Examples

The first test checks the derivatives at a state where they can be computed by hand. It replaces the sigmoid of Table 1 with one whose midpoint is zero and whose slope is one, so that with all potentials at zero every population fires at exactly half its maximum of $5$. Each acceleration is then the product of gain, rate constant, and input. For the stellate cells, with $d_s = 3$, it is $3.25 \times 100 \times (135 \times 2.5 + 3) = 110662.5$.

The test compares all four accelerations and three entries of `drive_rates` with their exact values. Since every potential and velocity is zero at this state, the test constrains the connection strengths and the coefficient of the input, and it leaves the damping terms of the filters to the trajectory test below.

The excitatory impulse response peaks at $1/\kappa = 0.01$ seconds with height $3.25/e \approx 1.196$ millivolts, and it is zero before the input. The second test compares the response at $0.01$ seconds with this height to within $10^{-14}$, and the third checks that the response at a lag of $-0.01$ seconds is zero to within $10^{-15}$. The fourth locates the maximum by checking that the responses at $0.009$ and $0.011$ seconds are both lower than the response at $0.01$ seconds. The fifth checks that the response before the drive is exactly zero.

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

test "the synaptic impulse is lower on either side of one time constant" [numbers=float64] =
    expect excitatory_impulse(0.009) < excitatory_impulse(0.01) && excitatory_impulse(0.011) < excitatory_impulse(0.01)

define impulse_before_drive() : Bool !{} =
    let value <- excitatory_impulse(-0.01)
    return value == 0.0

test "a synaptic impulse is exactly zero before its drive" [numbers=float64] =
    expect impulse_before_drive()
```

The trajectory test disconnects the populations by setting the four connection strengths to zero, so that each filter can be compared with a closed-form solution. It uses unit gain and unit rate constant, and it measures elapsed time $s$ from the first requested time, which is $2$.

The stellate filter starts at potential $2$ and velocity $0$ under the quadratic input $4 + 4s + s^2$, for which its potential is $2 + s^2$. The pyramidal excitation is unforced and starts at potential $3$ and velocity $-1$, and so its potential is $(3 + 2s)e^{-s}$. The test compares the integrated state with the first solution at $s = 0.2$ and $s = 0.5$ to within $10^{-7}$, and with the second at $s = 0.5$ to within $10^{-5}$.

This test exercises the damping terms that the first test does not reach, though at $\kappa = 1$ it cannot distinguish $\kappa$ from $\kappa^2$ in those terms. A test in [`neurodynamics.synapses`](../synapses.qvr.md) separates the two at $\kappa = 100$. No test in this example integrates the coupled column at the parameters of Table 1, and so the behavior of the coupled column at those parameters remains unchecked here.

```qvr
define trajectory_example() : Bool !{} =
    let synapse : S.Synapse = {gain = 1.0, rate = 1.0}
    let firing : S.Population = {maximum = 5.0, midpoint = 6.0, slope = 0.56}
    let params : ColumnParameters = {excitatory = synapse, inhibitory = synapse, firing = firing, to_stellate = 0.0, from_stellate = 0.0, to_interneuron = 0.0, from_interneuron = 0.0}
    let zero : S.FilterState = {voltage = 0.0, velocity = 0.0}
    let stellate : S.FilterState = {voltage = 2.0, velocity = 0.0}
    let pyramidal : S.FilterState = {voltage = 3.0, velocity = -1.0}
    let initial : ColumnState = {stellate = stellate, pyramidal_excitation = pyramidal, pyramidal_inhibition = zero, interneuron = zero}
    let states <- column_trajectory[3](params, initial, [2.0, 2.2, 2.5], polynomial_drive)
    let start = states[0]
    let middle = states[1]
    let later = states[2]
    let initial_ok = start.stellate.voltage == 2.0 && start.pyramidal_excitation.velocity == -1.0
    let driven_ok = abs(middle.stellate.voltage - 2.04) < 1e-7 && abs(later.stellate.voltage - 2.25) < 1e-7 && abs(later.stellate.velocity - 1.0) < 1e-7
    let decay = exp(-0.5)
    let unforced_ok = abs(later.pyramidal_excitation.voltage - 4.0 * decay) < 1e-5 && abs(later.pyramidal_excitation.velocity + 2.0 * decay) < 1e-5
    return initial_ok && driven_ok && unforced_ok && later.pyramidal_inhibition.voltage == 0.0
where
    define polynomial_drive(time : Real) : ColumnDrive !{} =
        let elapsed = time - 2.0
        return {stellate = 4.0 + 4.0 * elapsed + elapsed * elapsed, pyramidal = 0.0}

test "the column trajectory follows the external drive from its initial state" [numbers=float64] =
    expect trajectory_example()

define disconnected() : ColumnParameters !{} =
    let synapse : S.Synapse = {gain = 1.0, rate = 1.0}
    let firing : S.Population = {maximum = 5.0, midpoint = 6.0, slope = 0.56}
    return {excitatory = synapse, inhibitory = synapse, firing = firing, to_stellate = 0.0, from_stellate = 0.0, to_interneuron = 0.0, from_interneuron = 0.0}

define rest() : ColumnState !{} =
    let zero : S.FilterState = {voltage = 0.0, velocity = 0.0}
    return {stellate = zero, pyramidal_excitation = zero, pyramidal_inhibition = zero, interneuron = zero}

define one_step(z : Real) : Bool !{} =
    let params <- disconnected()
    let initial <- rest()
    let drive : ColumnDrive = {stellate = 0.0, pyramidal = 0.0}
    let noise : ColumnDrive = {stellate = 2.0, pyramidal = 3.0}
    let path <- column_path[1, 2](params, initial, [0.0, 0.25], drive, noise, [[z, -z]])
    let after = path[1]
    return after.stellate.velocity == 2.0 * 0.5 * z && after.pyramidal_excitation.velocity == -3.0 * 0.5 * z && after.stellate.voltage == 0.0 && after.interneuron.velocity == 0.0

test "one noisy step moves each driven velocity by its noise scale times the Brownian increment" [numbers=float64] =
    expect one_step(1.5)

define quiet() : ColumnDrive !{} =
    return {stellate = 0.0, pyramidal = 0.0}

define stellate_noise() : ColumnDrive !{} =
    return {stellate = 2.0, pyramidal = 0.0}

define long_grid() : Real[Fin 160001] !{} =
    return for t : Fin 160001. 0.05 * real(t)

object Steps : FinSet 160000

#! The disconnected column under a noisy stellate drive, its innovations
#! drawn as latents of the program.
#! At step 0.05 the Euler-Maruyama chain's stationary variance is
#! 1.0263153458419736 (a discrete Lyapunov equation), and the mean square
#! over the last 80000 steps has standard error 0.0358 (exact Gaussian
#! autocovariances); the tolerance is four standard errors, so a noise
#! scale 10% too large (variance 1.2418) fails.
program stationary_power() : Column -> Column
    let first : Steps <- sample Normal(loc=0.0, scale=1.0)
    let second : Steps <- sample Normal(loc=0.0, scale=1.0)
    let params <- disconnected()
    let initial <- rest()
    let times <- long_grid()
    let drive <- quiet()
    let noise <- stellate_noise()
    let power <- stellate_power(params, initial, times, drive, noise, first, second)
    return power

test "a disconnected filter under white noise of scale 2 has stationary variance 1" [numbers=float64, seed=31] =
    expect stationary_power() == 1.0263153458419736 within 0.1433
```

## References

- Aburn, M. J., Holmes, C. A., Roberts, J. A., Boonstra, T. W., & Breakspear, M. (2012). Critical fluctuations in cortical models near instability. *Frontiers in Physiology*, 3, 331. [doi:10.3389/fphys.2012.00331](https://doi.org/10.3389/fphys.2012.00331)
- Jansen, B. H., & Rit, V. G. (1995). Electroencephalogram and visual evoked potential generation in a mathematical model of coupled cortical columns. *Biological Cybernetics*, 73(4), 357–366. [doi:10.1007/BF00199471](https://doi.org/10.1007/BF00199471)
