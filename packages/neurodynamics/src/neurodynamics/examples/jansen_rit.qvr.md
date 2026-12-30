---
title: "The Jansen–Rit cortical column"
description: "Builds and integrates the three-population Jansen–Rit column with a time-varying external drive."
---

The response of a cortical column to a drive that varies from moment to moment has no closed form, and it must be integrated numerically, whether the drive is a known function of time or includes noise. In the account that [Aburn et al. (2012)](https://doi.org/10.3389/fphys.2012.00331) give of the model of [Jansen and Rit (1995)](https://doi.org/10.1007/BF00199471), a column has three populations: pyramidal cells, excitatory interneurons, and inhibitory interneurons. The activity of the pyramidal cells is most closely associated with the electroencephalogram ([Aburn et al., 2012](https://doi.org/10.3389/fphys.2012.00331)). The code names the population of excitatory interneurons `stellate`, and we call its cells stellate cells below.

This example builds that model from the [synaptic filters](../synapses.qvr.md) and integrates it under a deterministic drive and under a drive with white noise. We follow the form that [Aburn et al. (2012, Eqs. 4 to 8)](https://doi.org/10.3389/fphys.2012.00331) give the model: four second-order filters, written as a first-order system with eight components.

## The column equations

Let $v_s$ and $v_i$ be the potentials of the stellate cells and the inhibitory interneurons. The potential of the pyramidal cells is the difference $v_p = v_e - v_h$ between an excitatory and an inhibitory contribution. Each of the four potentials follows a filter $F$ with the gain and rate constant of its synapse, where $\dot x = F(x, r)$ for an input rate $r$:

$$
\begin{aligned}
\dot x_s &= F_e\big(x_s,\; c_1 S(v_p) + d_s\big) & \dot x_e &= F_e\big(x_e,\; c_2 S(v_s) + d_p\big)\\
\dot x_i &= F_e\big(x_i,\; c_3 S(v_p)\big) & \dot x_h &= F_i\big(x_h,\; c_4 S(v_i)\big).
\end{aligned}
$$

Here, each $x$ is a potential together with its velocity, $F_e$ and $F_i$ are the excitatory and inhibitory filters (`filter_rate` in the synapse module), and $S$ is the sigmoid (`firing_rate`). The constants $c_1$ to $c_4$ are the strengths of the connections, in the order `to_stellate`, `from_stellate`, `to_interneuron`, and `from_interneuron`. Input from outside the column can reach the stellate cells ($d_s$), the pyramidal cells ($d_p$), or both, and the record `ColumnDrive` holds one rate for each.

`cortical_column_parameters` returns the values in Table 1 of [Aburn et al. (2012)](https://doi.org/10.3389/fphys.2012.00331), with potentials in millivolts and time in seconds. The two gains are $3.25$ and $22$ millivolts, the two rate constants are $100$ and $50$ per second, and the connection strengths are $135$, $108$, $33.75$, and $33.75$. The sigmoid has its midpoint at $6$ millivolts and a slope of $0.56$ per millivolt, and its maximum of $5$ per second is $2e_0$, where the table lists $e_0 = 2.5$ per second as half the maximum rate.

The block below defines the records for the parameters, the state, and the drive, along with three functions. `pyramidal_voltage` returns $v_p$, and `column_rates` returns the derivatives of the eight components of the column state. `drive_rates` returns the coefficients with which noise in the external drive enters those components.

```qvr
import clocks as Cl
import clocks.grids as G
import neurodynamics.synapses as S
import std.data as D
import std.math as M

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

The block below defines `column_trajectory`, which has no effect and does not check the grid.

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

## A noisy drive

When the drive includes noise, the column follows a stochastic differential equation. `column_path[Step, Time]` integrates it for a constant drive to which two independent white noises are added, one to the stellate drive and one to the pyramidal drive, each scaled by the corresponding field of `noise`. The noises enter the eight components with the coefficients that `drive_rates` returns, and so they act on the two driven velocities only. Row $k$ of the table `innovations` holds the two standard normal draws of step $k$, and the builtin `sdeint` turns them into the increments of the two noises.

`column_path` is a function of its innovations and has no effect. `noisy_column[Step, Time]` is the stochastic column as a program. It samples the innovations of the two noises as latent standard normal variables on the plate of `Step` steps and returns the path that `column_path` computes from them, a `Trajectory[Time]` with one column state for each time. A program that needs a column with a noisy drive can thus draw `noisy_column`, and a test that needs a fixed path can pass a table to `column_path`.

`stellate_power` returns the mean square of the stellate potential over the second half of a path, which estimates the stationary variance of that potential when its mean is zero. The block below defines `column_path`, `noisy_column`, `stellate_power`, and the private `paired`, which arranges the two vectors of draws as the rows of one table.

```qvr
family Trajectory[Time : Nat] : Type = ColumnState[Fin Time]
object Column : FinSet 1
object Statistic : Real 1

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

#! The stochastic column: the standard normal innovations of the two white
#! noises are drawn as latents on the plate of `Step` steps, and the column
#! path is the one they drive.
program noisy_column[Step : Nat, Time : Nat](
    p : ColumnParameters, initial : ColumnState, times : Real[Fin Time], drive : ColumnDrive, noise : ColumnDrive,
) : Column -> Trajectory[Time]
    let first : Step <- sample Normal(loc=0.0, scale=1.0)
    let second : Step <- sample Normal(loc=0.0, scale=1.0)
    let innovations <- paired(first, second)
    let path <- column_path(p, initial, times, drive, noise, innovations)
    return path

#! The innovations of the two noises at each step, as the rows of one table.
define paired[Step : Nat](first : Real[Fin Step], second : Real[Fin Step]) : Real[Fin Step, Fin 2] !{} =
    return for k : Fin Step, j : Fin 2. select(j == 0, first[k], second[k])

#! The mean square stellate potential over the second half of a path.
define stellate_power[Time : Nat](path : ColumnState[Fin Time]) : Real !{} =
    let voltages = map(path, state -> state.stellate.voltage)
    let later = for t : Fin Time. real(2 * int(t) >= length(path))
    return sum(later * voltages * voltages) / sum(later)
```

## Examples

The first test checks the derivatives at a state where they can be computed by hand. It replaces the sigmoid of Table 1 with one whose midpoint is zero and whose slope is one, so that with all potentials at zero every population fires at exactly half its maximum of $5$. Each acceleration is then the product of gain, rate constant, and input. For the stellate cells, with $d_s = 3$, it is $3.25 \times 100 \times (135 \times 2.5 + 3) = 110662.5$.

The test compares all four accelerations and three entries of `drive_rates` with their exact values. Since every potential and velocity is zero at this state, the test constrains the connection strengths and the coefficient of the input, and it leaves the damping terms of the filters to the trajectory test below.

The excitatory impulse response peaks at $1/\kappa = 0.01$ seconds with height $3.25/e \approx 1.196$ millivolts, and it is zero before the drive. The second test compares the response at $0.01$ seconds with this height to within $10^{-14}$, and the third checks that the response at a lag of $-0.01$ seconds is zero to within $10^{-15}$. The fourth locates the maximum by checking that the responses at $0.009$ and $0.011$ seconds are both lower than the response at $0.01$ seconds. The fifth checks that the response before the drive is exactly zero. These tests read `impulse` through `excitatory_impulse`, which returns a value that is not a number if the synapse is refused, so that each comparison then fails.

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

#! The excitatory impulse response, or not a number if it is refused, so
#! that every comparison below fails on a refusal.
define excitatory_impulse(lag : Real) : Real !{} =
    let p <- cortical_column_parameters()
    let response <- S.impulse(p.excitatory, lag)
    case response
        D.Ok(value) =>
            return value
        D.Err(_) =>
            M.nan()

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

The trajectory test exercises the damping terms that the first test does not reach, though at $\kappa = 1$ it cannot distinguish $\kappa$ from $\kappa^2$ in those terms. A test in [`neurodynamics.synapses`](../synapses.qvr.md) separates the two at $\kappa = 100$.

The last three tests of the block check the noisy column, again with the populations disconnected and with unit gain and unit rate constant. The first of them passes one row of innovations, $(z, -z)$ with $z = 1.5$, for a single step of $0.25$ from rest, with noise scales of 2 and 3. The increment of each noise is then $\sqrt{0.25}\,z = 0.5z$ in size, and the test requires the stellate velocity to be $2 \times 0.5z$ and the pyramidal excitatory velocity to be $-3 \times 0.5z$ exactly, with the stellate potential and the interneuron velocity still at zero.

The second of them draws one step of `noisy_column` under a fixed seed, with the same step and noise scales. Dividing the two driven velocities by their scales and by $0.5$ recovers the two draws of that step, and the test requires the recovered draws to differ. It thus checks that the two noises are separate draws, which a program that passed one draw to both would fail.

The third of them draws `noisy_column` under a fixed seed, with a noise of scale 2 on the stellate drive, for 160000 steps of $0.05$. It takes the 160001 times of the run from a grid of [`clocks.grids`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/clocks/src/clocks/grids.qvr.md) at 20 samples per second. In continuous time the stationary variance of the stellate potential is 1, and at this step the variance of the discretized chain is $1.0263153458419736$. The test requires the mean square over the last 80000 steps to lie within $0.1433$ of that value, which is four times its standard error of $0.0358$.

`checks/test_reference_values.py` computes the variance and the standard error. A noise scale 10% too large would give a variance of $1.2418$, and the same file confirms that this value lies outside the tolerance.

No test in this example integrates the coupled column at the parameters of Table 1.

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

define both_noises() : ColumnDrive !{} =
    return {stellate = 2.0, pyramidal = 3.0}

#! One step of 0.25 of the stochastic column from rest, under noises of
#! scale 2 on the stellate drive and 3 on the pyramidal drive. As in
#! `one_step`, the stellate velocity is 2 * 0.5 times the stellate draw and
#! the pyramidal velocity 3 * 0.5 times the pyramidal draw, so the two
#! recovered draws are returned; for independent draws they differ.
program noisy_step() : Column -> Statistic
    let params <- disconnected()
    let initial <- rest()
    let drive <- quiet()
    let noise <- both_noises()
    let path <- program noisy_column[1, 2](params, initial, [0.0, 0.25], drive, noise)
    let after = path[1]
    let gap = abs(after.stellate.velocity / 1.0 - after.pyramidal_excitation.velocity / 1.5)
    return gap

test "the stellate and pyramidal noises of the stochastic column are separate draws" [numbers=float64, seed=37] =
    expect noisy_step() > 1e-6

define quiet() : ColumnDrive !{} =
    return {stellate = 0.0, pyramidal = 0.0}

define stellate_noise() : ColumnDrive !{} =
    return {stellate = 2.0, pyramidal = 0.0}

family Simulation : Type
    constructor Simulation : Simulation

#! The 160001 times of a grid on the simulation clock, in seconds from 0 at
#! 20 samples per second: a step of 0.05.
define long_grid() : Real[Fin 160001] !{} =
    let run : Cl.Run = {session = "simulation", run = "stationary"}
    let clock = Cl.MetricClock(Simulation, run, "simulation", 1.0)
    let rate : G.Rate = {numerator = 20, denominator = 1}
    let schedule <- G.times[Simulation, 160001](G.Grid[Simulation, 160001](clock, 0.0, rate))
    case schedule
        G.Times(_, readings) =>
            return readings

#! The disconnected column under a noisy stellate drive, its innovations
#! drawn as latents of `noisy_column`.
#! At step 0.05 the Euler-Maruyama chain's stationary variance is
#! 1.0263153458419736 (a discrete Lyapunov equation), and the mean square
#! over the last 80000 steps has standard error 0.0358 (exact Gaussian
#! autocovariances); the tolerance is four standard errors, so a noise
#! scale 10% too large (variance 1.2418) fails (checks/test_reference_values.py).
program stationary_power() : Column -> Statistic
    let params <- disconnected()
    let initial <- rest()
    let times <- long_grid()
    let drive <- quiet()
    let noise <- stellate_noise()
    let path <- program noisy_column[160000, 160001](params, initial, times, drive, noise)
    let power <- stellate_power(path)
    return power

test "a disconnected filter under white noise of scale 2 has stationary variance 1" [numbers=float64, seed=31] =
    expect stationary_power() == 1.0263153458419736 within 0.1433
```

## References

- Aburn, M. J., Holmes, C. A., Roberts, J. A., Boonstra, T. W., & Breakspear, M. (2012). Critical fluctuations in cortical models near instability. *Frontiers in Physiology*, 3, 331. [doi:10.3389/fphys.2012.00331](https://doi.org/10.3389/fphys.2012.00331)
- Jansen, B. H., & Rit, V. G. (1995). Electroencephalogram and visual evoked potential generation in a mathematical model of coupled cortical columns. *Biological Cybernetics*, 73(4), 357–366. [doi:10.1007/BF00199471](https://doi.org/10.1007/BF00199471)
