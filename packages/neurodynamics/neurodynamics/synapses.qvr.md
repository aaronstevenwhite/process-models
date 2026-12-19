---
title: "Synaptic filters and firing rates"
description: "Second-order synaptic filters that turn firing rates into membrane potentials, and the sigmoid that turns potentials back into rates."
---

Neural mass models describe the average behavior of a large population of neurons instead of each one. They consist of two operations ([Jansen & Rit, 1995](https://doi.org/10.1007/BF00199471)): a synapse converts the rate at which spikes arrive into a membrane potential, and the population converts its potential into a rate of its own.

## From firing rate to potential

Let $r$ be the incoming rate, $v$ the potential, $H$ the gain of the synapse, and $\kappa$ its rate constant. A brief input at time zero raises the potential, which then returns to rest,

$$h(t) = H \kappa t\, e^{-\kappa t}, \qquad t \geq 0.$$

The response peaks at $t = 1/\kappa$ with height $H/e$. Its integral is $H/\kappa$. The convolution of $r$ with $h$ solves the differential equation

$$\ddot v = H \kappa r - 2\kappa \dot v - \kappa^2 v,$$

and so a filter can be simulated from two numbers, $v$ and $\dot v$, without storing past input. `impulse` gives $h$, `acceleration` gives $\ddot v$, and `filter_rate` gives the rates of both components of the state. `drive_rate` gives the contribution of the input alone, $(0, H\kappa r)$, for models in which part of the input is noise.

## From potential to firing rate

The population fires at a rate that increases with its potential and saturates at a maximum $m$,

$$S(v) = \frac{m}{1 + e^{-\rho (v - v_0)}},$$

where $v_0$ is the potential at which the rate is $m/2$ and $\rho$ sets the slope. The builtin `sigmoid` evaluates the logistic function without overflow at large potentials of either sign. The notation follows equations 1–3 of [Aburn et al. (2012)](https://doi.org/10.3389/fphys.2012.00331).

```qvr
export record Synapse {gain : Real, rate : Real}
export record Population {maximum : Real, midpoint : Real, slope : Real}
export record FilterState {voltage : Real, velocity : Real}

export define acceleration(synapse : Synapse, state : FilterState, drive : Real) : Real !{} =
    let rate = synapse.rate
    return rate * (synapse.gain * drive - 2.0 * state.velocity - rate * state.voltage)

export define impulse(synapse : Synapse, lag : Real) : Real !{} =
    if lag >= 0.0 then
        let elapsed = synapse.rate * lag
        return synapse.gain * elapsed * exp(-elapsed)
    else
        return 0.0

export define firing_rate(population : Population, voltage : Real) : Real !{} =
    return population.maximum * sigmoid(population.slope * (voltage - population.midpoint))

export define filter_rate(synapse : Synapse, state : FilterState, input : Real) : FilterState !{} =
    let increase <- acceleration(synapse, state, input)
    return {voltage = state.velocity, velocity = increase}

export define drive_rate(synapse : Synapse, drive : Real) : FilterState !{} =
    return {voltage = 0.0, velocity = synapse.gain * synapse.rate * drive}
```

## Examples

The rate is half its maximum at the midpoint and approaches zero and the maximum far below and far above it. Rates at equal distances on either side of the midpoint sum to the maximum.

```qvr
define logistic_bounds() : Bool !{} =
    let p : Population = {maximum = 5.0, midpoint = 6.0, slope = 0.56}
    let low <- firing_rate(p, -1000000.0)
    let middle <- firing_rate(p, 6.0)
    let high <- firing_rate(p, 1000000.0)
    return low == 0.0 && middle == 2.5 && high == 5.0

test "the rate is bounded by zero and its maximum and is half the maximum at the midpoint" [numbers=float64] =
    expect logistic_bounds()

define mirrored(offset : Int) : Bool !{} =
    let p : Population = {maximum = 5.0, midpoint = 6.0, slope = 0.56}
    let above <- firing_rate(p, 6.0 + real(offset))
    let below <- firing_rate(p, 6.0 - real(offset))
    return abs(above + below - 5.0) < 1e-12

property "rates at mirrored potentials sum to the maximum" [numbers=float64, cases=100, seed=43, size=60] forall (offset : Int) =
    expect mirrored(offset)
```

An external drive enters a synaptic filter only through the derivative of its velocity, so adding a drive to the input adds `drive_rate` to the derivatives.

```qvr
define added_drive(v : Int, w : Int, x : Int, d : Int) : Bool !{} =
    let synapse : Synapse = {gain = 3.25, rate = 100.0}
    let state : FilterState = {voltage = real(v), velocity = real(w)}
    let direct <- filter_rate(synapse, state, real(x + d))
    let base <- filter_rate(synapse, state, real(x))
    let extra <- drive_rate(synapse, real(d))
    return direct.voltage == base.voltage + extra.voltage && direct.velocity == base.velocity + extra.velocity

property "external drive is additive in the two derivative components" [cases=100, seed=47, size=5] forall (v : Int, w : Int, x : Int, d : Int) =
    expect added_drive(v, w, x, d)
```

## References

- Aburn, M. J., Holmes, C. A., Roberts, J. A., Boonstra, T. W., & Breakspear, M. (2012). Critical fluctuations in cortical models near instability. *Frontiers in Physiology*, 3, 331. [doi:10.3389/fphys.2012.00331](https://doi.org/10.3389/fphys.2012.00331)
- Jansen, B. H., & Rit, V. G. (1995). Electroencephalogram and visual evoked potential generation in a mathematical model of coupled cortical columns. *Biological Cybernetics*, 73(4), 357–366. [doi:10.1007/BF00199471](https://doi.org/10.1007/BF00199471)
