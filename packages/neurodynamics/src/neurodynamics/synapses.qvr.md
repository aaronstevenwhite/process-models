---
title: "Synaptic filters and firing rates"
description: "Second-order synaptic filters that turn firing rates into membrane potentials, and the sigmoid that turns potentials back into rates."
---

A model of a cortical circuit must say how a population of neurons responds to the spikes that arrive at it. Neural mass models describe the mean activity of a large population in place of the activity of each neuron. In the model of [Jansen and Rit (1995)](https://doi.org/10.1007/BF00199471), a population is characterized by two operations: a synapse converts the rate at which spikes arrive into a mean membrane potential, and the population converts its potential into a firing rate of its own.

This module defines both operations. We follow the formulation of [Aburn et al. (2012, Eqs. 1 to 3)](https://doi.org/10.3389/fphys.2012.00331), whose Eqs. 1 and 2 give the synaptic filters and whose Eq. 3 gives the sigmoid.

## From firing rate to potential

Let $r$ be the incoming rate, $v$ the potential, $H$ the gain of the synapse, and $\kappa$ its rate constant. A brief input at time zero raises the potential, which then returns to rest,

$$h(t) = H \kappa t\, e^{-\kappa t}, \qquad t \geq 0,$$

with $h(t) = 0$ before the input. This impulse response peaks at $t = 1/\kappa$ with height $H/e$, and its integral is $H/\kappa$.

The convolution of $r$ with $h$ solves the differential equation

$$\ddot v = H \kappa r - 2\kappa \dot v - \kappa^2 v,$$

and so a filter can be simulated from two numbers, $v$ and $\dot v$, without storing past input. The record `FilterState` holds this pair as `voltage` and `velocity`, and the record `Synapse` holds $H$ and $\kappa$ as `gain` and `rate`.

Four functions evaluate these equations at a point. `impulse` returns $h$ at a lag, which is zero for a negative lag, as a `D.Result[SynapseProblem, Real]`, and `acceleration` returns $\ddot v$. `filter_rate` returns the time derivative of the filter state, $(\dot v, \ddot v)$, in the form that an integrator expects. `drive_rate` returns the contribution of the input alone, $(0, H\kappa r)$, for models in which part of the input is noise.

`impulse` computes $h(t)$ as $H$ times the Erlang density of shape 2 and scale 1 at $\kappa t$, which it takes from `erlang_value` of [`convolution`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/convolution/src/convolution.qvr.md). It refuses a rate constant that is not positive and finite with `D.Err(InvalidRate)`.

The module fixes no units, so the gain has the unit of the potential and the rate constant the inverse of the unit of time. The equations assume that the gain and the rate constant are positive. Only `impulse` checks the rate constant, and no function checks the gain. With a rate constant that is not positive, the differential equation still evaluates, but the response no longer returns to rest.

## From potential to firing rate

The population fires at a rate that increases with its potential and saturates at a maximum $m$,

$$S(v) = \frac{m}{1 + e^{-\rho (v - v_0)}},$$

where $v_0$ is the potential at which the rate is $m/2$ and $\rho$ sets the slope. The record `Population` holds $m$, $v_0$, and $\rho$ as `maximum`, `midpoint`, and `slope`, and `firing_rate` returns $S(v)$. Table 1 of [Aburn et al. (2012)](https://doi.org/10.3389/fphys.2012.00331) parameterizes the same curve by $e_0$, half of the maximum rate, so that $m = 2e_0$.

`firing_rate` calls the builtin `sigmoid`, which evaluates the logistic function without overflow at large potentials of either sign.

The first block below defines the three records, the type `SynapseProblem` with its one constructor `InvalidRate`, and these five functions. None of the functions has an effect, and only `impulse` has a failure case.

```qvr
import convolution as Cv
import std.data as D
import std.math as M

export record Synapse {gain : Real, rate : Real}
export record Population {maximum : Real, midpoint : Real, slope : Real}
export record FilterState {voltage : Real, velocity : Real}

#! Why an impulse response has no value.
export family SynapseProblem : Type
    constructor InvalidRate : SynapseProblem

export define acceleration(synapse : Synapse, state : FilterState, drive : Real) : Real !{} =
    let rate = synapse.rate
    return rate * (synapse.gain * drive - 2.0 * state.velocity - rate * state.voltage)

#! H k l exp(-k l) is H times the Erlang density of shape 2 and scale 1 at k l.
export define impulse(synapse : Synapse, lag : Real) : D.Result[SynapseProblem, Real] !{} =
    let finite <- M.finite(synapse.rate)
    if finite && synapse.rate > 0.0 then
        let density <- Cv.erlang_value(2, 1.0, synapse.rate * lag)
        return D.Ok(synapse.gain * density)
    else
        return D.Err(InvalidRate)

export define firing_rate(population : Population, voltage : Real) : Real !{} =
    return population.maximum * sigmoid(population.slope * (voltage - population.midpoint))

export define filter_rate(synapse : Synapse, state : FilterState, input : Real) : FilterState !{} =
    let increase <- acceleration(synapse, state, input)
    return {voltage = state.velocity, velocity = increase}

export define drive_rate(synapse : Synapse, drive : Real) : FilterState !{} =
    return {voltage = 0.0, velocity = synapse.gain * synapse.rate * drive}
```

A sixth function integrates the filter. `impulse_response[Time]` starts from the state that a unit impulse leaves behind, $(0, H\kappa)$, which is `drive_rate` at a drive of one, and it integrates `filter_rate` with no further input. It returns the filter state at each of `times`, where the first time is the time of the impulse and the potential at each later time approximates $h$ at the elapsed lag. The integration uses the `tsit5` method of the builtin `odeint` with a relative tolerance of $10^{-10}$ and an absolute tolerance of $10^{-12}$, and the function has no effect and does not check its grid of times.

The block below defines `impulse_response`.

```qvr
export define impulse_response[Time : Nat](synapse : Synapse, times : Real[Fin Time]) : FilterState[Fin Time] !{} =
    let kicked <- drive_rate(synapse, 1.0)
    return odeint(field, kicked, times, method="tsit5", rtol=1e-10, atol=1e-12)
where
    define field(time : Real, state : FilterState) : FilterState !{} =
        filter_rate(synapse, state, 0.0)
```

## Examples

With $m = 5$, $v_0 = 6$, and $\rho = 0.56$, the rate is $2.5$ at the midpoint. Since $\sigma(x) + \sigma(-x) = 1$ for the logistic function $\sigma$, rates at equal distances on either side of the midpoint sum to the maximum.

The test below checks the value at the midpoint exactly, and it checks that the rate is exactly $0$ and exactly $5$ at potentials of $-10^6$ and $10^6$, where the logistic function saturates in double precision. The property then checks the sum of mirrored rates to within $10^{-12}$ for 100 drawn integer offsets. A misplaced midpoint or a negative slope would fail these checks, but the mirrored sum holds for any slope.

The second test of the block thus fixes the magnitude of $\rho$. With a maximum of $5$, a midpoint of $6$, and $\rho = 0.56$, the rate at a potential of $7$, one unit above the midpoint, must equal $5/(1 + e^{-0.56}) \approx 3.1823$ to within $10^{-12}$.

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

define off_midpoint() : Bool !{} =
    let p : Population = {maximum = 5.0, midpoint = 6.0, slope = 0.56}
    let rate <- firing_rate(p, 7.0)
    return abs(rate - 5.0 / (1.0 + exp(-0.56))) < 1e-12

test "the rate one millivolt above the midpoint follows the slope of the logistic curve" [numbers=float64] =
    expect off_midpoint()
```

An external drive enters a synaptic filter only through the derivative of its velocity, where it has the coefficient $H\kappa$. Adding a drive $d$ to the input thus adds `drive_rate` of $d$ to the two derivatives.

The property below checks this on drawn integer states and inputs, with $H = 3.25$ and $\kappa = 100$, values at which the arithmetic is exact and the comparison can be an equality. Since the state is the same on both sides of the comparison, the property constrains the coefficient of the input and leaves the two damping terms unconstrained.

The test after it fixes them. At potential $2$, velocity $3$, and input $5$, the voltage rate is $3$ and the velocity rate is $100(16.25 - 6 - 200) = -18975$, and since $\kappa = 100$ the comparison separates $\kappa$ from $\kappa^2$. The [Jansen–Rit example](examples/jansen_rit.qvr.md) also integrates a filter and compares it with closed-form solutions.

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

define damped_filter() : Bool !{} =
    let synapse : Synapse = {gain = 3.25, rate = 100.0}
    let state : FilterState = {voltage = 2.0, velocity = 3.0}
    let rate <- filter_rate(synapse, state, 5.0)
    return rate.voltage == 3.0 && rate.velocity == -18975.0

test "the damping terms of a filter scale with the rate constant and its square" [numbers=float64] =
    expect damped_filter()
```

The last block holds two tests. The first compares the two descriptions of the impulse response. With $H = 3.25$ and $\kappa = 100$, it integrates the filter with `impulse_response` from the impulse at time zero, and it compares the potential at $0.005$, $0.01$, and $0.03$ with `impulse` at the same lags. The largest of the three absolute differences must be at most $10^{-8}$, which supports the claim that $h$ solves the differential equation at these three lags and these parameters.

The second checks the refusal. `impulse` must return `D.Err(InvalidRate)` for a rate constant of zero and for one of $-100$, each at a lag of $0.01$ and of $-0.01$, and for an infinite one, and it must accept a rate constant of $100$.

```qvr
define kernel_agreement() : Real !{} =
    let synapse : Synapse = {gain = 3.25, rate = 100.0}
    let states <- impulse_response[4](synapse, [0.0, 0.005, 0.01, 0.03])
    let early <- impulse(synapse, 0.005)
    let peak <- impulse(synapse, 0.01)
    let late <- impulse(synapse, 0.03)
    case (early, peak, late)
        (D.Ok(a), D.Ok(b), D.Ok(c)) =>
            return max(abs(states[1].voltage - a), max(abs(states[2].voltage - b), abs(states[3].voltage - c)))
        _ =>
            M.inf()

test "integrating the filter from a unit impulse reproduces the closed-form impulse response" [numbers=float64] =
    expect kernel_agreement() == 0.0 within 1e-8

define rate_refused(rate : Real, lag : Real) : Bool !{} =
    let synapse : Synapse = {gain = 3.25, rate = rate}
    let value <- impulse(synapse, lag)
    case value
        D.Ok(_) =>
            return false
        D.Err(InvalidRate) =>
            return true

define rate_refusals() : Bool !{} =
    let infinity <- M.inf()
    let zero <- rate_refused(0.0, 0.01)
    let zero_before <- rate_refused(0.0, -0.01)
    let negative <- rate_refused(-100.0, 0.01)
    let negative_before <- rate_refused(-100.0, -0.01)
    let unbounded <- rate_refused(infinity, 0.01)
    let positive <- rate_refused(100.0, 0.01)
    return zero && zero_before && negative && negative_before && unbounded && not positive

test "an impulse response refuses a rate constant that is zero, negative or infinite" [numbers=float64] =
    expect rate_refusals()
```

## References

- Aburn, M. J., Holmes, C. A., Roberts, J. A., Boonstra, T. W., & Breakspear, M. (2012). Critical fluctuations in cortical models near instability. *Frontiers in Physiology*, 3, 331. [doi:10.3389/fphys.2012.00331](https://doi.org/10.3389/fphys.2012.00331)
- Jansen, B. H., & Rit, V. G. (1995). Electroencephalogram and visual evoked potential generation in a mathematical model of coupled cortical columns. *Biological Cybernetics*, 73(4), 357–366. [doi:10.1007/BF00199471](https://doi.org/10.1007/BF00199471)
