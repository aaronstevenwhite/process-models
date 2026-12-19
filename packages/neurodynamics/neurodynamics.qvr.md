---
title: "Neural dynamics"
description: "Neural state models, from interacting regions and neural masses to switching states, that any measurement model can read."
---

A recording of the brain is usually modeled as a function of a neural state that changes over time, such as the activity of several regions or the membrane potential of a population of neurons. The same model of the state can be paired with different measurements. This package provides models of the state, and a measurement model, such as those in [`eeg`](https://github.com/quivers-dev/timeseries/blob/main/packages/eeg/eeg.qvr.md), [`meg`](https://github.com/quivers-dev/timeseries/blob/main/packages/meg/meg.qvr.md), or [`fmri`](https://github.com/quivers-dev/timeseries/blob/main/packages/fmri/fmri.qvr.md), reads it.

- [`neurodynamics.dynamics`](neurodynamics/dynamics.qvr.md) gives differential equations for interacting regions.
- [`neurodynamics.synapses`](neurodynamics/synapses.qvr.md) gives the response of a population of neurons to its input.
- [`neurodynamics.states`](neurodynamics/states.qvr.md) gives the likelihood of a model that switches among discrete states.

The [Jansen–Rit example](neurodynamics/examples/jansen_rit.qvr.md) combines synaptic filters into a model of a cortical column, and the [example of dynamic causal modeling](neurodynamics/examples/spm_dcm.qvr.md) pairs the equations of SPM12 for interacting regions with a vascular model from [`fmri`](https://github.com/quivers-dev/timeseries/blob/main/packages/fmri/fmri.qvr.md).

```qvr
export import neurodynamics.dynamics
export import neurodynamics.synapses
export import neurodynamics.states
```
