---
title: "Neural dynamics"
description: "Neural state models, from interacting regions and neural masses to switching states, that any measurement model can read."
---

A recording of the brain is usually modeled as a function of a neural state that changes over time, for instance the activity of several regions or the membrane potential of a population of neurons, and the same model of the state can be paired with different measurements. This package provides models of the state. A measurement model, such as those in [`eeg`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/eeg/src/eeg.qvr.md), [`meg`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/meg/src/meg.qvr.md), or [`fmri`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/fmri/src/fmri.qvr.md), reads it.

The root module re-exports three modules. Each module explains and tests its own definitions.

- [`neurodynamics.dynamics`](neurodynamics/dynamics.qvr.md) gives differential equations for interacting regions.
- [`neurodynamics.synapses`](neurodynamics/synapses.qvr.md) gives the response of a population of neurons to its input.
- [`neurodynamics.states`](neurodynamics/states.qvr.md) gives the likelihood of a recording under a model that switches among discrete states.

Two examples use these modules. The [Jansen–Rit example](neurodynamics/examples/jansen_rit.qvr.md) combines synaptic filters into a model of a cortical column, and the [example of dynamic causal modeling](neurodynamics/examples/spm_dcm.qvr.md) pairs the equations of SPM12 for interacting regions with a vascular model from [`fmri`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/fmri/src/fmri.qvr.md).

The block below re-exports the three modules, and the root module defines nothing of its own.

```qvr
export import neurodynamics.dynamics
export import neurodynamics.synapses
export import neurodynamics.states
```

## Package references

Each entry below gives the modules that cite it.

- Aburn, M. J., Holmes, C. A., Roberts, J. A., Boonstra, T. W., & Breakspear, M. (2012). Critical fluctuations in cortical models near instability. *Frontiers in Physiology*, 3, 331. [doi:10.3389/fphys.2012.00331](https://doi.org/10.3389/fphys.2012.00331)
  Cited in [`neurodynamics.synapses`](neurodynamics/synapses.qvr.md) and [the Jansen–Rit example](neurodynamics/examples/jansen_rit.qvr.md).
- Friston, K. J., Harrison, L., & Penny, W. (2003). Dynamic causal modelling. *NeuroImage*, 19(4), 1273–1302. [doi:10.1016/S1053-8119(03)00202-7](https://doi.org/10.1016/S1053-8119(03)00202-7)
  Cited in [`neurodynamics.dynamics`](neurodynamics/dynamics.qvr.md) and [the SPM12 causal model example](neurodynamics/examples/spm_dcm.qvr.md).
- Jansen, B. H., & Rit, V. G. (1995). Electroencephalogram and visual evoked potential generation in a mathematical model of coupled cortical columns. *Biological Cybernetics*, 73(4), 357–366. [doi:10.1007/BF00199471](https://doi.org/10.1007/BF00199471)
  Cited in [`neurodynamics.synapses`](neurodynamics/synapses.qvr.md) and [the Jansen–Rit example](neurodynamics/examples/jansen_rit.qvr.md).
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2), 257–286. [doi:10.1109/5.18626](https://doi.org/10.1109/5.18626)
  Cited in [`neurodynamics.states`](neurodynamics/states.qvr.md).
- Stephan, K. E., Kasper, L., Harrison, L. M., Daunizeau, J., den Ouden, H. E. M., Breakspear, M., & Friston, K. J. (2008). Nonlinear dynamic causal models for fMRI. *NeuroImage*, 42(2), 649–662. [doi:10.1016/j.neuroimage.2008.04.262](https://doi.org/10.1016/j.neuroimage.2008.04.262)
  Cited in [`neurodynamics.dynamics`](neurodynamics/dynamics.qvr.md) and [the SPM12 causal model example](neurodynamics/examples/spm_dcm.qvr.md).

### Software

One example states the conventions of SPM12, revision 7771.

- [`spm_fx_fmri.m`](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_fx_fmri.m), [`spm_gx_fmri.m`](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_gx_fmri.m), and [`spm_dcm_fmri_priors.m`](https://github.com/spm/spm12/blob/3085dac00ac804adb190a7e82c6ef11866c8af02/spm_dcm_fmri_priors.m): the state equations, signal, and priors of the regional model. Cited in [the SPM12 causal model example](neurodynamics/examples/spm_dcm.qvr.md).
