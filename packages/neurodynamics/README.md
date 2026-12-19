# Neurodynamics

A model of a brain recording usually has two parts: how neural activity changes over time, and how the instrument measures it. `neurodynamics` provides the first part for [QVR](https://quivers.dev/reference/qvr/) programs, with differential equations for interacting regions and populations of neurons and models that switch among discrete states.

Each module is a [literate program](https://quivers.dev/reference/qvr/literate-modules/), and `qvr test` checks the package's examples.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later, and run `qvr add` with the package's publisher-qualified name from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.90'
qvr add @aaronstevenwhite.io/neurodynamics
```

## What the package provides

| Module | Provides | Mathematical content |
|---|---|---|
| [`neurodynamics`](neurodynamics.qvr.md) | re-exports the three modules below | |
| [`neurodynamics.dynamics`](neurodynamics/dynamics.qvr.md) | `linear`, `bilinear`, `nonlinear`, `equilibrium` | $\dot z = Az + Cu + \sum_j u_j B_j z + \sum_k z_k D_k z$ |
| [`neurodynamics.synapses`](neurodynamics/synapses.qvr.md) | `filter_rate`, `impulse`, `firing_rate` | second-order synaptic filters; sigmoid firing rates |
| [`neurodynamics.states`](neurodynamics/states.qvr.md) | `forward_log_likelihood` | the scaled forward algorithm for hidden Markov models, with one row of likelihoods per observation and one column per state |

The examples build a [Jansen–Rit model of a cortical column](neurodynamics/examples/jansen_rit.qvr.md) and state the equations and priors of [dynamic causal modeling for fMRI](neurodynamics/examples/spm_dcm.qvr.md) in SPM12.

## Related packages

[`eeg`](https://github.com/quivers-dev/timeseries/tree/main/packages/eeg), [`meg`](https://github.com/quivers-dev/timeseries/tree/main/packages/meg), and [`fmri`](https://github.com/quivers-dev/timeseries/tree/main/packages/fmri) model the measurement of neural activity. [`convolution`](https://github.com/quivers-dev/timeseries/tree/main/packages/convolution) gives the response of a linearized model at each frequency.

[MIT license](LICENSE) · [References](REFERENCES.md) · [Changelog](CHANGELOG.md)
