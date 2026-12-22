# Neurodynamics

A model of a brain recording usually has two parts: how neural activity changes over time, and how the instrument measures it. `neurodynamics` provides the first part for [QVR](https://quivers.dev/reference/qvr/) programs, with differential equations for interacting regions and for populations of neurons, and with the likelihood of a model that switches among discrete states.

Each module is a [literate program](https://quivers.dev/reference/qvr/literate-modules/), and `qvr test` checks the package's examples.

## Getting started

Given a neural state and its inputs, the package computes the state's rate of change or the likelihood of a recorded sequence. The [first worked example](src/neurodynamics/examples/jansen_rit.qvr.md) contains runnable QVR tests.

In a checkout, set the `neurodynamics` dependency of your project to the path of this package before running `qvr lock`, and then write `import neurodynamics` in a QVR module.

For a published version, install Quivers with the `layers` extra using Python 3.14 or later, and run `qvr add` with the package's publisher-qualified name from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.96'
qvr add @aaronstevenwhite.io/neurodynamics
```

## Interface

The package has three kinds of object: rate functions for a vector of regional activity, records and rate functions for a second-order synaptic filter and a sigmoid firing rate, and a log likelihood for a hidden Markov model. Every exported function is pure. None validates its numerical arguments, and so the client chooses parameters, units, the integrator, and the measurement model, and is responsible for conditions such as the stability of a linear system or the normalization of a transition matrix.

The table below links each public module and lists what it exports.

| Module | Provides | Mathematical content |
|---|---|---|
| [`neurodynamics`](src/neurodynamics.qvr.md) | re-exports the three modules below | |
| [`neurodynamics.dynamics`](src/neurodynamics/dynamics.qvr.md) | `linear`, `bilinear`, `nonlinear`, `modulated_matrix`, `equilibrium` | $\dot z = Az + Cu + \sum_j u_j B_j z + \sum_k z_k D_k z$ |
| [`neurodynamics.synapses`](src/neurodynamics/synapses.qvr.md) | `Synapse`, `Population`, `FilterState`, `acceleration`, `impulse`, `firing_rate`, `filter_rate`, `drive_rate` | second-order synaptic filters; sigmoid firing rates |
| [`neurodynamics.states`](src/neurodynamics/states.qvr.md) | `forward_log_likelihood` | the scaled forward algorithm for hidden Markov models, with one row of likelihoods per observation and one column per state |

`forward_log_likelihood` returns $-\infty$ for a recording that is impossible under the model and zero for an empty recording. `equilibrium` solves a linear system without checking that the system is invertible or that the rest point is stable.

[`eeg`](https://github.com/quivers-dev/timeseries/tree/main/packages/eeg), [`meg`](https://github.com/quivers-dev/timeseries/tree/main/packages/meg), and [`fmri`](https://github.com/quivers-dev/timeseries/tree/main/packages/fmri) model the measurement of neural activity. [`convolution`](https://github.com/quivers-dev/timeseries/tree/main/packages/convolution) gives the response of a linearized model at each frequency. Of these, the manifest declares only `fmri` as a dependency, which the fMRI example uses.

## Examples

- [The Jansen–Rit cortical column](src/neurodynamics/examples/jansen_rit.qvr.md) integrates the response of a column of three populations to a time-varying external drive. With the populations disconnected, the integrated potentials match two closed-form solutions to within $10^{-7}$ and $10^{-5}$.
- [Dynamic causal models for fMRI](src/neurodynamics/examples/spm_dcm.qvr.md) states the neural equations and connection priors that SPM12 uses for DCM with one state per region. With two regions, the modulated rates are $(-1.25, -0.5)$, the prior moments equal the values in the example's table, and at rest a neural state drives only the vasodilatory signal.

## Checks

Run `qvr ci source --member neurodynamics` at the workspace root to stage dependencies and check this package. With a lockfile in this package directory, `qvr test --no-cache src` runs the literate checks.

These checks establish the worked values and properties stated beside each test. Comparisons of exactly representable values are equalities. The others use absolute tolerances of $10^{-12}$ for the firing rates and the forward algorithm, $10^{-14}$ for the impulse response and the SPM12 rates and priors, and $10^{-7}$ and $10^{-5}$ for the integrated trajectories. Each module says which of its claims the tests leave unchecked.

## Versions

The manifest identifies version 0.1.0 and requires Quivers >=0.96. The package can be used from a checkout by path, and the publisher-qualified name resolves only for a version that has been published to the registry. See the [changelog](CHANGELOG.md) for changes and migration notes.

## License

The package is distributed under the MIT License. The [package license](LICENSE) gives the full text and the copyright notice, which names Aaron Steven White.
