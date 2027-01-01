# Neurodynamics

A model of a brain recording usually has two parts: how neural activity changes over time, and how the instrument measures it. `neurodynamics` provides the first part for [QVR](https://quivers.dev/reference/qvr/) programs, with differential equations for interacting regions and for populations of neurons, and with the likelihood of a recording under a model that switches among discrete states.

Each module is a [literate program](https://quivers.dev/reference/qvr/literate-modules/), and `qvr test` checks the package's examples.

## Getting started

Given a neural state and its inputs, the package computes the state's rate of change and its path over time, and given a recording it computes the likelihood under a hidden Markov model. The [first worked example](src/neurodynamics/examples/jansen_rit.qvr.md) contains runnable QVR tests.

In a checkout, set the `neurodynamics` dependency of your project to the path of this package before running `qvr lock`, and then write `import neurodynamics` in a QVR module.

For a published version, install Quivers with the `layers` extra using Python 3.14 or later, and run `qvr add` with the package's publisher-qualified name from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.100'
qvr add @aaronstevenwhite.io/process_models/neurodynamics
```

## Interface

The package has three kinds of object. The first is a state equation for a vector of regional activity, with its rate of change, its path under a constant input, and the rest point of the linear case. The second is a pair of operations on a population of neurons, a second-order synaptic filter and a sigmoid firing rate, each with its record of parameters. The third is a hidden Markov model stated as a program, with functions that validate a recording and return its log likelihood.

Every exported function has the empty effect row. `impulse` of `neurodynamics.synapses` returns a `D.Result[SynapseProblem, Real]` and refuses a rate constant that is not positive and finite. The other functions of that module and the functions of `neurodynamics.dynamics` have no failure case and validate none of their numerical arguments. The client thus chooses parameters, units, and the measurement model, and it is responsible for conditions such as the stability of a linear system and a grid of times that an integrator accepts.

The table below links each public module and lists what it exports.

| Module | Provides | Mathematical content |
|---|---|---|
| [`neurodynamics`](src/neurodynamics.qvr.md) | re-exports the three modules below | |
| [`neurodynamics.dynamics`](src/neurodynamics/dynamics.qvr.md) | the signatures `StateEquation` and `Nesting`; the modules `Linear`, `Bilinear`, `Nonlinear`, `LinearInBilinear`, and `BilinearInNonlinear`; `trajectory`, `linear`, `bilinear`, `nonlinear`, `modulated_matrix`, `equilibrium` | $\dot z = Az + Cu + \sum_j u_j B_j z + \sum_k z_k D_k z$ |
| [`neurodynamics.synapses`](src/neurodynamics/synapses.qvr.md) | `Synapse`, `Population`, `FilterState`, `SynapseProblem`, `acceleration`, `impulse`, `firing_rate`, `filter_rate`, `drive_rate`, `impulse_response` | second-order synaptic filters; sigmoid firing rates |
| [`neurodynamics.states`](src/neurodynamics/states.qvr.md) | `forward_log_likelihood`, `chain_log_likelihood`, `switching_log_likelihood`, the program `switching`, `ChainProblem` | the scaled forward algorithm for hidden Markov models, over a table with one row of likelihoods per observation and one column per state, or over a recording of symbols with an emission matrix |

A module with the signature `StateEquation` supplies a type of couplings and a `rate`, and `trajectory` integrates any such module. `Nesting` relates two state equations by a law, which Quivers tests on drawn cases at each of the two nestings. `equilibrium` solves a linear system without checking that the system is invertible or that the rest point is stable.

The three log likelihoods of `neurodynamics.states` return a `D.Result[ChainProblem, Real]`. Each takes its initial weights and each row of its transition matrix as weights, which it divides by their totals, and `switching_log_likelihood` treats each row of its emission matrix in the same way. A weight that is negative, infinite, or not a number is refused, as is a total of zero, with the constructor of `ChainProblem` for the first argument that fails. A likelihood in a table must be finite and not negative, and a symbol must be one of `0, ..., K - 1` for an emission matrix with `K` columns.

`forward_log_likelihood` takes the weights of the state at the first observation, whereas `chain_log_likelihood` and `switching_log_likelihood` take the weights of the state before it. Each returns `D.Ok` of $-\infty$ for a valid recording that is impossible under the model and `D.Ok` of zero for an empty recording. `switching` takes its symbols as indices of type `Fin K` and always returns the integer 0, so that its value carries no information and its weight is the probability of the symbols. It validates nothing, and `switching_log_likelihood` is the validated way to read that weight.

[`timeseries/eeg`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/eeg), [`timeseries/meg`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/meg), and [`timeseries/fmri`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/fmri) model the measurement of neural activity, and [`timeseries/convolution`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/convolution) gives the response of a linearized model at each frequency. The manifest declares three dependencies: `timeseries/convolution`, whose Erlang density `neurodynamics.synapses` uses for the impulse response of a synapse; [`timeseries/clocks`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/clocks), whose grids give the Jansen–Rit example the times of its longest run; and `timeseries/fmri`, which the fMRI example uses.

## Examples

- [The Jansen–Rit cortical column](src/neurodynamics/examples/jansen_rit.qvr.md) integrates the response of a column of three populations to a time-varying external drive and to a drive with white noise. With the populations disconnected, the integrated potentials match two closed-form solutions to within $10^{-7}$ and $10^{-5}$, and under a seeded noisy drive the mean square of one potential lies within four standard errors of the stationary variance of the discretized filter.
- [Dynamic causal models for fMRI](src/neurodynamics/examples/spm_dcm.qvr.md) states the neural equations and connection priors that SPM12 uses for DCM with one state per region. With two regions, the modulated rates are $(-1.25, -0.5)$, the prior moments equal the values in the example's table, and at rest a neural state drives only the vasodilatory signal. A seeded draw from the prior, which the example also states as a program, leaves the excluded connections at zero.

## Checks

Run `qvr ci source --member neurodynamics` at the workspace root to stage dependencies and check this package. With a lockfile in this package directory, `qvr test --no-cache src` runs the literate checks, and `python -m pytest -q checks` runs `checks/test_reference_values.py`, which needs only pytest and the Python standard library.

The literate checks establish the worked values and properties stated beside each test. Comparisons of exactly representable values are equalities. The others use absolute tolerances of $10^{-12}$ for the firing rates and the log likelihoods, $10^{-9}$ for the log likelihood of a recording of four hundred observations, $10^{-14}$ for the impulse response and the SPM12 rates and priors, $10^{-8}$ for the paths that `trajectory` and `impulse_response` integrate, and $10^{-7}$ and $10^{-5}$ for the integrated column.

The seeded tests of the noisy column and of the prior compare a mean square with its expected value to within four standard errors. The Python file recomputes the pinned log likelihoods by enumerating the sequences of states, and it recomputes the expected values and standard errors of the seeded tests. Each module says which of its claims the tests leave unchecked.

## Versions

The manifest identifies version 0.1.0 and requires Quivers >=0.100. The package can be used from a checkout by path, and the publisher-qualified name resolves only for a version that has been published to the registry. See the [changelog](CHANGELOG.md) for changes and migration notes.

## License

The package is distributed under the MIT License. The [package license](LICENSE) gives the full text and the copyright notice, which names Aaron Steven White.
