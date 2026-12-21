# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- `neurodynamics.dynamics` computes the rates of the linear, bilinear and nonlinear models of interacting regions, and the equilibrium of the linear model.
- `neurodynamics.states` scores hidden switching states by a normalized forward recursion. `forward_log_likelihood[State, Time]` takes a `Real[Fin Time, Fin State]` tensor of observation likelihoods and folds over its rows.
- `neurodynamics.synapses` provides synaptic filters and population firing rates. `firing_rate` computes the rate with the builtin `sigmoid`.
- The Jansen–Rit example builds a driven cortical column from the synaptic filters and integrates it with the builtin `odeint`, given an initial column state and a time-varying drive.
- An example states the SPM12 equations and priors of dynamic causal modeling for fMRI.
