# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- `neurodynamics.dynamics` states the linear, bilinear, and nonlinear models of interacting regions as the modules `Linear`, `Bilinear`, and `Nonlinear` of the signature `StateEquation`. `trajectory` integrates any module of that signature under a constant input. The signature `Nesting` carries the law that an extended model at a restricted coupling has the rate of its base model, and `LinearInBilinear` and `BilinearInNonlinear` are its two modules. `linear`, `bilinear`, `nonlinear`, `modulated_matrix`, and `equilibrium` take the matrices as separate arguments.
- `neurodynamics.states` states a hidden Markov model as a program whose state is summed out at each time, which gives the normalized forward recursion. `forward_log_likelihood[State, Time]` and `chain_log_likelihood[State, Time]` take a `Real[Fin Time, Fin State]` tensor of observation likelihoods, and `switching_log_likelihood[S, K, Time]` takes a recording of symbols and an emission matrix. Each returns a `D.Result[ChainProblem, Real]`: the initial, transition, and emission weights are normalized by their totals, and an invalid weight, likelihood, or symbol is refused with a constructor of `ChainProblem`. The program `switching[S, K, Time]` maps into the one-point object, and its weight is the probability of the symbols.
- `neurodynamics.synapses` provides synaptic filters and population firing rates. `firing_rate` computes the rate with the builtin `sigmoid`, and `impulse_response` integrates a filter from a unit impulse.
- The Jansen–Rit example builds a driven cortical column from the synaptic filters and integrates it with the builtin `odeint`, given an initial column state and a time-varying drive. The program `noisy_column` draws the column under a drive with white noise, which `column_path` integrates with the builtin `sdeint`.
- An example states the SPM12 equations and priors of dynamic causal modeling for fMRI. The module `Spm` gives the neural equation the signature `StateEquation`, and the program `spm_prior` draws the parameters from the prior.
