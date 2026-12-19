# Changelog

## Unreleased

- Compute the firing rate with the builtin `sigmoid`.
- Change `forward_log_likelihood[State, Time]` to fold over a `Real[Fin Time, Fin State]` tensor of observation likelihoods.

## 0.1.0

- Compute the rates of linear, bilinear, and nonlinear models of interacting regions, and the equilibrium of the linear model.
- Score hidden switching states by a normalized forward recursion.
- Expose synaptic filters and population firing rates, with a driven cortical column in an example.
- Include an example that states the SPM12 equations and priors of dynamic causal modeling for fMRI.
