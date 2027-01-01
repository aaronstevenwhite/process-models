# Changelog

All notable changes to this workspace are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and each package keeps its own changelog under [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2027-01-01

### Added

- The workspace has three members, each at 0.1.0, its first release. [`accumulators`](packages/accumulators/CHANGELOG.md) scores a choice and its latency under the Wiener diffusion model or a race of linear ballistic accumulators. [`neurodynamics`](packages/neurodynamics/CHANGELOG.md) states models of neural states, from interacting regions and neural masses to switching states, that a measurement model can read. [`reading`](packages/reading/CHANGELOG.md) provides measures of eye movements and self-paced reading, likelihoods for fixations, and parts of models that generate fixations. The external client [`accumulator_deadline`](examples/accumulator_deadline/src/accumulator_deadline.qvr.md) under `examples/` scores a race of linear ballistic accumulators against a deadline.

## Lineage

- Pending, unreleased. Package derivation in which `reading` continues the fixation likelihood of `@aaronstevenwhite.io/parser_linking/response_models` 0.1.0, a member of the `@aaronstevenwhite.io/parser_linking` 0.1.0 workspace release, as `reading.sequences.lognormal_fixation`. The [`reading` changelog](packages/reading/CHANGELOG.md#lineage) gives the source, the pending claim and the change that a client makes.
