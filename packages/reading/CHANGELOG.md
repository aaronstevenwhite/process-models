# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- Reading regions and display windows. `region_of` finds the region at a position, and `moving_window` and `before_boundary[Fixation]` take the reading direction and the fixated positions as an `Int[Fin Fixation]` tensor.
- First-pass, go-past and total measures derived from fixations. `measures[Step]` and `increments[Step]` take the fixations as a `Fixation[Fin Step]` tensor. A trial that ends before the eyes leave the target bounds the gaze duration, the go-past time and the selective go-past time from below.
- Scores of offered fixation locations and censored latencies under a common chronometry law. `fixation[Location]` and `lognormal_fixation[Location]` take the location scores as a `Real[Fin Location]` vector.
- Self-paced reveal times, and a landing amplitude estimated from sensory and prior uncertainty.
- Increments of first-pass and later regional measurements for joint models.
- Spillover predictors that stay within a contiguous run of one segment identifier, and logistic predictions averaged over reader intercepts.
- Character processing rates and landing densities.
- `path_score[Event, Step]` scores a path of timed jumps with terminal censoring. It takes the steps as a `PathStep[Event][Fin Step]` tensor.
- An E-Z Reader example in three pages: the model, its events and the simulation. The simulation takes padded letters with a presence mask, scans a static number of events, and returns the fixations compacted into a tensor with their count. The eye-to-brain delay applies to every fixation.
- A SWIFT example of activation and saccade targeting.
- Reference values computed with the Python standard library check the nine-point reader average and the mixture landing density.
