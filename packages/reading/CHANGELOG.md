# Changelog

## Unreleased

- Take fixations as a `Fixation[Fin Step]` tensor in `measures[Step]` and `increments[Step]`, and fold the first-pass state along it.
- Take fixated positions as an `Int[Fin Fixation]` tensor in `before_boundary[Fixation]`.
- Take the steps of a path as a `PathStep[Event][Fin Step]` tensor in `path_score[Event, Step]`, folding the jump scores and adding the final interval once.
- Find the region at a position with `std.data.find`.
- Take the location scores of `fixation[Location]` and `lognormal_fixation[Location]` as a `Real[Fin Location]` vector, matching `chronometry.choice.choice`.
- Split the E-Z Reader example into the model, its events and the simulation. The simulation takes padded letters with a presence mask, scans a static number of events, and returns the fixations compacted into a tensor with their count.

## 0.1.0

- Represent reading regions and display windows.
- Derive first-pass, go-past, and total measures from fixations.
- Score offered fixation locations and censored latencies with a common
  chronometry law.
- Derive self-paced reveal times and estimate a landing amplitude from
  sensory and prior uncertainty.
- Decompose first-pass and later regional measurements into increments for joint models.
- Build segment-bound spillover predictors and average logistic predictions over reader intercepts.
- Compute character processing rates and landing densities, and score paths of
  timed jumps with terminal censoring.
