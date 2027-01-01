# Reading

Where readers look, and for how long, is among the most detailed evidence about how language is understood over time. `reading` provides [QVR](https://quivers.dev/reference/qvr/) programs with the standard measures of eye movements and self-paced reading, likelihoods for fixations, and parts of models that generate fixations. Its examples apply these parts to two models of eye-movement control, SWIFT and E-Z Reader.

Each module is a [literate program](https://quivers.dev/reference/qvr/literate-modules/), and `qvr test` runs the tests in the modules and the examples.

## Getting started

In a local project, set the `reading` dependency to the path of this package before running `qvr lock`, and then import `reading` in a QVR module. The [first worked example](src/reading/examples/ez_reader_events.qvr.md) contains runnable QVR tests.

For a published version, install Quivers with the `layers` extra using Python 3.14 or later, and run `qvr add` with the package's publisher-qualified name from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.100'
qvr add @aaronstevenwhite.io/process_models/reading
```

## Interface

The package represents a text as regions of character positions, and its other modules take region numbers, character positions and durations as plain integers and reals. The client chooses the regions, the unit of time and every model parameter. The table below lists each public module with its exported names and the mathematical content that its page defines.

| Module | Provides | Mathematical content |
|---|---|---|
| [`reading`](src/reading.qvr.md) | `Direction`, `Region`, `Text`, `region_of`, `word_of` | texts in either direction of reading; regions as half-open intervals of character positions, held on a tensor axis in reading order |
| [`reading.paradigms`](src/reading/paradigms.qvr.md) | `Window`, `moving_window`, `before_boundary` | gaze-contingent displays |
| [`reading.fixations`](src/reading/fixations.qvr.md) | `Fixation`, `Measures`, `Increments`, `measures`, `increments` | first fixation, gaze, go-past, selective go-past, and total times, folded over a tensor of fixations; a decomposition into disjoint parts |
| [`reading.selfpaced`](src/reading/selfpaced.qvr.md) | `timeout`, `trial`, `trial_score` | onset times $t_i = \sum_{j<i} d_j$; a deadline as a lower bound; the likelihood of a trial under a latency law |
| [`reading.links`](src/reading/links.qvr.md) | `lagged`, `reader_probability`, `reader_probabilities` | spillover predictors; logistic-normal averages |
| [`reading.sequences`](src/reading/sequences.qvr.md) | `fixation`, `placement`, `fixation_score`, `lognormal_fixation` | joint density of a fixation's location and duration |
| [`reading.targeting`](src/reading/targeting.qvr.md) | `bayesian_amplitude`, `launch_bias`, `target_log_weights`, `landing_log_density`, `LandingLaw`, `LinearLanding`, `Swift`, `Landings`, `SwiftLandings` | systematic landing error; target choice; a mixture density for landing positions under any landing law |
| [`reading.activation`](src/reading/activation.qvr.md) | `character_rate`, `word_rates`, `activation_ceiling`, `timer_rate` | processing rates across the visual field |
| [`reading.jumps`](src/reading/jumps.qvr.md) | `Jump`, `JumpProblem`, `PathStep`, `jump_from`, `next_jump`, `jump_steps`, `jump_path`, `jump_score`, `wait_score`, `path_score` | sequences of events with exponential waiting times, scored along a tensor of steps |

The likelihoods are stated as programs. `trial`, `fixation`, `placement`, `jump_steps`, `jump_path` and the `landing` program of `Landings` observe their data, and the meaning of each is the weight that it puts on those data. `fixation`, `placement`, `jump_path` and `landing` always return the integer 0, which carries no information. These programs validate nothing. Only `next_jump` draws, and its effect is `random`.

Each program has a validated score beside it, with the empty effect row. `trial_score`, `fixation_score` and `lognormal_fixation` return a `Result` whose error is the problem reported by `timeseries/observation` or `timeseries/chronometry`. `jump_score`, `wait_score` and `path_score` return a `Result` whose error is a `JumpProblem`: `InvalidRates` for rates that are negative or not finite, and `InvalidJump` for a jump that names no event or has a negative or infinite wait. A valid jump to an event of rate zero has a score of $-\infty$. `jump_from` returns `InvalidRates` in the same case.

The remaining functions do not check their arguments, and each page states what its functions assume.

[`timeseries/chronometry`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/chronometry) provides distributions of response times and durations, and [`timeseries/observation`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/observation) provides the handling of missing values. [`timeseries/clocks`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/clocks) represents the time bases of a recording and of the events that it responds to, and the test of onset times in `reading.selfpaced` uses its grids. `reading` depends on all three. [`timeseries/eeg`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/eeg) and [`timeseries/meg`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/meg) model brain activity recorded during reading.

The sources cited across the package are collected under [Package references](src/reading.qvr.md#package-references).

## Examples

The examples simulate and score two models of eye-movement control. E-Z Reader has three pages and a page of shared test inputs, and SWIFT has four pages.

- [Events of the E-Z Reader model](src/reading/examples/ez_reader_events.qvr.md). The page defines how the state of E-Z Reader changes when a timer ends, integration fails, a regression is initiated or a saccade lands, and it refuses a timer that names no word. Each event updates one state, and the tests check the updates at fixed draws.
- [Fixtures for the E-Z Reader tests](src/reading/examples/ez_reader_fixtures.qvr.md). The page defines a one-letter word and a packet of draws at their means, which the tests of the events and of the simulation import. It has no tests of its own.
- [Simulating E-Z Reader](src/reading/examples/ez_reader_simulation.qvr.md). The page computes the fixations that a run of the model produces. The simulation applies the events in order within a budget of events and returns the fixations in temporal order. The tests check the stage timing at fixed draws and the moments of seeded runs.
- [The E-Z Reader model](src/reading/examples/ez_reader.qvr.md). The page defines the stages, durations, inputs and saccade targeting of E-Z Reader. The tests check the lexical means at fixed inputs and the landing law against values computed by hand.
- [The SWIFT model](src/reading/examples/swift.qvr.md). The page evaluates the parts of SWIFT that the package provides, which are target selection, landing densities, processing rates and jump scores. Its tests compare each part with a value computed by hand.
- [The SWIFT counters](src/reading/examples/swift_counters.qvr.md). The page states the parameters and counters of SWIFT, the change that each transition makes to the counters, and their rates, and it scores a segment of a history as a path of timed events. Its test compares the rates of three states with values that the host checks recompute.
- [The SWIFT likelihood of a history](src/reading/examples/swift_likelihood.qvr.md). The page computes the SWIFT likelihood of a fully observed history, in which the targets of the saccades are summed out by a chain over the saccades and mislocated fixations are included.
- [SWIFT histories with enumerated likelihoods](src/reading/examples/swift_histories.qvr.md). The page scores twelve histories and compares each likelihood with an enumeration over every sequence of targets. It also checks the refusals of the score and the rule that reads the labile stage at a landing.

## Checks

Run `qvr ci source --member reading` at the workspace root to stage the dependencies and check this package. With a lockfile in this package directory, `qvr test --no-cache src` runs the tests of the modules and the examples.

Most tests evaluate a definition at a few fixed inputs. Real-valued results are compared in double precision, to within $10^{-12}$ in the modules and to within $10^{-9}$ or tighter in the examples, and counts, flags and sums of listed durations are compared exactly. The seeded tests of `reading.jumps` and of the E-Z Reader simulation compare frequencies and moments of repeated draws with their expected values, to within four standard deviations of each statistic. Each page says which of its functions its tests cover.

Run `python -m pytest -q checks` in this package directory for the host checks, which need pytest beside Quivers. `checks/test_reference_values.py` recomputes, with the Python standard library only, the pinned constants of the tests that are not closed forms. These are the logistic-normal average of `reading.links`, by the trapezoidal rule on a fine grid and by a separately constructed nine-point Gauss–Hermite rule; the landing densities of `reading.targeting` over two words and over two saccades, written out term by term; the gamma shape, the landing densities, the moments of repeated runs and the refixation probabilities of the E-Z Reader pages; the rates of the SWIFT counters at three states; and the likelihoods of the SWIFT histories, by an enumeration that runs the counters for every sequence of targets.

`checks/test_static_extents.py` uses the Quivers checker to show that the number of states of the SWIFT chain is a static extent: a caller that takes the chain of two words and one timer step at four states checks, and a caller at six or at two states is refused before anything runs.

## Versions

The manifest identifies version 0.1.0 and requires Quivers >=0.100. The workspace README describes [how versions are published](https://github.com/aaronstevenwhite/process-models#releases). See the [changelog](CHANGELOG.md) for changes and migration notes.

## License

The package uses the [MIT license](LICENSE), which names Aaron Steven White as the copyright holder.
