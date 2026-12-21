# Reading

Where readers look, and for how long, is among the most detailed evidence about how language is understood over time. `reading` provides [QVR](https://quivers.dev/reference/qvr/) programs with the standard measures of eye movements and self-paced reading, likelihoods for fixations, and parts of models that generate fixations. Its examples apply these parts to two models of eye-movement control, SWIFT and E-Z Reader.

Each module is a [literate program](https://quivers.dev/reference/qvr/literate-modules/), and `qvr test` runs the tests in the modules and the examples.

## Getting started

In a local project, set the `reading` dependency to the path of this package before running `qvr lock`, and then import `reading` in a QVR module. The [first worked example](src/reading/examples/ez_reader_events.qvr.md) contains runnable QVR tests.

For a published version, install Quivers with the `layers` extra using Python 3.14 or later, and run `qvr add` with the package's publisher-qualified name from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.95'
qvr add @aaronstevenwhite.io/reading
```

## Interface

The package represents a text as regions of character positions, and its other modules take region numbers, character positions and durations as plain integers and reals. The client chooses the regions, the unit of time and every model parameter. The table below lists each public module with its exported names and the mathematical content that its page defines.

| Module | Provides | Mathematical content |
|---|---|---|
| [`reading`](src/reading.qvr.md) | `Direction`, `Region`, `Text`, `region_of`, `word_of` | texts in either direction of reading; regions as half-open intervals of character positions |
| [`reading.paradigms`](src/reading/paradigms.qvr.md) | `Window`, `moving_window`, `before_boundary` | gaze-contingent displays |
| [`reading.fixations`](src/reading/fixations.qvr.md) | `Fixation`, `Measures`, `Increments`, `measures`, `increments` | first fixation, gaze, go-past, selective go-past, and total times, folded over a tensor of fixations; a decomposition into disjoint parts |
| [`reading.selfpaced`](src/reading/selfpaced.qvr.md) | `reveal_clock`, `timeout` | onset times $t_i = \sum_{j<i} d_j$; a deadline as a lower bound |
| [`reading.links`](src/reading/links.qvr.md) | `lagged`, `reader_probability`, `reader_probabilities` | spillover predictors; logistic-normal averages |
| [`reading.sequences`](src/reading/sequences.qvr.md) | `fixation`, `lognormal_fixation` | joint density of a fixation's location and duration |
| [`reading.targeting`](src/reading/targeting.qvr.md) | `bayesian_amplitude`, `launch_bias`, `target_log_weights`, `landing_log_density` | systematic landing error; target choice; a mixture density for landing positions |
| [`reading.activation`](src/reading/activation.qvr.md) | `character_rate`, `word_rates`, `activation_ceiling`, `timer_rate` | processing rates across the visual field |
| [`reading.jumps`](src/reading/jumps.qvr.md) | `Jump`, `JumpProblem`, `PathStep`, `next_jump`, `jump_score`, `wait_score`, `path_score` | sequences of events with exponential waiting times, scored along a tensor of steps |

Only `next_jump` has an effect, which is `random`. The functions of `reading.sequences` return a `Result` whose error is the problem reported by `chronometry`, and `next_jump` returns an error for rates that are negative or not finite. The scoring functions of `reading.jumps` return $-\infty$ for such rates. The remaining functions do not check their arguments, and each page states what its functions assume.

[`chronometry`](https://github.com/quivers-dev/timeseries/tree/main/packages/chronometry) provides distributions of response times and durations, and [`observation`](https://github.com/quivers-dev/timeseries/tree/main/packages/observation) provides the handling of missing values. `reading` depends on both. [`eeg`](https://github.com/quivers-dev/timeseries/tree/main/packages/eeg) and [`meg`](https://github.com/quivers-dev/timeseries/tree/main/packages/meg) model brain activity recorded during reading.

The sources cited across the package are collected under [Package references](src/reading.qvr.md#package-references).

## Examples

The examples simulate and score two models of eye-movement control. E-Z Reader has three pages, and SWIFT has one.

- [Events of the E-Z Reader model](src/reading/examples/ez_reader_events.qvr.md). The page defines how the state of E-Z Reader changes when a timer ends, integration fails, a regression is initiated or a saccade lands. Each event updates one state, and the tests check the updates at fixed draws.
- [Simulating E-Z Reader](src/reading/examples/ez_reader_simulation.qvr.md). The page computes the fixations that a run of the model produces. The simulation applies the events in order within a budget of events and returns the fixations in temporal order, and the tests check the stage timing at fixed draws.
- [The E-Z Reader model](src/reading/examples/ez_reader.qvr.md). The page defines the stages, durations, inputs and saccade targeting of E-Z Reader. The tests check the lexical and landing laws at their means.
- [The SWIFT model](src/reading/examples/swift.qvr.md). The page computes the SWIFT likelihood of a fully observed history. The example combines target selection, landing densities, processing rates and jump scores, and its tests compare each with a value computed by hand.

## Checks

Run `qvr ci source --member reading` at the workspace root to stage the dependencies and check this package. With a lockfile in this package directory, `qvr test --no-cache src` runs the tests of the modules and the examples.

The tests evaluate each definition at a few fixed inputs. Real-valued results are compared in double precision, to within $10^{-12}$ in the modules and to within $10^{-10}$ or tighter in the examples, and counts, flags and sums of listed durations are compared exactly. Each page says which of its functions its tests cover.

Run `python -m pytest -q checks` in this package directory for the host checks, which need pytest beside Quivers. `checks/test_reference_values.py` recomputes, with the Python standard library only, the pinned constants of the tests that are not closed forms: the logistic-normal average of `reading.links`, by the trapezoidal rule on a fine grid and by a separately constructed nine-point Gauss–Hermite rule, and the two-word landing density of `reading.targeting`, written out term by term.

## Versions

The manifest identifies version 0.1.0 and requires Quivers >=0.95. The workspace README describes [how versions are published](https://github.com/aaronstevenwhite/process-models#releases). See the [changelog](CHANGELOG.md) for changes and migration notes.

## License

The package uses the [MIT license](LICENSE), which names Aaron Steven White as the copyright holder.
