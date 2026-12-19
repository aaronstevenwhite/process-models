# Reading

Where readers look, and for how long, is among the most detailed evidence about how language is understood over time. `reading` provides [QVR](https://quivers.dev/reference/qvr/) programs with the standard measures of eye movements and self-paced reading, likelihoods for fixations, and parts of models that generate them. Two examples apply these to SWIFT and E-Z Reader.

Each module is a [literate program](https://quivers.dev/reference/qvr/literate-modules/), and `qvr test` checks the package's examples.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later, and run `qvr add` with the package's publisher-qualified name from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.90'
qvr add @aaronstevenwhite.io/reading
```

## What the package provides

| Module | Provides | Mathematical content |
|---|---|---|
| [`reading`](reading.qvr.md) | `Text`, `Region`, `region_of` | texts and regions in either direction of reading |
| [`reading.fixations`](reading/fixations.qvr.md) | `measures`, `increments` | first fixation, gaze, go-past, and total times, folded over a tensor of fixations; a decomposition into disjoint parts |
| [`reading.selfpaced`](reading/selfpaced.qvr.md) | `reveal_clock`, `timeout` | onset times $t_i = \sum_{j<i} d_j$ |
| [`reading.paradigms`](reading/paradigms.qvr.md) | `moving_window`, `before_boundary` | gaze-contingent displays |
| [`reading.links`](reading/links.qvr.md) | `lagged`, `reader_probability` | spillover predictors; logistic-normal averages |
| [`reading.sequences`](reading/sequences.qvr.md) | `fixation`, `lognormal_fixation` | joint density of a fixation's location and duration |
| [`reading.activation`](reading/activation.qvr.md) | `word_rates`, `activation_ceiling`, `timer_rate` | processing rates across the visual field |
| [`reading.targeting`](reading/targeting.qvr.md) | `target_log_weights`, `landing_log_density` | target choice; a mixture density for landing positions |
| [`reading.jumps`](reading/jumps.qvr.md) | `next_jump`, `jump_score`, `path_score` | sequences of events with exponential waiting times, scored along a tensor of steps |

The examples simulate and score two models of eye-movement control, [SWIFT](reading/examples/swift.qvr.md) and E-Z Reader. E-Z Reader has three pages: [the model](reading/examples/ez_reader.qvr.md), [its events](reading/examples/ez_reader/events.qvr.md) and [the simulation](reading/examples/ez_reader/simulation.qvr.md).

## Related packages

[`chronometry`](https://github.com/quivers-dev/timeseries/tree/main/packages/chronometry) provides distributions of response times and durations, and [`observation`](https://github.com/quivers-dev/timeseries/tree/main/packages/observation) the handling of missing values. [`eeg`](https://github.com/quivers-dev/timeseries/tree/main/packages/eeg) and [`meg`](https://github.com/quivers-dev/timeseries/tree/main/packages/meg) model brain activity recorded during reading.

[MIT license](LICENSE) · [References](REFERENCES.md) · [Changelog](CHANGELOG.md)
