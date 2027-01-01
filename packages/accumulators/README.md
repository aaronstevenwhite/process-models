# Accumulators

A model of a choice experiment must assign a joint probability to which response was made and when. Accumulator models derive both measurements from one event, the arrival of accumulating evidence at a boundary: the boundary that is reached determines the response, and the time of arrival determines the latency. `accumulators` scores a choice and its latency under two such models in [QVR](https://quivers.dev/reference/qvr/) programs.

In the diffusion process of [Ratcliff (1978)](https://doi.org/10.1037/0033-295X.85.2.59), one process moves between two boundaries. In the linear ballistic accumulator of [Brown and Heathcote (2008)](https://doi.org/10.1016/j.cogpsych.2007.12.002), each response has its own process, and the first to reach its threshold determines the response.

The three modules of the package are [literate programs](https://quivers.dev/reference/qvr/literate-modules/) that `qvr test` checks, and the References list of the root module gives the three sources in full.

## Getting started

Given the parameters of a diffusion or of a set of ballistic accumulators, the package returns the log joint density of an observed response and its latency, or the log probability that no response occurred by a deadline. For the ballistic race it also gives the finishing time of one accumulator as a distribution and a program that draws the outcome of a race. It does not fit parameters, and it does not simulate the diffusion.

Use Python 3.14 or later and Quivers >=0.100 with its `layers` extra. In a checkout of this workspace, set the `accumulators` dependency of your project to the path of this package, for instance `accumulators = { path = "../../packages/accumulators" }` from a client in the workspace's `examples` directory, and run `qvr lock`. From the registry, install Quivers and run `qvr add` with the publisher-qualified name of the package from the directory that contains your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.100'
qvr add @aaronstevenwhite.io/process_models/accumulators
```

The registry name resolves only for published versions.

Import the module with `import accumulators as A`, and import `chronometry.races as R` to build the race record that `A.ballistic_score` takes. The [worked example](src/accumulators/examples/passage_at_zero.qvr.md) is a complete module with a test that `qvr test` runs.

## Interface

The package has three public modules, and the root `accumulators` re-exports the names of the other two.

| Module | Provides | Mathematical content |
|---|---|---|
| [`accumulators`](src/accumulators.qvr.md) | `wiener_score`, and every name of the two modules below | first passage of a diffusion |
| [`accumulators.ballistic`](src/accumulators/ballistic.qvr.md) | `ballistic_passage`, `BallisticFinish`, `BallisticClock` | linear ballistic accumulation |
| [`accumulators.race`](src/accumulators/race.qvr.md) | `ballistic_score`, `ballistic_race`, `ballistic_outcome` | a race of linear ballistic accumulators |

The interface has three records and one family. A `Diffusion` holds the boundary separation, nondecision delay, relative starting point, and drift of a Wiener process with unit variance, and a `Boundary` is `Lower` or `Upper`. A `Ballistic` holds the threshold, range of starting points, mean rate, and rate standard deviation of one accumulator. A `Passage` holds the density and cumulative probability of one accumulator's finishing time.

`wiener_score` takes a `Diffusion`, a `Boundary`, and a latency, and returns the log joint density of that boundary and latency. `ballistic_passage` takes a `Ballistic` and a decision time and returns a `Passage`. `ballistic_score[Clock]` takes a tensor of `Clock` accumulators, a shared nondecision delay, and a `Record` of [`chronometry.races`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/chronometry), which is either a winner with its time or a deadline, and returns the log joint density of the winner and its time or the log probability that no accumulator finished by the deadline. The type checker establishes that the tensor has exactly `Clock` entries, and the score checks the winner's position when it runs.

`BallisticFinish` is the distribution of one accumulator's finishing time, which a program can observe, censor, or sample, and `BallisticClock` presents it as a `LatencyLaw` of `timeseries/chronometry`. `ballistic_race[Clock]` is the program whose weight `ballistic_score` returns. It observes a finishing time for every clock, with every clock but the winner right-censored. `ballistic_outcome[Clock]` samples a finishing time for every clock and returns the first finish or the deadline.

`wiener_score`, `ballistic_passage`, and `ballistic_score` have no effect. `ballistic_outcome` and the sampler of `BallisticFinish` draw random numbers. Each of the first three returns a `Result` whose error is a `Problem` of [`timeseries/observation`](https://github.com/quivers-dev/timeseries/tree/v0.1.0/packages/observation): `InvalidParameters` for a record outside its domain, `InvalidObservation` for a time or winner outside its domain, and `NoAlternatives` for a race without accumulators.

Under both models, a positive latency no later than the delay is an impossible observation with the score $-\infty$. Each module states the full conditions and the order in which they are checked. The distribution and the two programs do not validate their parameters.

The client chooses the unit of time, which latencies, delays, and deadlines must share, and fixes the scale of the ballistic parameters, since multiplying the threshold, range, mean rate, and rate standard deviation by a common constant leaves the law unchanged. The diffusion has unit variance, and so parameters estimated under another convention must be rescaled. An accumulator whose rate is not positive never finishes, and `BallisticFinish` places that probability at $+\infty$. The ballistic race thus leaves a positive probability that no accumulator ever finishes, and the score does not condition on a response.

## Examples

- [Passage at the start of a trial](src/accumulators/examples/passage_at_zero.qvr.md) calls `ballistic_passage` at a decision time of zero, where the closed forms divide by the time. With a threshold of $1$ and starting points in $[0, 0.5]$, the accumulator starts strictly below threshold, and the cumulative probability is exactly zero.

## Checks

Run `qvr ci source --member accumulators` at the workspace root to stage the Time Series dependencies and check this package. With a lockfile in this package directory, `qvr test --no-cache src` runs the tests of the modules and of the example, and `python -m pytest -q checks` recomputes the reference values that those tests pin.

The tests run in float64. They compare the ballistic density, cumulative probability, and race scores with pinned values to within $10^{-12}$, for two identical clocks and for two distinct ones, and they compare a biased diffusion with drift with pinned log densities at both boundaries.

`checks/test_reference_values.py` computes these values independently with the Python standard library, from Eqs. 1 to 3 of [Brown and Heathcote (2008)](https://doi.org/10.1016/j.cogpsych.2007.12.002) and from the series given by [Navarro and Fuss (2009)](https://doi.org/10.1016/j.jmp.2009.02.003). It does the same for the passage laws on either side of the switch between quadrature and the closed form, and for the probability of never finishing and the conditional quartiles of the finishing time.

The tests also pin log survival scores in the far tail to within $10^{-8}$ or tighter. They check the order of the reported problems on five cases and each remaining refusal of the race score on its own. They check each parameter condition of the diffusion on its own, including the limits of each range and values that are not numbers, and they check the bounds of the passage law. Finally, they check that the two boundaries of an unbiased diffusion without drift have equal density.

Seeded runs of 4000 draws compare the sampler of `BallisticFinish` with the passage law and the outcomes of `ballistic_outcome` with the race likelihood. Each frequency must lie within about four binomial standard deviations of its probability, a tolerance between $0.024$ and $0.035$. A deadline at or before the delay must have a score of exactly zero.

## Versions

The manifest identifies version 0.1.0, which requires Quivers >=0.100, and the supported runtime is Python 3.14 or later. Workspace release 0.1.0 publishes `accumulators` at 0.1.0 under `aaronstevenwhite.io`, and `qvr add @aaronstevenwhite.io/process_models/accumulators` adds it to a project. See the [changelog](CHANGELOG.md) for changes and migration notes.

## License

The package uses the [MIT license](LICENSE). Copyright (c) 2026 Aaron Steven White.
