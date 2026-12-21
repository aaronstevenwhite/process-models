# Accumulators

Many models of choice explain which response is made and when by a single process: evidence accumulates until it reaches a boundary, the boundary determines the response, and the time of arrival determines the latency. `accumulators` scores a choice and its latency under two such models in [QVR](https://quivers.dev/reference/qvr/) programs. In the diffusion model of Ratcliff (1978), one process moves between two boundaries. In the linear ballistic accumulator of Brown and Heathcote (2008), each response has its own process, and the first to reach its threshold determines the response.

The module is a [literate program](https://quivers.dev/reference/qvr/literate-modules/) whose tests `qvr test` checks. It gives both sources in full beside the definitions that follow them.

## Getting started

Given the parameters of a diffusion or of a set of ballistic accumulators, the package returns the log joint density of an observed response and its latency, or the log probability that no response occurred by a deadline. It does not fit parameters or simulate trials.

Use Python 3.14 or later and Quivers >=0.95 with its `layers` extra. In a checkout of this workspace, set the `accumulators` dependency of your project to the path of this package, for instance `accumulators = { path = "../../packages/accumulators" }` from a client in the workspace's `examples` directory, and run `qvr lock`. From the registry, install Quivers and run `qvr add` with the publisher-qualified name of the package from the directory that contains your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.95'
qvr add @aaronstevenwhite.io/accumulators
```

The registry name resolves only for published versions, and the Versions section gives the publication status.

Import the module with `import accumulators as A`, and import `chronometry.races as R` to build the race record that `A.ballistic_score` takes. The [first worked example](src/accumulators/examples/passage_at_zero.qvr.md) is a complete module with a test that `qvr test` runs.

## Interface

The package has one public module.

| Module | Provides | Mathematical content |
|---|---|---|
| [`accumulators`](src/accumulators.qvr.md) | `wiener_score`, `ballistic_passage`, `ballistic_score` | first passage of a diffusion; linear ballistic accumulation |

The principal abstractions are three records and one family. A `Diffusion` holds the boundary separation, nondecision delay, relative starting point and drift of a Wiener process with unit variance, and a `Boundary` is `Lower` or `Upper`. A `Ballistic` holds the threshold, range of starting points, mean drift and drift standard deviation of one accumulator. A `Passage` holds the density and cumulative probability of one accumulator's finishing time.

`wiener_score` takes a `Diffusion`, a `Boundary` and a latency, and returns the log joint density of that boundary and latency. `ballistic_passage` takes a `Ballistic` and a decision time and returns a `Passage`. `ballistic_score[Clock]` takes a tensor of `Clock` accumulators, a shared nondecision delay and a `Record` of [`chronometry.races`](https://github.com/quivers-dev/timeseries/tree/main/packages/chronometry), which is either a winner with its time or a deadline, and returns the log joint density of the winner and its time or the log probability that no accumulator finished by the deadline.

No definition has an effect. Each returns a `Result` whose error is a `Problem` of [`observation`](https://github.com/quivers-dev/timeseries/tree/main/packages/observation): `InvalidParameters` for a record outside its domain, `InvalidObservation` for a time or winner outside its domain, and `NoAlternatives` for a race without accumulators. Under both models, a positive latency no later than the delay is an impossible observation with the score $-\infty$. The module states the full conditions and the order in which they are checked.

The client chooses the unit of time, which latencies, delays and deadlines must share, and fixes the scale of the ballistic parameters, since multiplying the threshold, range, drift and drift standard deviation by a common constant leaves the law unchanged. The diffusion has unit variance, and so parameters estimated under another convention must be rescaled. The ballistic race leaves a positive probability that no accumulator ever finishes, and the score does not condition on a response.

## Examples

- [Passage at the start of a trial](src/accumulators/examples/passage_at_zero.qvr.md) checks the probability that an accumulator has finished by time zero. With a threshold of $1$ and starting points in $[0, 0.5]$, the accumulator starts strictly below threshold, and the cumulative probability is exactly zero.

## Checks

Run `qvr ci source --member accumulators` at the workspace root to stage the Time Series dependencies and check this package. With a lockfile in this package directory, `qvr test --no-cache src` runs the tests of the module and of the example, and `python -m pytest -q checks` computes the reference values that those tests pin.

The tests run in float64. They compare the ballistic density, cumulative probability and two-clock race scores with pinned values to within $10^{-12}$ at one parameter setting, and they pin log survival scores in the far tail to within $10^{-8}$ or tighter. They check the order of the reported problems on five cases, and they check that the two boundaries of an unbiased diffusion without drift have equal density. A race of two distinct clocks and a biased diffusion with drift are compared with values that `checks/test_reference_values.py` computes independently with the Python standard library, as are the passage laws on either side of the switch between quadrature and the closed form. No test compares the scores with simulated trials.

## Versions

The manifest identifies the initial development version, 0.1.0, which requires Quivers >=0.95. No release of the workspace has been tagged. See the [changelog](CHANGELOG.md) for changes and migration notes.

## License

The package uses the [MIT license](LICENSE). Copyright (c) 2026 Aaron Steven White.
