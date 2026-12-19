# Accumulators

Many models of choice explain which response is made and when by a single process: evidence accumulates until it reaches a boundary, the boundary determines the response, and the time of arrival determines the latency. `accumulators` scores a choice and its latency under two such models in [QVR](https://quivers.dev/reference/qvr/) programs: the diffusion model, in which one process moves between two boundaries, and the linear ballistic accumulator, in which each response has its own process and the first to reach its threshold wins.

The module is a [literate program](https://quivers.dev/reference/qvr/literate-modules/) whose examples `qvr test` checks.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later, and run `qvr add` with the package's publisher-qualified name from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.90'
qvr add @aaronstevenwhite.io/accumulators
```

## What the package provides

| Module | Provides | Mathematical content |
|---|---|---|
| [`accumulators`](accumulators.qvr.md) | `wiener_score`, `ballistic_passage`, `ballistic_score` | first passage of a diffusion; linear ballistic accumulation |

## Related packages

[`chronometry`](https://github.com/quivers-dev/timeseries/tree/main/packages/chronometry) provides the latency laws and the independent races that the ballistic scores build on, and [`observation`](https://github.com/quivers-dev/timeseries/tree/main/packages/observation) the problems that the scores report.

[MIT license](LICENSE) · [References](REFERENCES.md) · [Changelog](CHANGELOG.md)
