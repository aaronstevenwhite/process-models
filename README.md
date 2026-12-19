# Process models

Many theories of the mind and brain take the form of a model of the process that produces a measurement: evidence that accumulates until a response is made, attention that moves from word to word as a text is read, or regions of the brain that excite and inhibit one another. Such a model makes claims that go beyond the measurement itself, and it predicts data only when it is paired with a model of how the measurement is taken. This workspace provides [QVR](https://quivers.dev/reference/qvr/) packages that state models of this kind. They take latency distributions, noise models, and models of the fMRI signal from the [Time Series](https://github.com/quivers-dev/timeseries) workspace, and each can be installed separately.

The packages are [literate programs](https://quivers.dev/reference/qvr/literate-modules/). Each module states its definitions mathematically, gives the source of each, and includes examples that `qvr test` checks.

## Packages

| Package | What it models |
|---|---|
| [`reading`](packages/reading) | eye movements and self-paced reading, with the SWIFT and E-Z Reader models of eye-movement control as examples |
| [`accumulators`](packages/accumulators) | a choice and its latency as the first passage of a diffusion or of racing linear ballistic accumulators |
| [`neurodynamics`](packages/neurodynamics) | neural activity as a dynamical system or a sequence of states, with the Jansen–Rit model and dynamic causal modeling for fMRI as examples |

## Use a package

Install Quivers with the `layers` extra using Python 3.14 or later, and run `qvr add` with the publisher-qualified name of a package from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.90'
qvr add @aaronstevenwhite.io/reading
```

The [release guide](RELEASING.md) describes how versions are checked and published.

[MIT license](LICENSE)
