# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2027-01-01

### Added

- The root module `accumulators` defines the diffusion score and re-exports `accumulators.ballistic`, which gives the finishing time of one linear ballistic accumulator, and `accumulators.race`, which scores and draws a race.
- `wiener_score` scores a first passage under Wiener diffusion, from a `Diffusion` record of parameters, a `Boundary` and a latency. A positive, finite latency no later than the nondecision delay has a score of negative infinity, and a latency that is not positive and finite is an invalid observation.
- `ballistic_passage` takes a `Ballistic` record and a decision time and returns the density and cumulative probability of the finishing time of one linear ballistic accumulator as a `Passage`.
- `BallisticFinish` declares that finishing time as a distribution with an atom at positive infinity for an accumulator that never finishes, and `BallisticClock` presents it as a `LatencyLaw` of `timeseries/chronometry`.
- `ballistic_race[Clock]` states the likelihood of a race as a program that observes a finishing time for every clock, with every clock but the winner right-censored. `ballistic_outcome[Clock]` draws the outcome of a race.
- `ballistic_score[Clock]` scores a race under linear ballistic accumulation. It takes the clocks as a `Ballistic[Fin Clock]` tensor and the outcome as a race record of `chronometry.races`, and it returns the weight of `ballistic_race`.
- A narrow range of starting points is averaged with the nodes and weights of `gauss_legendre`.
- Deadlines and nonwinning clocks are scored by direct normal-tail integration in log space where a rounded cumulative probability would turn a finite log survival into negative infinity.
- Reference values computed with the Python standard library check the diffusion density, the race, the quadrature switch, and the atom and quartiles of the finishing time.
