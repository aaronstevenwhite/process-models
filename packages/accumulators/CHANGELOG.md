# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- `wiener_score` scores a first passage under Wiener diffusion. A positive, finite latency no later than the nondecision delay has a score of negative infinity, and a latency that is not positive and finite is an invalid observation.
- `ballistic_score[Clock]` scores a race under linear ballistic accumulation. It takes the clocks as a `Ballistic[Fin Clock]` tensor and folds the race along it.
- A narrow range of starting points is averaged with the nodes and weights of `gauss_legendre`.
- Deadlines and nonwinning clocks are scored by direct normal-tail integration in log space where a rounded cumulative probability would turn a finite log survival into negative infinity.
- Reference values computed with the Python standard library check the diffusion density, the race and the quadrature switch.
