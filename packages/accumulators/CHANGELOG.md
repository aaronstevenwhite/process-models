# Changelog

## Unreleased

- Take the clocks of a ballistic race as a `Ballistic[Fin Clock]` tensor in `ballistic_score[Clock]`, and fold the race along it.
- Average a narrow range of starting points with the nodes and weights of `gauss_legendre`.
- Score deadline and nonwinning clocks with direct normal-tail integration in log space when needed, so a rounded cumulative probability cannot turn a finite log survival into negative infinity.

## 0.1.0

- Score first passage under Wiener diffusion and linear ballistic accumulation.
