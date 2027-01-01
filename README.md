# Process Models

[![Check](https://github.com/aaronstevenwhite/process-models/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/aaronstevenwhite/process-models/actions/workflows/check.yml)

Many theories of the mind and brain take the form of a model of the process that produces a measurement: evidence that accumulates until a response is made, attention that moves from word to word as a text is read, or regions of the brain that excite and inhibit one another. Such a model makes claims that go beyond the measurement itself, and it predicts data only when it is paired with a model of how the measurement is taken. This workspace provides [QVR](https://quivers.dev/reference/qvr/) packages that state models of this kind. They take clocks, latency distributions, noise models, convolution kernels, and models of the fMRI signal from the [Time Series](https://github.com/quivers-dev/timeseries) workspace, and each can be installed separately.

The packages are [literate programs](https://quivers.dev/reference/qvr/literate-modules/). Each module states its definitions mathematically, gives the source of each, and includes tests that `qvr test` checks.

The collection covers three kinds of process: the accumulation of evidence toward a choice, the control of eye movements and of self-paced presentation in reading, and the dynamics of interacting neural populations. Each member implements particular published models of its kind, which its README lists. General coverage of any of the three fields, such as hierarchical fitting of choice models or reference fits of the reading models, is outside the collection.

## Getting started

Use Python 3.14 and Quivers 0.100.0 with its `layers` extra, the versions that the checks in this repository install. From a checkout, run `qvr ci layout` at the workspace root to check the member manifests and list the members. Then run `qvr ci source --member accumulator_deadline` to check the linked client. The command stages the client's dependencies, builds it against the `accumulators` member by path and runs its one test. The expected result is a successful build and one passing test. The client is [Scoring two candidate accumulators](examples/accumulator_deadline/src/accumulator_deadline.qvr.md).

### Use a package

Install Quivers with the `layers` extra using Python 3.14 or later, and run `qvr add` from the directory that contains the project's `qvr.toml`, with the name of one package, as `@aaronstevenwhite.io/process_models/reading` below.

```sh
python -m pip install 'quivers[layers]>=0.100'
qvr add @aaronstevenwhite.io/process_models/reading
```

[Releases](#releases) describes how versions are checked and published.

## Packages

The table lists the members in manifest order. No member depends on another. From Time Series, `accumulators` depends on `timeseries/chronometry` and `timeseries/observation`, `reading` on those two and `timeseries/clocks`, and `neurodynamics` on `timeseries/clocks`, `timeseries/convolution`, and `timeseries/fmri`. The workspace has no optional integrations.

| Member | Purpose | Direct siblings |
| --- | --- | --- |
| [`accumulators`](packages/accumulators/README.md) | Scores a choice and its latency as the first passage of a Wiener diffusion or of a race of linear ballistic accumulators. | None |
| [`neurodynamics`](packages/neurodynamics/README.md) | States neural activity as a dynamical system or a sequence of discrete states that a measurement model can read, with the Jansen–Rit model and dynamic causal modeling for fMRI as examples. | None |
| [`reading`](packages/reading/README.md) | Represents a text as regions of character positions and scores fixation sequences and self-paced reading times, with the SWIFT and E-Z Reader models of eye-movement control as examples. | None |

## Examples

- [Scoring two candidate accumulators](examples/accumulator_deadline/src/accumulator_deadline.qvr.md) asks what a trial without a response contributes to a likelihood under a race of linear ballistic accumulators. It uses `accumulators` and the race records of `timeseries/chronometry`, and it is in `examples/accumulator_deadline`. Run `qvr ci source --member accumulator_deadline` at the workspace root to check it.

## Development

Publishable members are in `packages/`, one directory per member, and `qvr-workspace.toml` enumerates them. External clients are in `examples/` and are registered under `[source].packages` in `.github/qvr-ci.toml`. Each member keeps its literate modules under `src/` and its own worked examples under `src/<name>/examples/`.

Run `qvr ci layout` at the workspace root to check the layout, and `qvr ci source --member MEMBER` for each member and each registered client. The source check stages sibling dependencies by path, fetches the Time Series packages at the commit that `.github/qvr-ci.toml` pins, and runs the literate tests. Members are reusable libraries: they track no `qvr.lock` and resolve their dependencies afresh.

The checks run on Linux in continuous integration. They read no data from outside the repository.

## Releases

The workspace is released at 0.1.0 under the tag `v0.1.0`, and every member is at 0.1.0, its first release. A workspace release records its Git commit and the selected version of each member. Set member versions in their `qvr.toml` files and the workspace version in `.github/qvr-ci.toml`. Lockfiles are not tracked.

### Prerequisites

The workspace must be in the public `aaronstevenwhite/process-models` repository that `.github/qvr-ci.toml` names, since consumers fetch member sources at the published Git commit. The members depend on packages of the [Time Series](https://github.com/quivers-dev/timeseries) workspace, which must be published at the versions that the member manifests require. The Quivers version that the setup action pins must be available on PyPI.

### Checks before a release

On pull requests and pushes to `main`, the layout job checks the member manifests. The source job builds each member against its path-linked siblings and the Time Series packages at the commit that `.github/qvr-ci.toml` pins, and it runs the member's literate tests on Linux. The setup action pins the released Quivers version.

### Publishing a release

1. Set each changed member's version and changelog, raise dependency
   minimums where required, and set the workspace version in
   `.github/qvr-ci.toml`.
2. Merge to `main` and wait for the layout job and every member's source job
   to pass on the merge commit.
3. Tag that commit `vMAJOR.MINOR.PATCH` and publish a stable GitHub
   release. For the initial release, save the notes as `release-notes.md`
   and use these commands.

   ```sh
   git tag -a v0.1.0 -m "Process Models 0.1.0"
   git push origin v0.1.0
   gh release create v0.1.0 --verify-tag --title "Process Models 0.1.0" --notes-file release-notes.md
   ```

4. The verified-tag job writes a publication plan, and the publisher then
   writes the member records before the workspace record. Publication starts
   without an approval step, so publish the GitHub release only when the
   members are ready.
5. The public verification job installs the published workspace and its
   members in a fresh consumer.

A publication resumed after an interruption reuses records that already match the plan's source and versions.

### Publishing credential

Set `QVR_ATPROTO_APP_PASSWORD` as a secret in the `package-index` environment, using a dedicated app password for `aaronstevenwhite.io`, and configure the environment to permit only version tags. Only the publishing step receives the password. The Quivers reference explains [package publication and grants](https://quivers.dev/reference/qvr/packages/#publish-and-grant-a-name).

### Provenance claims

[Provenance claims](https://quivers.dev/reference/qvr/packages/#splits-and-merges) record which published packages the members come from. They name published releases, so write them after the release is verified. The fixation score of `reading` comes from `@aaronstevenwhite.io/parser_linking/response_models`. The declaration in `.github/review/` states that pair ahead of the release, and a workflow checks it with `qvr ci provenance-check .github/review/*.json` when a push changes it.

The command checks the declaration against the published source and the members in the working tree, and it refuses a relation or a change that differs from the one that it computes. It needs no release tag and no credentials, and it writes no record.

The `derive` command below drafts the claim in `reading.json` and lists the symbols that it cannot pair, and those must be paired or dropped by hand before the claim is published.

```sh
qvr provenance derive --from @aaronstevenwhite.io/parser_linking/response_models@0.1.0 \
  --to @aaronstevenwhite.io/process_models/reading@0.1.0 --draft reading.json
```

The completed draft should hold the pair of [the reviewed declaration](.github/review/reading-from-response-models.json), which relates `response_models.likelihood.fixation` to `reading.sequences.lognormal_fixation` as adapted. Publication is a manual step that no workflow performs. Once the owner of the workspace has approved the completed draft, publish it with `qvr provenance publish reading.json`. The source and the target have the same publisher, so the claim needs no endorsement.

See the [workspace changelog](CHANGELOG.md) for changes shared by the members.

## License

The workspace uses the [MIT license](LICENSE). Copyright (c) 2026 Aaron Steven White. Each member has the same license in its own directory.
