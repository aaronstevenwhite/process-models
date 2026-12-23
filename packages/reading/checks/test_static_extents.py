"""The SWIFT chain's number of states is a static extent, checked before anything runs.

``chain`` in ``src/reading/examples/swift_likelihood.qvr.md`` returns a ``Chain`` whose
states number ``nat_mul(2, nat_mul(Timer, Word))``. A caller that takes the
chain at that extent checks cleanly; a caller that takes it at any other
extent is refused by the compiler, so no run-time shape check is needed.
"""

from pathlib import Path

from quivers.cli import check_file
from quivers.packages.workspace import Workspace, package_build

CALLER = """import reading.examples.swift_counters as C
import reading.examples.swift_likelihood as S

define states_of(c : S.Chain[2, 1, {states}]) : Real !{{}} =
    return c.unlanded

define chained(p : C.SwiftParams, line : C.Line[2, 1], history : C.Transition[Fin 6]) : Real !{{}} =
    let c <- S.chain[2, 1, 6, 1, 1](p, line, 0.0, history, 12.0, [5.5])
    states_of(c)
"""


def module_roots() -> tuple[Path, ...]:
    """Return the module roots of the package and its dependencies.

    Returns
    -------
    tuple[Path, ...]
        The package's own module root, then the module root of each package
        it depends on.
    """
    resolution = package_build(Workspace(Path(__file__).resolve().parents[1]))
    return (
        resolution.root.module_root(),
        *(package.module_root() for package in resolution.packages if package.source != "builtin"),
    )


def caller_errors(directory: Path, states: int) -> list[str]:
    """Return the errors of checking a caller that takes the chain at ``states`` states.

    Parameters
    ----------
    directory : Path
        A directory for the caller's module.
    states : int
        The number of states the caller's type gives the chain of two words
        and one timer step.

    Returns
    -------
    list[str]
        The messages of the error diagnostics, empty if the caller checks.
    """
    source = directory / f"caller_{states}.qvr"
    source.write_text(CALLER.format(states=states))
    diagnostics = check_file(source, roots=(*module_roots(), directory))
    return [diagnostic.message for diagnostic in diagnostics if diagnostic.severity == "error"]


def test_chain_states_are_twice_the_timer_steps_times_the_words(tmp_path: Path) -> None:
    """Two words and one timer step give a chain of four states; six or two states are refused."""
    assert caller_errors(tmp_path, 4) == []
    for states in (6, 2):
        errors = caller_errors(tmp_path, states)
        assert errors, f"a chain taken at {states} states was not refused"
        assert any("Fin 4" in message and f"Fin {states}" in message for message in errors), errors
