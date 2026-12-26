"""Collections of lemmas that users add to the proof search."""

from dataclasses import dataclass, replace

from .contracts import contract, predicates
from .lean import Report, check_contract
from .lemmas import Statement, Using
from .libraries import LeanTheorem, environment


@dataclass(frozen=True)
class Lemma:
    """What a lemma says, and optional facts on the way that Lean proves first."""

    ensures: object
    requires: object = ()
    steps: object = ()


class Package:
    """Lemmas about one method or use, kept outside Axiom.

    Lean proves each lemma, so a package cannot add a false one.
    """

    def __init__(self, name):
        if not isinstance(name, str) or not name:
            raise TypeError("expected a nonempty package name")
        self.name = name
        self._lemmas = {}

    def lemma(self, *inputs, proof=None):
        """Add the lemma that the decorated function states about the inputs.

        The function returns an ``ax.Lemma``. ``proof`` names a theorem of an
        ``ax.LeanLibrary`` for a lemma that Axiom does not prove by itself.
        """
        if proof is not None and not isinstance(proof, LeanTheorem):
            raise TypeError("use library.theorem(name) for proof")

        def add(fn):
            name = fn.__name__
            if name in self._lemmas:
                raise ValueError(f"{self.name} already has a lemma {name}")
            self._lemmas[name] = self._statement(name, fn(*inputs), inputs, proof)
            return fn

        return add

    def _statement(self, name, lemma, inputs, proof):
        if not isinstance(lemma, Lemma):
            raise TypeError("a lemma function returns ax.Lemma(...)")

        def state(claim):
            requires = lemma.requires
            return contract(
                lambda *xs: xs[0],
                *inputs,
                requires=(lambda *_: requires) if requires != () else None,
                ensures=lambda *_: claim,
            )

        steps = {}
        for step in predicates(lemma.steps) if lemma.steps != () else ():
            stated = state(step)
            steps.update(dict.fromkeys((*stated.defined, step)))
        if steps and proof is not None:
            raise TypeError("give steps or a Lean proof, not both")
        result = state(lemma.ensures)
        return Statement(
            f"{self.name}.{name}",
            result,
            tuple(s for s in steps if s not in result.requires),
            proof,
        )

    @property
    def lemmas(self) -> tuple[Statement, ...]:
        return tuple(self._lemmas.values())

    def verify(self) -> dict[str, Report]:
        """Prove every lemma on its own."""
        return {name: check(s) for name, s in self._lemmas.items()}

    def __str__(self):
        return "\n".join(map(str, self.lemmas))


def check(statement: Statement) -> Report:
    """Prove one lemma without the help of others."""
    if statement.proof is None:
        return check_contract(statement.contract, derived=statement.steps)
    theorem = statement.proof
    env = environment([theorem.library], ())
    return check_contract(statement.contract, env=env, binding=theorem)


def statements(packages) -> tuple[Statement, ...]:
    if isinstance(packages, Package):
        raise TypeError("pass a list of packages")
    packages = tuple(packages)
    if not all(isinstance(p, Package) for p in packages):
        raise TypeError("expected ax.Package instances")
    return combined(s for p in packages for s in p.lemmas)


def combined(lemmas) -> tuple[Statement, ...]:
    """The lemmas without repetitions. Reports refer to them by name."""
    found = {}
    for s in lemmas:
        if found.setdefault(s.name, s) != s:
            raise ValueError(f"two different lemmas are called {s.name}")
    return tuple(found.values())


def prove(c, lemmas=(), env=None, derived=()) -> Report:
    """Check a contract with the help of these lemmas."""
    using = Using(lemmas)
    return explain(check_contract(c, derived=derived, env=env, using=using), using)


def explain(report: Report, using: Using) -> Report:
    """Name the lemmas used, and those among them that Lean could not prove."""
    if not using.lemmas:
        return report
    used = tuple(dict.fromkeys(s.name for s in using.used))
    notes = ""
    if report.status not in ("PROVED", "CONDITIONAL"):
        by_name = {s.name: s for s in using.lemmas}
        for name in used:
            if check(by_name[name]).status != "PROVED":
                notes += f"Lean could not prove the lemma {name}.\n"
        if using.limited:
            notes += "The search for uses of the lemmas stopped at its limit.\n"
    return replace(report, lemmas=used, diagnostics=notes + report.diagnostics)
