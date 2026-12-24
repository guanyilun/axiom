"""Send a claim to the verifier for its kind."""

from .capture import Program
from .contracts import Contract, Theorem, contract
from .equivalence import verify_equivalence
from .frontends.loops import loop_hints
from .lean import check_contract
from .libraries import environment
from .modular import Session
from .program import Program as ScientificProgram
from .theorem import Theorem as Property


def verify(
    fn,
    *inputs,
    ensures=None,
    requires=None,
    against=None,
    forall=(),
    libraries=(),
    lemmas=(),
    invariant=None,
    decreases=None,
):
    """Check a mathematical reference or a predicate contract.

    ``invariant`` helps prove loops over the entries of a vector: a function of
    the index, the state and the inputs that states what holds before each step,
    or a tuple with one such function, or None, per loop. For ``while_loop`` it
    takes the state and the inputs. ``decreases`` shows that such a loop stops: a
    function of the state and the inputs that is positive while the loop runs and
    drops by 1 or more in every step. Lean proves both too.
    """
    if isinstance(fn, (ScientificProgram, Property)):
        if forall or libraries or lemmas:
            raise TypeError("operator options are not supported for scientific claims")
        with Session() as session:
            return session.verify(
                fn,
                *inputs,
                ensures=ensures,
                requires=requires,
                against=against,
                invariant=invariant,
                decreases=decreases,
            )
    if (libraries or lemmas) and (
        against is not None or hasattr(fn, "__axiom_impl__") or hasattr(fn, "__axiom__")
    ):
        raise TypeError(
            "use lemma hints on a direct contract or bind a primitive with proof="
        )
    hinted = invariant is not None or decreases is not None
    if hinted and against is None and not hasattr(fn, "__axiom_impl__"):
        raise TypeError("a hint for loops needs a program or @ax.implements")
    env = environment(libraries, lemmas)
    if isinstance(fn, Program):
        if inputs or against is not None or ensures is None:
            raise TypeError("use verify(program, ensures=...)")
        return check_contract(
            fn.property(ensures, requires=requires, forall=forall), env=env
        )
    if isinstance(fn, Contract):
        if (
            inputs
            or against is not None
            or ensures is not None
            or requires is not None
            or forall
        ):
            raise TypeError(
                "a captured property already binds its inputs and conditions"
            )
        return check_contract(fn, env=env)

    if isinstance(fn, Theorem):
        if any(x is not None for x in (requires, ensures, against)) or forall:
            raise TypeError("the theorem declares its own statement")
        return check_contract(fn.statement(*inputs), env=env)
    if against is not None or hasattr(fn, "__axiom_impl__"):
        if requires is not None or ensures is not None:
            raise TypeError("decorated equivalence takes its contract from @ax.spec")
        return verify_equivalence(
            fn,
            inputs,
            fn.__axiom_impl__ if against is None else against,
            forall=forall,
            hints=loop_hints(invariant, decreases),
        )
    if hasattr(fn, "__axiom__"):
        with Session() as session:
            return session.verify(
                fn, *inputs, requires=requires, ensures=ensures, forall=forall
            )
    if ensures is None:
        raise TypeError("supply a postcondition")
    c = contract(fn, *inputs, ensures=ensures, requires=requires, forall=forall)
    return check_contract(c, env=env)
