"""Trace operator helpers once per signature and instantiate their typed results."""

from dataclasses import dataclass, replace
from inspect import signature

from .contracts import Contract, contract, invertible, walk
from .core import Entry, LinearOperator, Operator, scalar, substitute
from .core.operators import _partial_operations
from .libraries import LeanTheorem


@dataclass(frozen=True)
class ExternalLaw:
    name: str
    requires: tuple
    ensures: tuple

    def specialize(self, mapping):
        return ExternalLaw(
            self.name,
            tuple(substitute(p, mapping) for p in self.requires),
            tuple(substitute(p, mapping) for p in self.ensures),
        )


@dataclass(frozen=True)
class Call:
    index: int
    args: tuple
    guards: tuple
    result: Operator
    ensures: tuple
    actual: Operator
    laws: tuple[int, ...]


@dataclass(frozen=True)
class Proof:
    name: str
    target: Contract
    calls: tuple[Call, ...]
    abstract: Contract
    result: Operator | None
    guarantees: tuple
    external: bool
    laws: tuple[ExternalLaw, ...]
    binding: LeanTheorem | None


def trace_graph(root, inputs, requires, ensures, forall, context):
    """Return a topological list of universally quantified helper proofs."""
    proofs, seen, active = [], {}, set()

    def visit(fn, formals, competitors=()):
        if fn in active:
            raise ValueError("recursive @verified calls need an induction proof")
        component = fn.__axiom__
        pre, post = component.requires, component.ensures
        if fn is root:
            pre = pre if requires is None else requires
            post = post if ensures is None else ensures
        if post is None:
            raise ValueError(f"{component.name} needs a postcondition")
        active.add(fn)
        calls = []
        laws = {}
        bindings = {}

        def invoke(child, args):
            if component.external:
                raise TypeError("primitive models must be leaves")
            if not args or not all(isinstance(x, Operator) for x in args):
                raise TypeError("operator helpers require operator or vector arguments")
            for arg in args:
                for node in walk(arg):
                    if (
                        node.op == "var"
                        and node not in formals
                        and node not in bindings
                    ):
                        raise ValueError(f"undeclared input {node.name}")
            key = child, tuple((x.domain, x.codomain) for x in args)
            if key not in seen:
                variables = tuple(
                    LinearOperator(f"$arg{i}", x.domain, x.codomain)
                    for i, x in enumerate(args)
                )
                seen[key] = visit(child, variables)
            index = seen[key]
            child_proof = proofs[index]
            target = child_proof.target
            formal = child_proof.result
            result = LinearOperator(
                f"$call{len(calls)}", formal.domain, formal.codomain
            )
            mapping = dict(zip(target.inputs, args, strict=True))
            mapping[formal] = result
            guards = [invertible(a) for arg in args for a in arg.obligations()]
            guards.extend(substitute(p, mapping) for p in target.requires)
            ensures = tuple(substitute(p, mapping) for p in child_proof.guarantees)
            is_scalar = isinstance(target.output, Entry)
            actual = target.output.args[0] if is_scalar else target.output
            actual = substitute(substitute(actual, mapping), bindings)
            concrete_args = tuple(substitute(x, bindings) for x in args)
            # Specialize transitively, including earlier calls appearing in args.
            actuals = dict(zip(target.inputs, concrete_args, strict=True))
            law_ids = tuple(
                laws.setdefault(law.specialize(actuals), len(laws))
                for law in child_proof.laws
            )
            calls.append(
                Call(
                    index,
                    concrete_args,
                    tuple(guards),
                    result,
                    ensures,
                    actual,
                    law_ids,
                )
            )
            bindings[result] = actual
            return scalar(result) if is_scalar else result

        def body(*args):
            token = context.set(invoke)
            try:
                return component.fn(*args)
            finally:
                context.reset(token)

        if fn is not root and len(signature(post).parameters) != len(formals) + 1:
            raise TypeError(
                "nested operator postconditions must take inputs and result"
            )
        partial = []
        partial_token = _partial_operations.set(partial) if component.external else None
        token = context.set(reject)
        try:
            competitors = tuple(competitors)
            output = body(*formals)
            result, guarantees = None, ()
            if fn is not root:
                if not isinstance(output, (Operator, Entry)):
                    raise TypeError(
                        "operator helpers must return an operator, vector or scalar"
                    )
                value = output.args[0] if isinstance(output, Entry) else output
                result = LinearOperator("$result", value.domain, value.codomain)
                projected = scalar(result) if isinstance(output, Entry) else result
                spec = contract(
                    lambda *xs: projected,
                    *formals,
                    result,
                    ensures=lambda *xs: post(*formals, projected),
                )
                guarantees = spec.ensures

            def postcondition(*args):
                if result is None:
                    return post(*formals, output, *competitors)
                return tuple(substitute(p, {result: value}) for p in guarantees)

            abstract = contract(
                lambda *xs: output,
                *formals,
                *bindings,
                requires=(lambda *xs: pre(*formals)) if pre is not None else None,
                ensures=postcondition,
                forall=competitors,
            )
            # Expose call-site obligations in the theorem even for discarded
            # results. Helper implementation details stay in their own proofs.
            guards = tuple(p for call in calls for p in call.guards)
            abstract = replace(
                abstract,
                inputs=(*formals, *competitors),
                defined=tuple(dict.fromkeys((*guards, *abstract.defined))),
            )
            concrete = replace(
                abstract,
                output=substitute(output, bindings),
                defined=tuple(substitute(p, bindings) for p in abstract.defined),
                ensures=tuple(substitute(p, bindings) for p in abstract.ensures),
            )
        finally:
            context.reset(token)
            if partial_token is not None:
                _partial_operations.reset(partial_token)
        active.remove(fn)
        if component.external:
            if fn is root:
                raise TypeError("verify an operator pipeline that calls the primitive")
            if partial or concrete.defined:
                raise ValueError("primitive models and laws must be total")
            if component.proof is None:
                laws[
                    ExternalLaw(component.name, concrete.requires, concrete.ensures)
                ] = 0
        proofs.append(
            Proof(
                component.name,
                concrete,
                tuple(calls),
                abstract,
                result,
                guarantees,
                component.external and component.proof is None,
                tuple(laws),
                component.proof,
            )
        )
        return len(proofs) - 1

    def reject(*args):
        raise TypeError("use plain specifications in operator predicates")

    forall = tuple(forall)
    if any(
        x.name.startswith("$")
        for x in (*inputs, *forall)
        if isinstance(x, Operator) and x.op == "var"
    ):
        raise ValueError("reserved operator input name")
    visit(root, inputs, forall)
    return proofs
