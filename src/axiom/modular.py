"""Modular verification of integer pipelines with shared read-only arguments."""

from dataclasses import dataclass, replace
from functools import wraps
from inspect import Parameter, signature

from .contracts import Contract, Int, Predicate, contract, integer, walk
from .core import Operator, substitute
from .frontends.loops import loop_hints
from .lean import Report, _proof_context, describe, run_lean, translate
from .lemmas import Using
from .libraries import LeanTheorem, environment
from .packages import combined, explain, statements
from .recording import component_calls as _calls


@dataclass(frozen=True)
class Component:
    name: str
    fn: object
    ensures: object
    requires: object = None
    external: bool = False
    proof: LeanTheorem | None = None
    lemmas: tuple = ()


@dataclass(frozen=True)
class Step:
    name: str
    proof: Report
    reused: bool
    dependencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class PipelineReport:
    steps: tuple[Step, ...]

    @property
    def status(self):
        if self.steps[-1].proof.status != "PROVED":
            return "UNKNOWN"
        if any(s.proof.status != "PROVED" for s in self.steps[:-1]):
            return "CONDITIONAL"
        return "PROVED"


def _signature(component, inputs, result):
    # Trace each specification once on independent variables. Use that same
    # relation for both the implementation theorem and every call site.
    spec = contract(
        lambda *xs: xs[-1],
        *inputs,
        result,
        requires=(lambda *xs: component.requires(*xs[:-1]))
        if component.requires is not None
        else None,
        ensures=lambda *xs: component.ensures(*xs[:-1]),
    )
    for p in spec.requires + spec.ensures:
        if any(
            not isinstance(x, (Int, Predicate)) and type(x) is not int for x in walk(p)
        ):
            raise TypeError("modular verification currently supports integers only")
    if any(result in walk(p) for p in spec.requires):
        raise ValueError("precondition cannot refer to the result")
    return spec


def _validate(value, scope):
    integer(value)
    for term in walk(value):
        if isinstance(term, Int) and not term.args and term not in scope:
            raise ValueError(f"undeclared input {term.name}")


def _implementation(inputs, result, spec, output):
    _validate(output, inputs)
    goals = tuple(substitute(p, {result: output}) for p in spec.ensures)
    return translate(
        Contract(inputs, output, spec.requires, (), goals), with_assumptions=True
    )


@dataclass(frozen=True)
class _Call:
    callee: object
    args: tuple
    output: Int


def verified(fn=None, *, requires=None, ensures=None, using=()):
    """Attach a contract. Calls behave normally outside a Session verification.

    With inputs annotated as for ``ax.spec``, ``ensures`` takes the inputs and the
    result, which can be a tuple of arrays, and returns one condition or several.

    ``using`` lists the packages whose lemmas may help to prove the contract.
    """
    lemmas = statements(using)

    def decorate(body):
        sig = signature(body)
        if not sig.parameters or any(
            p.kind not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
            for p in sig.parameters.values()
        ):
            raise TypeError("expected fixed positional parameters")

        @wraps(body)
        def wrapped(*args, **kwargs):
            calls = _calls.get()
            if calls is None:
                return body(*args, **kwargs)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            if callable(calls):
                return calls(wrapped, tuple(bound.arguments.values()))
            output = Int(f"$call{len(calls)}")
            calls.append(_Call(wrapped, tuple(bound.arguments.values()), output))
            return output

        wrapped.__axiom__ = Component(
            body.__name__, body, ensures, requires, lemmas=lemmas
        )
        return wrapped

    return decorate if fn is None else decorate(fn)


def primitive(*, ensures, requires=None, proof=None):
    """Declare an operator model with an assumed or theorem-backed law."""

    if proof is not None and not isinstance(proof, LeanTheorem):
        raise TypeError("use library.theorem(name) for proof")

    def decorate(model):
        wrapped = verified(model, requires=requires, ensures=ensures)
        wrapped.__axiom__ = replace(wrapped.__axiom__, external=True, proof=proof)
        return wrapped

    return decorate


def _composition(inputs, result, calls, target, output):
    names = {x: f"x{i}" for i, x in enumerate(inputs)}

    def emit(x):
        if type(x) is int:
            return f"({x} : Int)"
        if isinstance(x, Int) and not x.args:
            return names[x]
        op = x.op if isinstance(x, Predicate) else x.name
        if op not in {"+", "-", "%", "=", "≤", "<"} or len(x.args) != 2:
            raise TypeError("unsupported integer expression")
        return f"({emit(x.args[0])} {op} {emit(x.args[1])})"

    binders = " ".join(f"({name} : Int)" for name in names.values())
    parts = [f"{emit(p)} →" for p in target.requires]
    for i, (spec, args, actual_result) in enumerate(calls):
        for arg in args:
            _validate(arg, names)
        bindings = dict(zip(spec.inputs, (*args, actual_result), strict=True))
        # No fact about this call is available when establishing its domain.
        parts.extend(f"{emit(substitute(p, bindings))} ∧" for p in spec.requires)
        names[actual_result] = f"r{i}"
        parts.append(f"∀ r{i} : Int,")
        parts.extend(f"{emit(substitute(p, bindings))} →" for p in spec.ensures)
    _validate(output, names)
    parts.append(
        " ∧ ".join(emit(substitute(p, {result: output})) for p in target.ensures)
    )
    # Parenthesize the continuation so the next implication never captures
    # a preceding conjunction (and no later fact can justify an earlier call).
    goal = parts.pop()
    for part in reversed(parts):
        goal = f"{part} (\n    {goal})"
    source = f"""import Std

theorem pipeline {binders} :
    {goal} := by
  repeat' first | (intro) | apply And.intro
  all_goals omega
#print axioms pipeline
"""
    return source, tuple(emit(p) for p in target.requires)


class Session:
    """Keep successful Lean checks in memory for the life of this session."""

    def __init__(self, *, artifact_dir=None, using=()):
        self._lemmas = statements(using)
        self._context = None
        self._artifact_dir = artifact_dir
        self._proved = {}
        self._artifacts = None

    def close(self):
        """Release compiled Lean modules and clear successful checks."""
        if self._artifacts is not None:
            self._artifacts.close()
            self._artifacts = None
        self._proved.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _check(self, name, unit, dependencies=()):
        source, assumptions = unit
        reused = source in self._proved
        if not reused:
            proof = run_lean(source, "pipeline" if dependencies else "program")
            if proof.status == "PROVED":
                self._proved[source] = proof
        else:
            proof = self._proved[source]
        proof = replace(
            proof,
            reused=reused,
            assumptions=assumptions,
            scope="pipeline_contract" if dependencies else "component_contract",
        )
        return Step(name, proof, reused, dependencies)

    def _verify_operators(self, proofs):
        from .artifacts import Artifacts

        proofs = [
            replace(p, lemmas=combined((*p.lemmas, *self._lemmas))) for p in proofs
        ]
        bindings = [p.binding for p in proofs if p.binding is not None]
        libraries = [b.library for b in bindings]
        libraries += [s.proof.library for p in proofs for s in p.lemmas if s.proof]
        if libraries:
            env = environment(libraries, [b.name for b in bindings])
            # Re-elaborate against the current transitive imports on every call.
            artifacts = Artifacts(env)
            try:
                return replace(artifacts.verify(proofs), environment=env)
            finally:
                artifacts.close()
        if len(proofs) == 1:
            target, using = proofs[0].target, Using(proofs[0].lemmas)
            step = self._check(
                proofs[0].name, translate(target, using=using, with_assumptions=True)
            )
            report = replace(step.proof, reused=step.reused)
            return explain(describe(target, report, lemmas=using.lemmas), using)
        if self._artifacts is None:
            self._artifacts = Artifacts()
        return self._artifacts.verify(proofs)

    def verify(
        self,
        components,
        *inputs,
        requires=None,
        ensures=None,
        forall=(),
        against=None,
        invariant=None,
        decreases=None,
    ):
        context = _proof_context()
        if context is None or context != self._context:
            self.close()
            self._context = context

        from .claims import Theorem
        from .program import Program

        if forall and isinstance(components, (Program, Theorem)):
            raise TypeError("forall requires an operator contract")
        hints = loop_hints(invariant, decreases)
        if isinstance(components, Program):
            from .backends.programs import verify_program

            if inputs or ensures is not None:
                raise TypeError("Program verification takes only against and requires")
            return verify_program(
                components,
                against,
                requires,
                self._proved,
                self._artifact_dir,
                hints,
            )
        if against is not None:
            raise TypeError("Session.verify accepts against only for a Program")
        from .source_contracts import is_source_contract, source_contract

        arrays = is_source_contract(components, inputs)
        if hints and not hasattr(components, "__axiom_impl__") and not arrays:
            raise TypeError(
                "a hint for loops needs a program, @ax.implements or @ax.verified"
                " with annotated arrays"
            )

        if isinstance(components, Theorem):
            from .equivalence import verify_equivalence

            if requires is not None or ensures is not None:
                raise TypeError(
                    "supply the specification and predicates on the theorem"
                )
            return verify_equivalence(components, inputs, components.spec, self._proved)
        if getattr(getattr(components, "__axiom__", None), "external", False):
            raise TypeError("verify an operator pipeline that calls the primitive")
        if hasattr(components, "__axiom__") and any(
            isinstance(x, Operator) for x in inputs
        ):
            from .operator_calls import trace_graph

            proofs = trace_graph(components, inputs, requires, ensures, forall, _calls)
            return self._verify_operators(proofs)
        if hasattr(components, "__axiom_impl__"):
            from .equivalence import verify_equivalence

            if requires is not None or ensures is not None:
                raise TypeError("supply the contract on @ax.implements")
            return verify_equivalence(
                components,
                inputs,
                components.__axiom_impl__,
                self._proved,
                forall=forall,
                hints=hints,
                lemmas=self._lemmas,
            )
        if forall:
            raise TypeError("forall requires an operator contract in a session")
        if arrays:
            if inputs:
                raise TypeError("the annotations of the function give its inputs")
            if self._lemmas:
                raise TypeError("packages support claims about operators")
            component = components.__axiom__
            if requires is not None:
                component = replace(component, requires=requires)
            if ensures is not None:
                component = replace(component, ensures=ensures)
            return source_contract(component).verify(self._proved, hints)
        if hasattr(components, "__axiom__"):
            return self._nested(components, inputs, requires, ensures)
        if ensures is None:
            raise TypeError("supply the pipeline postcondition")
        components = tuple(components)
        if (
            not components
            or not inputs
            or not all(isinstance(x, Int) and not x.args for x in inputs)
        ):
            raise TypeError("expected components and named integer inputs")
        names = tuple(c.name for c in components)
        if len(set(names)) != len(names) or "pipeline" in names:
            raise ValueError("use distinct component names other than pipeline")
        if any(x.name.startswith("$") for x in inputs):
            raise ValueError("reserved input name")
        result = Int("$result")
        target = _signature(
            Component("pipeline", None, ensures, requires), inputs, result
        )
        specs = [_signature(c, inputs, result) for c in components]
        steps = []
        calls = []
        current = inputs[0]
        for c, spec in zip(components, specs, strict=True):
            out = Int(f"$call{len(calls)}")
            calls.append((spec, (current, *inputs[1:]), out))
            current = out
            source = (
                None
                if c.fn is None
                else _implementation(inputs, result, spec, c.fn(*inputs))
            )
            if source is None:
                steps.append(
                    Step(
                        c.name,
                        Report("ASSUMED", "", "No implementation supplied"),
                        False,
                    )
                )
            else:
                steps.append(self._check(c.name, source))
        steps.append(
            self._check(
                "pipeline", _composition(inputs, result, calls, target, current), names
            )
        )
        return PipelineReport(tuple(steps))

    def _nested(self, root, inputs, requires, ensures):
        """Retrace the reachable graph. Cache only independently checked theorems."""
        steps, specs, active = [], {}, set()
        labels = {}
        result = Int("$result")

        def visit(fn):
            if fn in active:
                raise ValueError("recursive @verified calls need an induction proof")
            if fn in specs:
                return specs[fn]
            active.add(fn)
            component = fn.__axiom__
            if component.external:
                raise TypeError("external primitives require an operator pipeline")
            params = tuple(signature(component.fn).parameters)
            args = tuple(Int(p) for p in params)
            if fn is root:
                args = inputs or args
                if len(args) != len(params) or not all(
                    isinstance(x, Int) and not x.args and not x.name.startswith("$")
                    for x in args
                ):
                    raise TypeError("expected one named integer per parameter")
                if requires is not None:
                    component = replace(component, requires=requires)
                if ensures is not None:
                    component = replace(component, ensures=ensures)
            if component.ensures is None:
                raise ValueError(f"{component.name} needs a postcondition")
            spec = _signature(component, args, result)
            calls = []
            token = _calls.set(calls)
            try:
                output = component.fn(*args)
            finally:
                _calls.reset(token)
            resolved = [(visit(c.callee), c.args, c.output) for c in calls]
            dependencies = tuple(dict.fromkeys(labels[c.callee] for c in calls))
            source = (
                _composition(args, result, resolved, spec, output)
                if calls
                else _implementation(args, result, spec, output)
            )
            label = component.name
            if label in labels.values():
                label = f"{label}#{len(labels) + 1}"
            labels[fn] = label
            steps.append(self._check(label, source, dependencies))
            active.remove(fn)
            specs[fn] = spec
            return spec

        visit(root)
        return PipelineReport(tuple(steps))
