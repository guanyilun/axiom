"""Capture a mathematical computation before choosing any postcondition."""

from dataclasses import dataclass, replace

from .contracts import Contract, contract, equal, predicates
from .core import Entry, Operator, sort_of, substitute
from .core.operators import _partial_operations
from .recording import component_calls as _calls


def _trace(fn, inputs, requires, ensures, forall=()):
    partial = []
    active = set()

    def invoke(child, args):
        # Inline the implementation. A callee's preconditions are obligations,
        # and its declared postconditions cannot be assumed here.
        if child in active:
            raise ValueError("recursive capture requires induction")
        active.add(child)
        try:
            spec = child.__axiom__
            if spec.requires is not None:
                partial.extend(predicates(spec.requires(*args)))
            return spec.fn(*args)
        finally:
            active.remove(child)

    calls = _calls.set(invoke)
    token = _partial_operations.set(partial)
    try:
        c = contract(fn, *inputs, requires=requires, ensures=ensures, forall=forall)
    finally:
        _partial_operations.reset(token)
        _calls.reset(calls)
    if partial:
        # Validate even operations discarded by Python against the input scope.
        contract(lambda *args: args[0], *c.inputs, ensures=lambda *args: tuple(partial))
        c = replace(c, defined=tuple(dict.fromkeys((*partial, *c.defined))))
    return c


@dataclass(frozen=True)
class Program:
    inputs: tuple
    expression: object
    assumptions: tuple
    definedness: tuple

    def property(self, ensures, *, requires=None, forall=()):
        """Bind an independent property without calling the original function."""

        def pre(*args):
            extra = predicates(requires(*args)) if requires is not None else ()
            return tuple(dict.fromkeys((*self.assumptions, *extra)))

        query = _trace(
            lambda *args: self.expression,
            self.inputs,
            pre if self.assumptions or requires is not None else None,
            ensures,
            forall,
        )
        return replace(
            query, defined=tuple(dict.fromkeys((*self.definedness, *query.defined)))
        )

    def __call__(self, *args):
        """Compose symbolically, preserving the callee's domain obligations."""
        mapping = dict(zip(self.inputs, args, strict=True))
        if any(sort_of(x) != sort_of(y) for x, y in mapping.items()):
            raise TypeError("captured argument changes sort or shape")
        pending = _partial_operations.get()
        if pending is None and (self.assumptions or self.definedness):
            raise ValueError(
                "compose partial programs inside capture or Program.property"
            )
        if pending is not None:
            pending.extend(
                substitute(p, mapping) for p in (*self.assumptions, *self.definedness)
            )
        return substitute(self.expression, mapping)

    def _contract(self):
        return Contract(
            self.inputs, self.expression, self.assumptions, self.definedness, ()
        )

    def evaluate(self, bindings, dimensions=None):
        c = self._contract()
        status = c.check(bindings, dimensions)
        if status != "CHECKED":
            raise ValueError(status)
        return c.value(self.expression, bindings, dimensions)

    def to_lean(self):
        from .lean import _declaration

        imports, declaration, _ = _declaration(
            self._contract(), "program", definition=True
        )
        return f"{imports}\n\n{declaration}"

    def to_jax(self, *, dtype=None):
        """Return a JIT kernel. Domain conditions remain caller obligations."""
        if not isinstance(self.expression, (Operator, Entry)) or not all(
            isinstance(x, Operator) for x in self.inputs
        ):
            raise TypeError("JAX lowering requires operator inputs")
        import jax

        from .backends.jax_program import operator_executor, precision

        return jax.jit(
            operator_executor(self.inputs, self.expression, precision(dtype))
        )


def capture(fn, *inputs, requires=None):
    """Trace a pure function over symbolic integer or operator variables once."""
    if hasattr(fn, "__axiom_impl__"):
        raise TypeError(
            "capture a symbolic function, not a source-backed implementation"
        )
    if hasattr(fn, "__axiom__"):
        spec = fn.__axiom__
        fn = spec.fn
        if spec.requires is not None:
            extra = requires

            def requires(*args):
                guard = predicates(spec.requires(*args))
                return guard if extra is None else (*guard, *predicates(extra(*args)))

    c = _trace(fn, inputs, requires, lambda *xs: equal(xs[-1], xs[-1]))
    return Program(c.inputs, c.output, c.requires, c.defined)
