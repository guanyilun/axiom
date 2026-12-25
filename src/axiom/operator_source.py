"""Lower source-backed operator equivalence into ordinary predicate contracts."""

import ast
import operator

from . import contracts
from .core import operators as ir


def compile_operators(fn, ref, inputs, forall, *, with_reference=False):
    from .equivalence import _lower, _program

    forall = tuple(forall)
    if forall and getattr(fn, "__axiom_ensures__", None) is None:
        raise TypeError("competitors require a postcondition")
    if not all(isinstance(x, ir.Operator) for x in (*inputs, *forall)):
        raise TypeError("use symbolic operators for all arguments")
    operations = {
        ast.MatMult: operator.matmul,
        ast.Add: operator.add,
        ast.Sub: operator.sub,
    }
    primitives = (
        ir.diagonal,
        ir.inv,
        ir.solve,
        ir.scalar,
        ir.columns,
        contracts.equal,
        contracts.invertible,
        contracts.injective,
        contracts.positive_definite,
        contracts.positive_semidefinite,
        contracts.positive_entries,
    )
    names = frozenset(primitive.__name__ for primitive in primitives)
    obligations = {}

    def binary(op, left, right):
        if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            if not isinstance(left, ir.Entry) or not isinstance(right, ir.Entry):
                raise TypeError("ordered comparisons require scalar projections")
            return {
                ast.Lt: operator.lt,
                ast.LtE: operator.le,
                ast.Gt: operator.gt,
                ast.GtE: operator.ge,
            }[type(op)](left, right)
        if type(op) is ast.Mult and isinstance(left, ir.Entry | ir.Operator):
            return left * right
        if type(op) not in operations or not all(
            isinstance(x, ir.Operator) for x in (left, right)
        ):
            raise TypeError("expected an operator sum, difference or product")
        return operations[type(op)](left, right)

    def lower(target, args, trail=()):
        if target in trail:
            raise ValueError("recursive specifications require induction")
        if getattr(target, "__axiom_spec__", False):
            labels, _ = _program(target)
            if any(k in target.__annotations__ for k in labels):
                raise ValueError(
                    "explicit operators cannot override a declared specification"
                )

        def call(child, actual):
            if child in primitives:
                if child is ir.columns and not all(
                    isinstance(x, ir.Operator) for x in actual
                ):
                    raise TypeError("columns expects operator expressions")
                value = child(*actual)
                if child in (ir.inv, ir.solve):
                    obligations[contracts.invertible(actual[0])] = None
                return value
            if getattr(child, "__axiom_spec__", False):
                return lower(child, actual, (*trail, target))
            raise ValueError(
                "operator source calls require a specification or primitive"
            )

        return _lower(target, args, call, (), {}, arithmetic=binary, operators=names)

    def require(*args):
        from .equivalence import _guard_args

        return lower(fn.__axiom_requires__, _guard_args(fn.__axiom_requires__, args))

    expected = None

    def ensure(*args):
        nonlocal expected
        expected = lower(ref, inputs)
        goals = [contracts.equal(expected, args[len(inputs)])]
        if getattr(fn, "__axiom_ensures__", None) is not None:
            goals.extend(contracts.predicates(lower(fn.__axiom_ensures__, args)))
        return (*obligations, *goals)

    result = contracts.contract(
        lambda *args: lower(fn, args),
        *inputs,
        requires=require
        if getattr(fn, "__axiom_requires__", None) is not None
        else None,
        ensures=ensure,
        forall=forall,
    )
    return (result, expected) if with_reference else result
