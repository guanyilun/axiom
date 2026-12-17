"""Does a second fit preserve orthogonality to the first template?"""

import axiom as ax
from examples.template_removal import DIMS, FIXED, seq


def residual_property(context):
    inputs = {
        term["name"]: term["id"] for term in context["terms"] if term["op"] == "var"
    }
    left = {"op": "transpose", "args": [inputs["u"]]}
    weights = {"op": "diagonal", "args": [inputs["w"]]}
    row = {"op": "matmul", "args": [left, weights]}
    residual = {"op": "matmul", "args": [row, context["output"]]}
    return {
        "orthogonal_to_first": {
            "op": "equal",
            "args": [residual, {"op": "zero_like", "args": [residual]}],
        }
    }


query = ax.conjectures(seq, residual_property)["orthogonal_to_first"]

if __name__ == "__main__":
    history = ax.refine(query, dimensions=DIMS, fixed=FIXED, values=(1, 0), limit=8)
    for step in history:
        print("Output orthogonal to first template", step.status)
        if step.status == "REFUTED":
            env = step.report.counterexample
            print("  Mask", env["w"].T)
            print(
                "  Weighted inner product",
                query.value(query.ensures[0].args[0], env, DIMS)[0],
            )
        for guard in step.conditions:
            print(" ", guard.op, *guard.args)
    if history[-1].status != "PROVED":
        raise RuntimeError(history[-1].report.diagnostics)
