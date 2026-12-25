"""Session-local Lean modules for independently checked operator proofs."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .lean import Report, _declaration, _lean_project, matrix_library, run_lean
from .lemmas import Using
from .modular import Step
from .packages import combined, explain


class Artifacts:
    def __init__(self, env=None):
        self.env = env
        self.temp = TemporaryDirectory(prefix="axiom-lean-")
        self.folder = Path(self.temp.name)
        self.proved = {}

    def close(self):
        self.temp.cleanup()

    def compile(self, body, imports=(), *, library=False):
        prelude = "".join(f"import {m}\n" for m in dict.fromkeys(imports))
        project = self.env.project if self.env else _lean_project()
        key = f"{project}\n{prelude}{body}"
        module = "Ax" + sha256(key.encode()).hexdigest()
        if module in self.proved and (self.folder / f"{module}.olean").is_file():
            return module, replace(self.proved[module], reused=True)
        if library:
            theorem = "AxiomProof.congruence"
            source = body
        else:
            theorem = module + ".checked"
            source = (
                prelude
                + "open Matrix\n"
                + body.replace("theorem checked ", f"theorem {theorem} ", 1)
            )
        source += f"\n#print axioms {theorem}\n"
        report = run_lean(
            source, theorem, folder=self.folder, module=module, project=project
        )
        if report.status == "PROVED":
            self.proved[module] = report
        return module, report

    def verify(self, proofs):
        steps, modules, dimensions, declarations, dependencies = [], [], [], [], []
        library = (self.env.prelude if self.env else "") + matrix_library()
        base, report = self.compile(library, library=True)
        if report.status != "PROVED":
            return report

        everything = Using(combined(s for p in proofs for s in p.lemmas))
        for i, proof in enumerate(proofs):
            root = i == len(proofs) - 1
            # Modules are linked, so their lemmas need different names.
            using = Using(proof.lemmas, f"lemma{i}_", everything.used)
            if proof.external:
                modules.append(None)
                dimensions.append(())
                assumption = Report("ASSUMED", "", "External operator contract")
                steps.append(Step(proof.name, assumption, False))
                dependencies.append((proof.name, "ASSUMED"))
                continue
            label = "program" if root else f"helper{i}"
            composition = None
            imports = [base]
            if proof.calls:
                _, abstract, composition = _declaration(
                    proof.abstract,
                    "checked",
                    proof.calls,
                    dimensions,
                    proofs,
                    abstract=True,
                    using=using,
                )
                everything.limited |= using.limited
                abstract_name = f"composeProof{i}"
                declarations.append(
                    abstract.replace("theorem checked ", f"theorem {abstract_name} ", 1)
                )
                module, report = self.compile(abstract, [base])
                steps.append(Step(proof.name + ".composition", report, report.reused))
                if report.status != "PROVED":
                    break
                imports.append(module)
            _, body, dims = _declaration(
                proof.target,
                "checked",
                proof.calls,
                dimensions,
                proofs,
                composition=composition,
                laws=proof.laws,
                binding=proof.binding,
                using=using,
            )
            everything.limited |= using.limited
            dimensions.append(dims)
            display = body.replace("theorem checked ", f"theorem {label} ", 1)
            if proof.calls:
                display = display.replace(
                    "exact composeProof ", f"exact {abstract_name} "
                )
                body = body.replace("exact composeProof ", f"exact {module}.checked ")
            declarations.append(display)
            for call in proof.calls:
                child = modules[call.index]
                if child is None:
                    continue
                imports.append(child)
                body = body.replace(f":= helper{call.index} ", f":= {child}.checked ")
            module, report = self.compile(body, imports)
            modules.append(module)
            names = tuple(dict.fromkeys(proofs[c.index].name for c in proof.calls))
            if proof.laws and report.status == "PROVED":
                report = replace(report, status="CONDITIONAL", external_laws=proof.laws)
            steps.append(Step(proof.name, report, report.reused, names))
            if not root:
                dependencies.append((proof.name, report.status))
            if report.status not in ("PROVED", "CONDITIONAL"):
                break
        if report.status in ("PROVED", "CONDITIONAL"):
            source = (
                library + "\n\n" + "\n".join(declarations) + "#print axioms program\n"
            )
        else:
            source = report.source
        report = replace(
            report,
            source=source,
            scope="operator_composition",
            composition_checked=report.status in ("PROVED", "CONDITIONAL"),
            steps=tuple(steps),
            dependencies=tuple(dependencies),
            external_laws=proofs[-1].laws,
        )
        return explain(report, everything)
