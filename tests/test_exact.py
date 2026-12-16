import unittest

import sympy as sp

from axiom.exact import certify_injectivity, check_certificate, evaluate
from axiom.ir import LinearOperator, Space, identity, inv, zero


class ExactTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = Space("X"), Space("Y")
        self.a = LinearOperator("A", self.x, self.x)

    def test_exact_evaluation_and_shapes(self):
        A = sp.Matrix([[2, 1], [1, 1]])
        self.assertEqual(evaluate(self.a, {"A": A}, {"X": 2}), A)
        self.assertEqual(evaluate(inv(self.a), {"A": A}, {"X": 2}), A.inv())
        self.assertEqual(evaluate(identity(self.x), {}, {"X": 2}), sp.eye(2))
        self.assertEqual(
            evaluate(zero(self.x, self.y), {}, {"X": 3, "Y": 2}), sp.zeros(2, 3)
        )

    def test_reject_float_and_singular_inverse(self):
        with self.assertRaises(TypeError):
            evaluate(self.a, {"A": sp.Matrix([[1.0, 0], [0, 1]])}, {"X": 2})
        with self.assertRaises(ValueError):
            evaluate(inv(self.a), {"A": sp.zeros(2)}, {"X": 2})

    def test_injectivity_certificates(self):
        for A, expected in [
            (sp.Matrix([[1, 0], [0, 1], [1, 1]]), "left_inverse"),
            (sp.Matrix([[1, 2], [2, 4]]), "nullvector"),
        ]:
            cert = certify_injectivity(A)
            self.assertEqual(cert["kind"], expected)
            self.assertTrue(check_certificate(A, cert))
            self.assertFalse(check_certificate(A, {"kind": "garbage"}))

    def test_bad_left_inverse(self):
        a = sp.Matrix([[0, 0], [1, 1], [1, 0]])
        cert = certify_injectivity(a)
        self.assertTrue(check_certificate(a, cert))
        cert["left_inverse"][0, 0] += 1  # A zero row cannot change LA
        self.assertTrue(check_certificate(a, cert))
        cert["left_inverse"][0, 1] += 1
        self.assertFalse(check_certificate(a, cert))

    def test_polarization(self):
        p = sp.Matrix([[1, 1, 0], [1, -1, 0], [1, 0, 1]])
        repeated = p.copy()
        repeated[2, :] = p[0, :]
        for pointing, w, kind in [
            (repeated, sp.eye(3), "nullvector"),
            (p, sp.eye(3), "left_inverse"),
            (p, sp.diag(1, 1, 0), "nullvector"),
        ]:
            a = pointing.T * w * pointing
            cert = certify_injectivity(a)
            self.assertEqual(cert["kind"], kind)
            self.assertTrue(check_certificate(a, cert))
            if kind == "nullvector":
                self.assertEqual(cert["vector"], sp.Matrix([0, 0, 1]))
