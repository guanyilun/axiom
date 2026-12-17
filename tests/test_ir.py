import unittest

from axiom.ir import LinearOperator, Space, identity, inv, solve, trace, zero


class IRTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = Space("X"), Space("Y")
        self.a = LinearOperator("A", self.x, self.x)
        self.b = LinearOperator("B", self.y, self.x)

    def test_composition_and_solve(self):
        self.assertEqual(solve(self.a, self.b).op, "solve")
        self.assertEqual(solve(self.a, self.b).args, (self.a, self.b))
        self.assertEqual(solve(self.a, self.b).domain, self.y)

    def test_type_errors(self):
        with self.assertRaises(TypeError):
            self.b @ self.a
        with self.assertRaises(TypeError):
            inv(self.b)
        with self.assertRaises(TypeError):
            self.a + self.b

    def test_transpose_and_basic_nodes(self):
        self.assertEqual(self.b.T.domain, self.x)
        self.assertEqual(self.b.T.codomain, self.y)
        self.assertEqual(identity(self.x).op, "id")
        self.assertEqual(zero(self.y, self.x).op, "zero")

    def test_hash_obligations(self):
        e = inv(self.a) @ self.b
        self.assertEqual(len({e, e}), 1)
        self.assertEqual(e.obligations(), (self.a,))

    def test_trace_and_symbolic_bool(self):
        self.assertEqual(trace(lambda a, b: a @ b, self.a, self.b).op, "mul")
        with self.assertRaises(TypeError):
            trace(lambda a: bool(a), self.a)


if __name__ == "__main__":
    unittest.main()
