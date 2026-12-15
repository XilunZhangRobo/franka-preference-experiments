import unittest

from visual_prefs.cartesian_program import execute


class CartesianProgramTest(unittest.TestCase):
    def setUp(self):
        self.moves = []
        self.pose = [0, 0, 25, 0, 0, 0, 70]

    def move(self, *args):
        self.moves.append(args)
        return list(args)

    def run_code(self, source, **kwargs):
        return execute(
            source,
            move=self.move,
            state=lambda: self.pose,
            surface=lambda camera, u, v: [12, 15, 6] if u == 100 else None,
            **kwargs,
        )

    def test_sensor_and_control(self):
        code = """
def approach(p, dz=8, grip=65):
    x, y, z = p[:3]
    return move(x, y, z+dz, *state()[3:6], grip)
for u in (99, 100):
    p = surface("metric", u, 80)
    if p is not None:
        print(approach(p))
        print(approach(p, -1, 0)[2])
"""
        result = self.run_code(code)
        self.assertEqual(result, {"moves": 2, "log": ["[12, 15, 14, 0, 0, 0, 65]", "5"]})
        self.assertEqual(self.moves[-1], (12, 15, 5, 0, 0, 0, 0))

    def test_budget_and_partial_execution(self):
        for invalid in ("no_such_name", "1/0", "move(*state())"):
            self.moves.clear()
            with self.assertRaises(ValueError):
                self.run_code("move(*state())\n" + invalid, max_moves=1)
            self.assertEqual(len(self.moves), 1)

    def test_invalid_or_unbounded(self):
        for text in (
            "import os",
            "open('file')",
            "state.__globals__",
            "while True: pass",
            "if False:\n import os",
            "def f(): return f()\nf()",
            "for i in range(1000000000000): pass",
            "'a'*1000000000000",
            "def f(x: dangerous()): pass",
            "float('nan')",
            "2**200000000",
            "round(3,-1000000000)",
            "for x in range(120):\n for y in range(120): pass",
            "x=[1]\nfor i in range(20): x=[x,x]",
            "surface('foo', 10, 10)",
            "move(0,0,0,0,0,0,True)",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.run_code(text)

    def test_sensor_budget(self):
        with self.assertRaises(ValueError):
            self.run_code("for i in range(100):\n for j in range(2): surface('metric',i,j)")
