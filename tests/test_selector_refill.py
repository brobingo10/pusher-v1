"""No physical outcomes can enter the rule for reinvesting spare sites."""
import unittest
from itertools import product

from pusher_selector.refill import allocation


class RefillTests(unittest.TestCase):
    def test_both_limits_and_maximal_count(self):
        for sizes in product((1, 2, 3, 4, 6, 8, 12, 24, 48), repeat=4):
            slots = allocation(sizes)
            n = sizes[0]
            chosen = [sizes[k] if key == "portfolio" else n for key, k in slots]
            self.assertIn(len(slots), (4, 5, 6))
            self.assertLessEqual(sum(chosen), 4*n)
            self.assertLessEqual(sum(k*k for k in chosen), 4*n*n)
            if slots[0][0] == "deterministic":
                self.assertTrue(sum(sizes) > 4*n or sum(k*k for k in sizes) > 4*n*n)
                self.assertEqual(slots, [("deterministic", i) for i in range(4)])
            else:
                self.assertEqual(slots[:4], [("portfolio", i) for i in range(4)])
                self.assertTrue(sum(chosen) + n > 4*n or sum(k*k for k in chosen) + n*n > 4*n*n)
                self.assertEqual(slots[4:], [("deterministic", i+1) for i in range(len(slots)-4)])

    def test_unusable_sizes(self):
        for sizes in ([1, 1], [True, 1, 1, 1], [12, 20, -1, 3], [3., 1, 1, 1]):
            with self.assertRaises(ValueError):
                allocation(sizes)


if __name__ == "__main__":
    unittest.main()
