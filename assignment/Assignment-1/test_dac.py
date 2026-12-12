import random, unittest
from dac import *

class T(unittest.TestCase):
    def test_bits(self):
        for v in range(8):
            self.assertEqual(can(v, READ), bool(v & 4))
            self.assertEqual(can(v, WRITE), bool(v & 2))
            self.assertEqual(can(v, DELEGATE), bool(v & 1))
        self.assertTrue(has_bit(3, 2))  # example from the assignment

    def test_describe(self):
        self.assertEqual(describe(0), "Deny"); self.assertEqual(describe(7), "Full Access")
        self.assertEqual(describe(5), "Read, Delegate Rights")

    def test_matrix(self):
        u = make_users(6); m = make_matrix(u, 5, random.Random(1))
        self.assertEqual(len(u), len(set(u))); self.assertEqual(len(m), 6)
        self.assertTrue(all(c == 7 for c in m[0]))
        self.assertTrue(all(0 <= c <= 7 for r in m for c in r))

    def test_grant(self):
        u = ["admin", "A", "B"]
        m = [[7], [5], [0]]  # A: read+delegate
        self.assertTrue(grant(u, m, "A", 0, READ, "B")[0]); self.assertEqual(m[2][0], 4)
        self.assertFalse(grant(u, m, "A", 0, WRITE, "B")[0])   # A has no write
        self.assertFalse(grant(u, m, "B", 0, READ, "A")[0])    # B has no delegate
        self.assertFalse(grant(u, m, "A", 0, READ, "nobody")[0])
        self.assertFalse(grant(u, m, "A", 0, READ, "admin")[0])
        self.assertEqual(m[0][0], 7)

if __name__ == "__main__":
    unittest.main()
