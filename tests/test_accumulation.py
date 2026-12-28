import unittest


def group_size(step, grad_accum, loader_length):
    group_start = (step // grad_accum) * grad_accum
    return min(grad_accum, loader_length - group_start)


class AccumulationTests(unittest.TestCase):
    def test_tail_uses_actual_group_size(self):
        sizes = [group_size(step, 4, 11) for step in range(11)]
        self.assertEqual(sizes, [4] * 4 + [4] * 4 + [3] * 3)
        self.assertEqual(sum(1 / size for size in sizes[-3:]), 1.0)


if __name__ == "__main__":
    unittest.main()
