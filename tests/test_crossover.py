import unittest

import numpy as np

import GeneticAlgorithm as ga


class CrossoverTests(unittest.TestCase):
    def setUp(self):
        self.original_pc = ga.pc
        ga.pc = 1.0

    def tearDown(self):
        ga.pc = self.original_pc

    def test_pairs_all_selected_parents(self):
        population = np.arange(15, dtype=float).reshape(5, 3)
        children = ga.crossover(population)

        self.assertEqual(children.shape, (4, 3))

    def test_no_selected_parents_returns_empty_matrix(self):
        ga.pc = 0.0
        population = np.arange(15, dtype=float).reshape(5, 3)

        children = ga.crossover(population)

        self.assertEqual(children.shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
