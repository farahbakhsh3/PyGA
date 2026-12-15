# PyGA

A compact educational implementation of a real-valued Genetic Algorithm (GA) in Python, using NumPy arrays to represent populations.

## Overview

The implementation minimizes the sum of squares:

`fitness(x) = sum(x[i] ** 2)`

Each individual is a vector of `maxGen` floating-point values. The default search interval is `[-10, 10]`.

The script runs the following evolutionary cycle:

1. Initialize a random population.
2. Select parents probabilistically using the crossover rate.
3. Shuffle selected parents and apply one-point crossover in pairs.
4. Mutate selected offspring by replacing one randomly selected gene.
5. Combine parents, offspring, and mutants; rank them by fitness; retain the best `popSize` individuals.

## Requirements

- Python 3
- NumPy

Install NumPy:

```bash
python -m pip install numpy
```

## Run

From the repository root:

```bash
python GeneticAlgorithm.py
```

The program prints the best fitness at each generation and the final best individual.

## Configuration

The parameters are defined near the top of `GeneticAlgorithm.py`:

| Parameter | Default | Meaning |
|---|---:|---|
| `popSize` | 500 | Number of individuals retained in each generation |
| `maxGeneration` | 1500 | Number of evolutionary iterations |
| `pc` | 0.95 | Probability that an individual is selected as a crossover parent |
| `pm` | 0.15 | Probability that an offspring is selected for mutation |
| `maxGen` | 15 | Number of genes in each individual |
| `minX` | -10 | Lower bound used during initialization and mutation |
| `maxX` | 10 | Upper bound used during initialization and mutation |

These are module-level constants. Edit them in the script before running it to change the experiment.

## Main functions

- `initPopulation(popSize, maxGen)`: creates a NumPy population with uniformly initialized genes.
- `crossover(population)`: selects parents and produces offspring using one-point crossover.
- `mutation(childs)`: creates mutated copies of selected offspring.
- `selection(population, childs, mutants)`: ranks candidates by fitness and retains the configured population size.
- `fitness(pop)`: calculates the sum-of-squares objective.

## Project structure

- `GeneticAlgorithm.py`: contains configuration, GA operators, the objective function, and the executable example.
- `LICENSE`: GNU General Public License v3.

## Reproducibility and limitations

The implementation uses both Python's `random` module and NumPy's random functionality. It does not expose a seed parameter, so runs are stochastic and are not directly reproducible from the command line.

This is an educational example rather than a general-purpose GA library. It currently has no command-line argument parser, configurable objective function, automated test suite, or dependency lock file. The crossover implementation also assumes that enough parents are selected to form complete pairs.

## License

This project is distributed under the GNU GPL v3. See [LICENSE](LICENSE).
