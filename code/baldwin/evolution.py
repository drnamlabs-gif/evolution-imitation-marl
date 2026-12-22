# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Simple generational GA over flat genome vectors (truncation elitism +
tournament selection + Gaussian mutation). Deliberately minimal -- swap for
CMA-ES later if selection pressure needs tuning."""

import numpy as np


def initial_population(pop_size, num_params, rng, scale):
    return [rng.normal(scale=scale, size=num_params) for _ in range(pop_size)]


def tournament_select(population, fitnesses, k, rng):
    idxs = rng.choice(len(population), size=k, replace=False)
    best = idxs[np.argmax(fitnesses[idxs])]
    return population[best]


def mutate(genome, sigma, rng):
    return genome + rng.normal(scale=sigma, size=genome.shape)


def next_generation(population, fitnesses, cfg, rng):
    fitnesses = np.asarray(fitnesses)
    elite_idx = np.argsort(fitnesses)[-cfg.n_elite :]
    new_population = [population[i].copy() for i in elite_idx]

    while len(new_population) < cfg.pop_size:
        parent = tournament_select(population, fitnesses, cfg.tournament_k, rng)
        child = mutate(parent, cfg.mutation_sigma, rng)
        new_population.append(child)

    return new_population
