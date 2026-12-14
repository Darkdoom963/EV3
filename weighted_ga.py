"""Базовый подход для сравнения: ГА со взвешенной суммой критериев."""
import numpy as np
from operators import random_population, uniform_crossover, bit_flip, repair


def weighted_ga(problem, w, pop_size, budget, p_cx, p_mut, rng):
    n = problem.n_features

    def fit(f):  # f = (ошибка, число признаков)
        return w * f[0] + (1 - w) * f[1] / n

    pop = random_population(pop_size, n, rng)
    F = problem.evaluate_many(pop)
    fv = np.array([fit(f) for f in F])
    evals = pop_size
    while evals + pop_size - 1 <= budget:
        elite = int(np.argmin(fv))
        kids = []
        while len(kids) < pop_size - 1:
            ps = []
            for _ in range(2):  # турнир размера 3
                cand = rng.integers(pop_size, size=3)
                ps.append(pop[cand[np.argmin(fv[cand])]])
            if rng.random() < p_cx:
                c1, c2 = uniform_crossover(ps[0], ps[1], rng)
            else:
                c1, c2 = ps[0].copy(), ps[1].copy()
            for c in (c1, c2):
                kids.append(repair(bit_flip(c, p_mut, rng), rng))
        kids = np.array(kids[:pop_size - 1])
        Fk = problem.evaluate_many(kids)
        evals += len(kids)
        pop = np.vstack([pop[elite][None, :], kids])  # элитизм
        F = np.vstack([F[elite][None, :], Fk])
        fv = np.array([fit(f) for f in F])
    b = int(np.argmin(fv))
    return pop[b], F[b]