"""Собственная реализация NSGA-II: недоминируемая сортировка + расстояние до скопления."""
import numpy as np
from operators import random_population, uniform_crossover, bit_flip, repair
from metrics import hypervolume


def non_dominated_sort(F):
    """Возвращает список фронтов (списки индексов). Минимизация всех критериев."""
    dom = (F[:, None, :] <= F[None, :, :]).all(2) & (F[:, None, :] < F[None, :, :]).any(2)
    count = dom.sum(0).astype(int)  # сколько особей доминируют над j
    assigned = np.zeros(len(F), bool)
    fronts = []
    while not assigned.all():
        cur = np.where((count == 0) & ~assigned)[0]
        fronts.append(cur.tolist())
        assigned[cur] = True
        count -= dom[cur].sum(0)
    return fronts


def crowding_distance(F):
    k, m = F.shape
    d = np.zeros(k)
    if k <= 2:
        d[:] = np.inf
        return d
    for j in range(m):
        order = np.argsort(F[:, j])
        d[order[0]] = d[order[-1]] = np.inf
        span = F[order[-1], j] - F[order[0], j]
        if span == 0:
            continue
        d[order[1:-1]] += (F[order[2:], j] - F[order[:-2], j]) / span
    return d


def rank_and_crowd(F):
    rank = np.zeros(len(F), int)
    crowd = np.zeros(len(F))
    for r, fr in enumerate(non_dominated_sort(F)):
        rank[fr] = r
        crowd[fr] = crowding_distance(F[fr])
    return rank, crowd


def _tournament(rank, crowd, rng):
    i, j = rng.integers(len(rank), size=2)
    if rank[i] != rank[j]:
        return i if rank[i] < rank[j] else j
    return i if crowd[i] >= crowd[j] else j


def _offspring(pop, rank, crowd, p_cx, p_mut, rng):
    children = []
    while len(children) < len(pop):
        a = pop[_tournament(rank, crowd, rng)]
        b = pop[_tournament(rank, crowd, rng)]
        if rng.random() < p_cx:
            c1, c2 = uniform_crossover(a, b, rng)
        else:
            c1, c2 = a.copy(), b.copy()
        for c in (c1, c2):
            children.append(repair(bit_flip(c, p_mut, rng), rng))
    return np.array(children[:len(pop)])


def first_front(pop, F):
    """Недоминируемые решения без дубликатов по значениям критериев."""
    idx, seen = [], set()
    for i in non_dominated_sort(F)[0]:
        key = tuple(F[i])
        if key not in seen:
            seen.add(key)
            idx.append(i)
    return pop[idx], F[idx]


def nsga2(problem, pop_size, generations, p_cx, p_mut, rng):
    n = problem.n_features
    pop = random_population(pop_size, n, rng)
    F = problem.evaluate_many(pop)
    history = [hypervolume(first_front(pop, F)[1], n)]
    for _ in range(generations):
        rank, crowd = rank_and_crowd(F)
        kids = _offspring(pop, rank, crowd, p_cx, p_mut, rng)
        Fk = problem.evaluate_many(kids)
        allP, allF = np.vstack([pop, kids]), np.vstack([F, Fk])
        chosen = []
        for fr in non_dominated_sort(allF):
            if len(chosen) + len(fr) <= pop_size:
                chosen += fr
            else:
                cd = crowding_distance(allF[fr])
                order = np.argsort(-cd)
                chosen += [fr[i] for i in order[:pop_size - len(chosen)]]
                break
        pop, F = allP[chosen], allF[chosen]
        history.append(hypervolume(first_front(pop, F)[1], n))
    fm, ff = first_front(pop, F)
    return {"masks": fm, "F": ff, "history": history}