"""Генетические операторы для бинарной маски признаков."""
import numpy as np


def repair(mask, rng):
    """Ремонт: маска без единого признака недопустима -> включаем случайный признак."""
    if not mask.any():
        mask[rng.integers(len(mask))] = True
    return mask


def random_population(size, n, rng):
    probs = rng.uniform(0.1, 0.5, size=(size, 1))  # разная плотность единиц -> разнообразие
    pop = rng.random((size, n)) < probs
    return np.array([repair(m, rng) for m in pop])


def uniform_crossover(a, b, rng):
    sel = rng.random(len(a)) < 0.5
    return np.where(sel, a, b), np.where(sel, b, a)


def bit_flip(mask, p, rng):
    return np.logical_xor(mask, rng.random(len(mask)) < p)