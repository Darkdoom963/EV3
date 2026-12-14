"""Метрики качества фронта Парето."""
import numpy as np


def hypervolume(F, n_features):
    """Гиперобъём для 2 критериев (минимизация). Нормировка: (ошибка, n_признаков/n), точка отсчёта (1, 1)."""
    P = np.asarray(F, dtype=float) / np.array([1.0, n_features])
    P = P[(P < 1.0).all(axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 0])]
    hv, best_y = 0.0, 1.0
    for x, y in P:
        if y < best_y:
            hv += (1.0 - x) * (best_y - y)
            best_y = y
    return hv