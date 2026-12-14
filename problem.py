"""Задача: выбрать подмножество признаков для классификатора k-NN (собственная реализация).
Цели (обе минимизируются): f1 = ошибка на валидации (1 - accuracy), f2 = число признаков."""
import numpy as np


def knn_error(Xtr, ytr, Xte, yte, k):
    d = (Xte ** 2).sum(1)[:, None] + (Xtr ** 2).sum(1)[None, :] - 2 * Xte @ Xtr.T
    idx = np.argpartition(d, k - 1, axis=1)[:, :k]
    pred = (ytr[idx].mean(axis=1) > 0.5).astype(int)
    return float((pred != yte).mean())


class FeatureSelectionProblem:
    def __init__(self, ds, k=5):
        self.ds = ds
        self.k = k
        self.n_features = ds.Xtr.shape[1]
        self.evals = 0  # счётчик вызовов фитнес-функции

    def evaluate(self, mask):
        self.evals += 1
        if not mask.any():
            return 1.0, 0
        d = self.ds
        err = knn_error(d.Xtr[:, mask], d.ytr, d.Xva[:, mask], d.yva, self.k)
        return err, int(mask.sum())

    def evaluate_many(self, pop):
        return np.array([self.evaluate(m) for m in pop], dtype=float)

    def test_error(self, mask):
        """Ошибка на отложенной тестовой выборке (в оптимизации не участвует)."""
        d = self.ds
        return knn_error(d.Xtr[:, mask], d.ytr, d.Xte[:, mask], d.yte, self.k)