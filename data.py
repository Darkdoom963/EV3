"""Синтетический набор данных для задачи отбора признаков (seed зафиксирован)."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Dataset:
    Xtr: np.ndarray
    ytr: np.ndarray
    Xva: np.ndarray
    yva: np.ndarray
    Xte: np.ndarray
    yte: np.ndarray
    kind: np.ndarray  # 0 - информативный, 1 - избыточный, 2 - шумовой признак


def make_dataset(seed=2026, n_samples=600, n_inf=5, n_red=5, n_noise=20):
    """5 информативных + 5 избыточных (линейные комбинации) + 20 шумовых признаков."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n_samples)
    shift = rng.uniform(1.0, 1.6, n_inf) * rng.choice([-1, 1], n_inf)
    X_inf = rng.normal(size=(n_samples, n_inf)) + np.outer(y - 0.5, shift)
    X_red = X_inf @ rng.normal(size=(n_inf, n_red)) + 0.3 * rng.normal(size=(n_samples, n_red))
    X_noise = rng.normal(size=(n_samples, n_noise))
    X = np.hstack([X_inf, X_red, X_noise])
    kind = np.array([0] * n_inf + [1] * n_red + [2] * n_noise)

    perm = rng.permutation(X.shape[1])  # перемешиваем столбцы
    X, kind = X[:, perm], kind[perm]

    idx = rng.permutation(n_samples)
    n_tr, n_va = n_samples // 2, n_samples // 4
    tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]

    X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-12)  # стандартизация по train
    return Dataset(X[tr], y[tr], X[va], y[va], X[te], y[te], kind)


def save_csv(ds: Dataset, path):
    """Сохраняем данные в CSV (приложить к работе)."""
    parts = [(ds.Xtr, ds.ytr, "train"), (ds.Xva, ds.yva, "val"), (ds.Xte, ds.yte, "test")]
    n = ds.Xtr.shape[1]
    header = ",".join([f"f{i}" for i in range(n)] + ["label", "split"])
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for X, y, name in parts:
            for row, label in zip(X, y):
                f.write(",".join(f"{v:.5f}" for v in row) + f",{label},{name}\n")