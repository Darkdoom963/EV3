"""Лаб. 3, трек A, вариант 17: NSGA-II для отбора признаков (макс. качество, мин. число признаков).
Запуск: python main.py --config config.json --runs 20 --seed0 0 --out results
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import make_dataset, save_csv
from metrics import hypervolume
from nsga2 import nsga2, first_front
from problem import FeatureSelectionProblem
from weighted_ga import weighted_ga


def run_nsga(problem, cfg, factor, seed):
    problem.evals = 0
    rng = np.random.default_rng(seed)
    t = time.perf_counter()
    res = nsga2(problem, cfg["pop_size"], cfg["generations"], cfg["p_crossover"],
                factor / problem.n_features, rng)
    res["time"] = time.perf_counter() - t
    res["evals"] = problem.evals
    return res


def run_weighted(problem, cfg, seed):
    problem.evals = 0
    rng = np.random.default_rng(seed)
    total = cfg["pop_size"] * (cfg["generations"] + 1)      # тот же бюджет, что у NSGA-II
    per_w = total // len(cfg["weights"])
    t = time.perf_counter()
    masks, Fs = [], []
    for w in cfg["weights"]:
        m, f = weighted_ga(problem, w, cfg["weighted_pop_size"], per_w, cfg["p_crossover"],
                           cfg["p_mut_factor"] / problem.n_features, rng)
        masks.append(m)
        Fs.append(f)
    fm, ff = first_front(np.array(masks), np.array(Fs))
    return {"masks": fm, "F": ff, "time": time.perf_counter() - t, "evals": problem.evals}


def stats(x):
    x = np.asarray(x, float)
    return dict(best=x.max(), mean=x.mean(), median=np.median(x), std=x.std(ddof=1), worst=x.min())


def pick_representatives(masks, F, problem):
    err, nf = F[:, 0], F[:, 1]
    norm = (F - F.min(0)) / np.where(F.max(0) - F.min(0) == 0, 1, F.max(0) - F.min(0))
    picks = {
        "точное (мин. ошибка)": int(np.lexsort((nf, err))[0]),
        "сбалансированное (колено фронта)": int(np.argmin((norm ** 2).sum(1))),
        "компактное (мин. число признаков)": int(np.lexsort((err, nf))[0]),
    }
    rows = []
    for name, i in picks.items():
        m = masks[i]
        kinds = problem.ds.kind[m]
        rows.append(dict(name=name, n_features=int(nf[i]), val_error=err[i],
                         test_error=problem.test_error(m), informative=int((kinds == 0).sum()),
                         redundant=int((kinds == 1).sum()), noise=int((kinds == 2).sum()),
                         features=" ".join(map(str, np.where(m)[0]))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--seed0", type=int, default=None)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    cfg = json.load(open(a.config, encoding="utf-8"))
    runs = a.runs or cfg["n_runs"]
    seed0 = cfg["seed0"] if a.seed0 is None else a.seed0
    os.makedirs(a.out, exist_ok=True)

    ds = make_dataset(cfg["data_seed"], cfg["n_samples"])
    save_csv(ds, os.path.join(a.out, "dataset.csv"))
    problem = FeatureSelectionProblem(ds, cfg["k_neighbors"])
    n = problem.n_features

    algs = {"NSGA-II (pm=1/n)": lambda s: run_nsga(problem, cfg, cfg["p_mut_factor"], s),
            "NSGA-II (pm=3/n)": lambda s: run_nsga(problem, cfg, cfg["p_mut_factor_alt"], s),
            "Weighted-sum GA": lambda s: run_weighted(problem, cfg, s)}
    results = {name: [] for name in algs}
    for r in range(runs):
        seed = seed0 + r
        for name, f in algs.items():
            results[name].append(f(seed))
        print(f"запуск {r + 1}/{runs} (seed={seed}) готов")

    # --- runs.csv
    with open(os.path.join(a.out, "runs.csv"), "w", encoding="utf-8") as f:
        f.write("algorithm,seed,hypervolume,front_size,min_val_error,evals,time_s\n")
        for name, lst in results.items():
            for r, res in enumerate(lst):
                f.write(f"{name},{seed0 + r},{hypervolume(res['F'], n):.6f},{len(res['F'])},"
                        f"{res['F'][:, 0].min():.4f},{res['evals']},{res['time']:.2f}\n")

    # --- summary.md
    lines = ["| Алгоритм | HV best | HV mean | HV median | HV std | HV worst | размер фронта | мин. ошибка | evals | время, c |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    hv = {}
    for name, lst in results.items():
        hv[name] = [hypervolume(r["F"], n) for r in lst]
        s = stats(hv[name])
        lines.append(f"| {name} | {s['best']:.4f} | {s['mean']:.4f} | {s['median']:.4f} | {s['std']:.4f} | "
                     f"{s['worst']:.4f} | {np.mean([len(r['F']) for r in lst]):.1f} | "
                     f"{np.mean([r['F'][:, 0].min() for r in lst]):.3f} | "
                     f"{np.mean([r['evals'] for r in lst]):.0f} | {np.mean([r['time'] for r in lst]):.2f} |")
    k0, k1, k2 = list(results)
    wins = np.mean(np.array(hv[k0]) > np.array(hv[k2])) * 100
    lines.append(f"\nNSGA-II (pm=1/n) лучше Weighted-sum GA по HV в {wins:.0f}% парных запусков (одинаковый seed).")
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))

    # --- агрегированный фронт NSGA-II за все запуски + характерные решения
    allm = np.vstack([r["masks"] for r in results[k0]])
    allF = np.vstack([r["F"] for r in results[k0]])
    am, aF = first_front(allm, allF)
    order = np.argsort(aF[:, 1])
    am, aF = am[order], aF[order]
    rep = pick_representatives(am, aF, problem)
    with open(os.path.join(a.out, "representative.csv"), "w", encoding="utf-8") as f:
        f.write("name;n_features;val_error;test_error;informative;redundant;noise;features\n")
        for r in rep:
            f.write(f"{r['name']};{r['n_features']};{r['val_error']:.4f};{r['test_error']:.4f};"
                    f"{r['informative']};{r['redundant']};{r['noise']};{r['features']}\n")
    print("\nХарактерные решения:")
    for r in rep:
        print(r)

    # --- графики
    plt.figure(figsize=(7, 5))
    for r in results[k0]:
        plt.scatter(r["F"][:, 1], r["F"][:, 0], s=8, c="lightblue")
    plt.step(aF[:, 1], aF[:, 0], where="post", c="blue", label="NSGA-II: объединённый фронт 20 запусков")
    wF = np.vstack([r["F"] for r in results[k2]])
    plt.scatter(wF[:, 1], wF[:, 0], marker="x", c="red", s=25, label="Weighted-sum GA (все запуски)")
    for r, mk in zip(rep, ["o", "s", "^"]):
        plt.scatter([r["n_features"]], [r["val_error"]], marker=mk, s=120, facecolors="none",
                    edgecolors="black", label=r["name"])
    plt.xlabel("Число признаков")
    plt.ylabel("Ошибка на валидации (1 - accuracy)")
    plt.title("Фронт Парето: качество vs число признаков")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(a.out, "pareto_front.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 4))
    for name in (k0, k1):
        H = np.array([r["history"] for r in results[name]])
        m, s = H.mean(0), H.std(0)
        plt.plot(m, label=name)
        plt.fill_between(range(len(m)), m - s, m + s, alpha=0.2)
    plt.xlabel("Поколение")
    plt.ylabel("Гиперобъём (HV)")
    plt.title("Сходимость NSGA-II (среднее ± std по запускам)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(a.out, "convergence.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.boxplot([hv[k] for k in results])
    plt.xticks(range(1, len(results) + 1), list(results), fontsize=7)
    plt.ylabel("Гиперобъём (HV)")
    plt.title("Распределение HV по запускам")
    plt.savefig(os.path.join(a.out, "hv_boxplot.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nВсё сохранено в папку {a.out}/")


if __name__ == "__main__":
    main()