"""Шаг 10: эффект фактического геомагнитного «удара» (dH/dt в зоне) на скачки перегрузки MISO, сравнение внутри часа.

Модель (Пуассон с двумя наборами фиксированных эффектов):
    O[l,h] ~ Poisson( n[l,h] · a[h] · b[l, месяц(h)] · exp(β · z[l,h]) )
  O — число узлов зоны l со скачком |MCC| в час h (скачок: > p99 узла за месяц, src/08_node_analysis.py);
  n — число узлов зоны; a[h] — всё общее для рынка в этот час (газ, погода по стране, время суток);
  b[l,m] — обычный уровень перегрузок зоны в этом месяце (сезон, ремонты, местная погода месяца);
  z — удар: log10 dH/dt (непрерывно) или ступени dH/dt (доза–ответ, база < 10 нТл/мин).
β идентифицируется только сравнением зон внутри одного часа относительно их обычного уровня.
Оценка — чередование: точные шаги для a и b (как IPF) и шаг Ньютона для β.

Вторая зависимая переменная — число связывающих ограничений RT в ветвях зоны за час (n = 1).

Вывод о значимости — перестановочный: панель удара целиком сдвигается во времени на k недель
(структура «кто сильнее под ударом» внутри часа сохраняется, связь с ценами разрывается).
Доверительные интервалы по информационной матрице приведены для справки: они занижены из‑за
зависимости узлов и часов внутри бури.

Вход:  data/processed/node_analysis/lba_hour_spikes.parquet, data/processed/miso_lba_exposure.parquet,
       data/processed/miso/rt_bc/…
Выход: data/processed/exposure_analysis/*.csv, docs/fig/exposure_*.png
Запуск: python src/10_exposure_analysis.py [--shifts 200]
"""
import argparse
import multiprocessing as mp
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "exposure_analysis"
FIG = ROOT / "docs" / "fig"
BIN_EDGES = [0, 10, 30, 100, np.inf]   # ≥ 300 нТл/мин всего 23 зона‑часа — объединены с 100–300
BIN_NAMES = ["<10", "10–30", "30–100", "≥100"]
# Фиксированные эффекты зоны: по месяцу (база) и, для проверки суточного ритма, по месяцу × блоку суток
WORKERS = max(1, (os.cpu_count() or 2) - 2)   # пара ядер остаётся загрузке CAISO и системе
FE_SPECS = {"зона×месяц": 1, "зона×месяц×6ч": 4, "зона×месяц×час": 24}


# ---------- данные ----------

def load_panel(exposure_col="dhdt_idw"):
    sp = pd.read_parquet(PROC / "node_analysis" / "lba_hour_spikes.parquet")
    ex = pd.read_parquet(PROC / "miso_lba_exposure.parquet")[["time_utc", "lba", exposure_col]]
    d = sp.merge(ex, on=["time_utc", "lba"], how="inner").rename(columns={exposure_col: "dhdt"})
    files = sorted((PROC / "miso" / "rt_bc").rglob("*.parquet"))
    bc = pd.concat([pd.read_parquet(f, columns=["time_utc", "constraint_id", "lba"]) for f in files])
    bc["time_utc"] = bc.time_utc.dt.floor("h")
    bcn = bc.drop_duplicates().groupby(["lba", "time_utc"]).constraint_id.nunique().rename("n_bc")
    d = d.join(bcn, on=["lba", "time_utc"])
    d["n_bc"] = d.n_bc.fillna(0)
    return d


def to_arrays(d):
    """Плотные массивы час × зона (NaN там, где нет данных)."""
    lbas = sorted(d.lba.unique())
    hours = pd.DatetimeIndex(sorted(d.time_utc.unique()))
    def mat(col):
        return d.pivot(index="time_utc", columns="lba", values=col).reindex(index=hours, columns=lbas).to_numpy(float)
    month = hours.to_period("M")
    m_codes, m_uni = pd.factorize(month)
    return {"lbas": lbas, "hours": hours, "month": m_codes, "n_months": len(m_uni),
            "hour": hours.hour.to_numpy(),
            "O": mat("n_spikes"), "N": mat("n_nodes"), "BC": mat("n_bc"), "X": mat("dhdt")}


def fe_groups(arrs, blocks):
    """Код группы для эффекта зоны: месяц × блок суток (blocks = 1, 4 или 24)."""
    g = arrs["month"] * blocks + arrs["hour"] // (24 // blocks)
    return g, arrs["n_months"] * blocks


def design(X, kind):
    """Регрессоры удара: 'log' — одна колонка log10 dH/dt; 'bins' — индикаторы ступеней (база < 10)."""
    if kind == "log":
        return np.log10(np.clip(X, 0.1, None))[..., None]
    k = np.digitize(np.nan_to_num(X, nan=0), BIN_EDGES[1:-1])
    return np.stack([(k == j).astype(float) for j in range(1, len(BIN_NAMES))], axis=-1)


# ---------- оценивание ----------

def fit_poisson_2fe(O, N, Z, month, n_months, iters=200, tol=1e-8):
    """Пуассон с эффектами часа и (зона × месяц) и коэффициентами β при Z (час × зона × k)."""
    ok = ~(np.isnan(O) | np.isnan(N) | np.isnan(Z).any(-1)) & (N > 0)
    O = np.where(ok, O, 0.0)
    N = np.where(ok, N, 0.0)
    Z = np.where(ok[..., None], Z, 0.0)
    H, L, K = Z.shape
    beta = np.zeros(K)
    b = np.ones((n_months, L))
    a = np.ones(H)
    for it in range(iters):
        eta = np.exp(Z @ beta)
        bh = b[month]                                     # H × L
        a = O.sum(1) / np.maximum((N * bh * eta).sum(1), 1e-300)
        num = np.zeros((n_months, L)); den = np.zeros((n_months, L))
        np.add.at(num, month, O)
        np.add.at(den, month, N * a[:, None] * eta)
        b = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
        mu = N * a[:, None] * b[month] * eta
        score = ((O - mu)[..., None] * Z).sum((0, 1))
        info = np.einsum("hl,hlk,hlj->kj", mu, Z, Z)
        if np.any(np.diag(info) < 1e-9):   # ступень без событий: коэффициент не оценивается
            return np.full(K, np.nan), np.full(K, np.nan), mu, ok
        step = np.clip(np.linalg.solve(info + 1e-9 * np.eye(K), score), -2, 2)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(info)), 0, None))
    return beta, se, mu, ok


_SHARED = {}


def _init_worker(arrs):
    _SHARED["arrs"] = arrs


def _one_shift(job):
    k, outcome, kind, blocks = job
    arrs = _SHARED["arrs"]
    Y = arrs[outcome]
    N = arrs["N"] if outcome == "O" else np.where(np.isnan(arrs["X"]), np.nan, 1.0)
    Xs = np.roll(arrs["X"], int(k) * 168, axis=0)
    beta, *_ = fit_poisson_2fe(Y, N, design(Xs, kind), *fe_groups(arrs, blocks), iters=60)
    return beta


def permutation(arrs, outcome, kind, n_shifts, seed=0, blocks=1):
    """Сдвиги считаются параллельно по ядрам (каждый сдвиг — независимая подгонка модели)."""
    rng = np.random.default_rng(seed)
    weeks = len(arrs["hours"]) // 168
    ks = rng.choice(np.arange(2, weeks - 2), size=min(n_shifts, weeks - 4), replace=False)
    with mp.Pool(WORKERS, initializer=_init_worker, initargs=(arrs,)) as pool:
        res = np.array(pool.map(_one_shift, [(k, outcome, kind, blocks) for k in ks]))
    return res[~np.isnan(res).any(1)]


def run(arrs, outcome, kind, n_shifts, blocks=1):
    Y = arrs[outcome]
    N = arrs["N"] if outcome == "O" else np.where(np.isnan(arrs["X"]), np.nan, 1.0)
    beta, se, mu, ok = fit_poisson_2fe(Y, N, design(arrs["X"], kind), *fe_groups(arrs, blocks))
    null = permutation(arrs, outcome, kind, n_shifts, blocks=blocks)
    names = ["log10 dH/dt"] if kind == "log" else [f"dH/dt {n}" for n in BIN_NAMES[1:]]
    Z = design(arrs["X"], kind)
    rows = []
    for j, nm in enumerate(names):
        p_up = (np.sum(null[:, j] >= beta[j]) + 1) / (len(null) + 1)
        p_two = (np.sum(np.abs(null[:, j] - np.median(null[:, j])) >= abs(beta[j] - np.median(null[:, j]))) + 1) / (len(null) + 1)
        cells = int((Z[..., j] > 0).sum()) if kind == "bins" else int(ok.sum())
        rows.append({"зависимая": "скачки |MCC|" if outcome == "O" else "связывающие ограничения",
                     "регрессор": nm, "β": beta[j], "exp(β)": np.exp(beta[j]),
                     "ДИ95 наивный": f"{np.exp(beta[j]-1.96*se[j]):.2f}–{np.exp(beta[j]+1.96*se[j]):.2f}",
                     "null 5–95% exp(β)": f"{np.exp(np.quantile(null[:, j], .05)):.2f}–{np.exp(np.quantile(null[:, j], .95)):.2f}",
                     "p (рост)": p_up, "p (двусторонний)": p_two, "зона-часов": cells,
                     "сдвигов": len(null)})
    return pd.DataFrame(rows), null


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", type=int, default=150)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    results, nulls = [], {}

    def report(r, label):
        r.insert(0, "вариант", label)
        results.append(r)
        print(r.drop(columns=["вариант"]).round(3).to_string(index=False), flush=True)
        pd.concat(results, ignore_index=True).to_csv(OUT / "exposure_effects.csv", index=False, float_format="%.4f")

    arrs = to_arrays(load_panel("dhdt_idw"))
    x = arrs["X"][~np.isnan(arrs["X"])]
    print(f"Зон {len(arrs['lbas'])}, часов {len(arrs['hours'])}; зона-часов с dH/dt ≥ 30: {(x >= 30).sum()}, "
          f"≥ 100: {(x >= 100).sum()}, ≥ 300: {(x >= 300).sum()}", flush=True)

    print("\n=== Основная модель: удар IDW, эффекты часа и зона×месяц")
    for outcome in ("O", "BC"):
        for kind in ("log", "bins"):
            r, null = run(arrs, outcome, kind, args.shifts)
            nulls[(outcome, kind)] = null
            report(r, "IDW, зона×месяц")

    print("\n=== Проверка суточного ритма: эффекты зоны по месяцу × времени суток")
    for spec in ("зона×месяц×6ч", "зона×месяц×час"):
        for kind in ("log", "bins"):
            r, _ = run(arrs, "O", kind, 100, blocks=FE_SPECS[spec])
            report(r, f"IDW, {spec}")

    print("\n=== Удар по ближайшей станции вместо интерполяции")
    arrs_n = to_arrays(load_panel("dhdt_nearest"))
    for kind in ("log", "bins"):
        r, _ = run(arrs_n, "O", kind, 100)
        report(r, "ближайшая станция, зона×месяц")

    print("\n=== Без 15–31.01.2026 (буря совпала с сильным похолоданием)")
    d = load_panel("dhdt_idw")
    arrs_j = to_arrays(d[~d.time_utc.between("2026-01-15", "2026-01-31")])
    for kind in ("log", "bins"):
        r, _ = run(arrs_j, "O", kind, 100)
        report(r, "IDW без января 2026")

    res = pd.concat(results, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, outcome, title in zip(axes, ("O", "BC"), ("скачки |MCC| в узлах зоны", "связывающие ограничения в зоне")):
        dep = "скачки |MCC|" if outcome == "O" else "связывающие ограничения"
        sub = res[(res["вариант"] == "IDW, зона×месяц") & res["регрессор"].str.startswith("dH/dt") & (res["зависимая"] == dep)]
        null = nulls[(outcome, "bins")]
        xs = np.arange(len(sub))
        ax.fill_between(xs, np.exp(np.quantile(null, .05, axis=0)), np.exp(np.quantile(null, .95, axis=0)),
                        color="#cbd5e0", label="случайные сдвиги удара (5–95%)")
        ax.plot(xs, np.exp(np.median(null, axis=0)), color="#a0aec0", lw=1)
        ax.plot(xs, sub["exp(β)"], "o-", color="#c53030", label="факт")
        ax.axhline(1, color="#555", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(sub["регрессор"].str.replace("dH/dt ", "") + "\nнТл/мин", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("отношение частот к зонам с dH/dt < 10")
        ax.legend(fontsize=8)
    fig.suptitle("MISO 2023–2026: зоны под более сильным геомагнитным ударом против остальных зон в тот же час",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "exposure_dose_response.png", dpi=150)
    print(f"\nГрафик: {FIG / 'exposure_dose_response.png'}")


if __name__ == "__main__":
    main()
