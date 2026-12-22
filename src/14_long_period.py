"""Шаг 14: MISO 2005–2026 — длинный период и сравнение эпох «до/после» процедур NERC на случай бурь.

Эпохи (по нормативам NERC для геомагнитных возмущений):
  E1 04.2005–12.2014 — до обязательных процедур операторов (EOP‑010‑1 действует с 04.2015);
  E2 2015–2022       — процедуры действуют, стандарт TPL‑007 внедряется;
  E3 2023–10.2026    — максимум 25‑го цикла (основной период документов 04–06).
Регионы: север — зоны с геомагнитной широтой ≥ 53° (MN, WI, ND, MI); остальные — всё прочее. Юг (LA, MS, AR)
вошёл в MISO только в 12.2013, поэтому «север против юга» на всём периоде невозможен.

1. Скачки перегрузки по узлам за весь период — как в src/08 (|MCC| > p99 узла за месяц и > 5 $).
2. Метод A: Пуассон с эффектами «зона × месяц × 6 ч» (src/13), регрессоры буря G2+ × регион × эпоха
   [+ температура зоны]; значимость — сдвиги ряда Kp на целое число недель.
3. Метод B по эпохам и на всём периоде: удар dH/dt (log10 и ступени) с эффектами часа и «зона × месяц × час»
   [+ температура]; значимость — сдвиги карты удара.

Вход:  data/processed/miso/rt_lmp/… (2005–2026), miso_lba_exposure.parquet (src/09 --start 2005-04),
       weather_load/temp_zone_hour.parquet (src/12)
Выход: data/processed/long_period/*.csv, docs/fig/long_period_*.png
Запуск: python src/14_long_period.py [--rebuild] [--skip-a] [--shifts-a 100] [--shifts-b 60]
"""
import argparse
import importlib.util
import multiprocessing as mp
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "long_period"
FIG = ROOT / "docs" / "fig"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


wc13 = _load("wc13", "13_weather_controls.py")
node08, exp10 = wc13.node08, wc13.exp10
WORKERS = 3   # массивы 21 года × 46 зон копируются в каждый процесс — больше 3 не влезет в 8 ГБ
ERAS = [("E1 2005–2014", "2005-04-01", "2015-01-01"), ("E2 2015–2022", "2015-01-01", "2023-01-01"),
        ("E3 2023–2026", "2023-01-01", "2027-01-01")]
REG = ("север", "остальные")
WEATHER = ["hdd", "cdd", "hdd2", "cdd2"]


# ---------- данные ----------

def spikes(rebuild):
    path = OUT / "lba_hour_spikes.parquet"
    if rebuild or not path.exists():
        node08.OUT = OUT   # не трогаем файлы основного периода в node_analysis/
        node08.build_spikes(node08.lba_table())
    return pd.read_parquet(path)


def panel(rebuild):
    sp = spikes(rebuild)
    lb = node08.lba_table()
    sp["region"] = np.where(sp.lba.map(lb.geomag_lat) >= 53, "север", "остальные")
    ex = pd.read_parquet(PROC / "miso_lba_exposure.parquet")[["time_utc", "lba", "dhdt_idw"]]
    d = sp.merge(ex, on=["time_utc", "lba"], how="left").rename(columns={"dhdt_idw": "dhdt"})
    t = pd.read_parquet(PROC / "weather_load" / "temp_zone_hour.parquet", columns=["market", "zone", "time_utc", "temp_c"])
    t = t[t.market == "MISO"].rename(columns={"zone": "lba"}).drop(columns="market")
    d = d.merge(t, on=["lba", "time_utc"], how="left")
    d["hdd"] = np.clip(15 - d.temp_c, 0, None) / 10
    d["cdd"] = np.clip(d.temp_c - 20, 0, None) / 10
    d["hdd2"], d["cdd2"] = d.hdd ** 2, d.cdd ** 2
    d["n_bc"] = 0.0
    d.loc[d[WEATHER].isna().any(axis=1), ["n_spikes", "n_nodes"]] = np.nan   # общая выборка для всех вариантов
    return d


def era_of(hours):
    e = np.full(len(hours), -1)
    for i, (_, a, b) in enumerate(ERAS):
        e[(hours >= a) & (hours < b)] = i
    return e


# ---------- метод A ----------

def design_a(arrs, kp_bin, era, cov):
    storm = np.isin(kp_bin, node08.STORM)
    use = storm | (kp_bin == "quiet")
    cols = [(storm & (era == i))[:, None] & (arrs["region"] == r)[None, :]
            for i in range(len(ERAS)) for r in REG]
    Z = np.stack(cols, -1).astype(float)
    if cov:
        Z = np.concatenate([Z, arrs["W"][..., cov]], -1)
    return np.where(use[:, None, None], Z, np.nan)


def fit_a(arrs, kp_bin, era, cov):
    g, n_g = exp10.fe_groups(arrs, 4)
    beta, se = wc13.fit_poisson_1fe(arrs["O"], arrs["N"], design_a(arrs, kp_bin, era, cov), g, n_g)
    return beta[:2 * len(ERAS)], se[:2 * len(ERAS)]


_S = {}


def _init(arrs, kp_bin, era):
    _S.update(arrs=arrs, kp_bin=kp_bin, era=era)


def _a_shift(job):
    k, cov = job
    return fit_a(_S["arrs"], np.roll(_S["kp_bin"], int(k) * 168), _S["era"], cov)[0]


def design_b(X, kind):
    """Как exp10.design; 'bins30' — ступени 10–30 и ≥ 30 (в E1 ударов ≥ 100 нТл/мин единицы)."""
    if kind != "bins30":
        return exp10.design(X, kind)
    Z = exp10.design(X, "bins")
    return np.concatenate([Z[..., :1], Z[..., 1:].sum(-1, keepdims=True)], -1)


def _b_shift(job):
    k, kind, cov, blocks = job
    arrs = _S["arrs"]
    Z = np.concatenate([design_b(np.roll(arrs["X"], int(k) * 168, axis=0), kind), arrs["W"][..., cov]], -1)
    beta, *_ = exp10.fit_poisson_2fe(arrs["O"], arrs["N"], Z, *exp10.fe_groups(arrs, blocks), iters=60)
    return beta[:Z.shape[-1] - len(cov)]


def method_a(arrs, n_shifts):
    kp_bin = wc13.kp_bins_for(arrs["hours"])
    era = era_of(arrs["hours"])
    ks = wc13.shifts(len(arrs["hours"]), n_shifts)
    rows = []
    with mp.Pool(WORKERS, initializer=_init, initargs=(arrs, kp_bin, era)) as pool:
        for spec, cov in (("без погоды", []), ("+ температура", list(range(len(WEATHER))))):
            beta, se = fit_a(arrs, kp_bin, era, cov)
            null = np.array(pool.map(_a_shift, [(k, cov) for k in ks]))
            null = null[~np.isnan(null).any(1)]
            for i, (ename, a, b) in enumerate(ERAS):
                n_storm = int(np.isin(kp_bin[era == i], node08.STORM).sum())
                for j, r in enumerate(REG):
                    c = 2 * i + j
                    rows.append({"вариант": spec, "эпоха": ename, "регион": r, "RR": np.exp(beta[c]),
                                 "ДИ95 наивный": f"{np.exp(beta[c]-1.96*se[c]):.2f}–{np.exp(beta[c]+1.96*se[c]):.2f}",
                                 "null медиана": np.exp(np.median(null[:, c])),
                                 "p (рост)": (np.sum(null[:, c] >= beta[c]) + 1) / (len(null) + 1),
                                 "часов бури": n_storm})
                diff, dn = beta[2 * i] - beta[2 * i + 1], null[:, 2 * i] - null[:, 2 * i + 1]
                rows.append({"вариант": spec, "эпоха": ename, "регион": "север − остальные (log)", "RR": diff,
                             "null медиана": np.median(dn), "p (рост)": (np.sum(dn >= diff) + 1) / (len(dn) + 1),
                             "часов бури": n_storm})
            t = pd.DataFrame(rows)
            print(t[t["вариант"] == spec].round(3).to_string(index=False), flush=True)
            t.to_csv(OUT / "method_a_eras.csv", index=False, float_format="%.4f")
    return pd.DataFrame(rows)


# ---------- метод B ----------

def method_b(d, n_shifts):
    rows, nulls = [], {}
    periods = [("весь период 2005–2026", "2005-04-01", "2027-01-01")] + ERAS
    temp = list(range(len(WEATHER)))
    for pname, a, b in periods:
        sub = d[(d.time_utc >= a) & (d.time_utc < b)]
        arrs = wc13.to_arrays(sub, WEATHER)
        x = arrs["X"][~np.isnan(arrs["X"])]
        print(f"\n{pname}: зон {len(arrs['lbas'])}, часов {len(arrs['hours'])}; зона‑часов dH/dt ≥ 30: "
              f"{(x >= 30).sum()}, ≥ 100: {(x >= 100).sum()}, ≥ 300: {(x >= 300).sum()}", flush=True)
        ks = wc13.shifts(len(arrs["hours"]), n_shifts)
        bins = "bins" if (x >= 100).sum() >= 50 else "bins30"
        with mp.Pool(WORKERS, initializer=_init, initargs=(arrs, None, None)) as pool:
            for kind, cov, spec in (("log", [], "без погоды"), ("log", temp, "+ температура"),
                                    (bins, temp, "+ температура")):
                Z = np.concatenate([design_b(arrs["X"], kind), arrs["W"][..., cov]], -1)
                k_x = Z.shape[-1] - len(cov)
                cache = OUT / "cache" / f"b_{pname.split()[0]}_{kind}_{len(cov)}_{n_shifts}.npz"
                if cache.exists():   # готовые варианты не пересчитываем, если прогон прервался
                    c = np.load(cache)
                    beta, null = c["beta"], c["null"]
                else:
                    beta, se, *_ = exp10.fit_poisson_2fe(arrs["O"], arrs["N"], Z, *exp10.fe_groups(arrs, 24))
                    null = np.array(pool.map(_b_shift, [(k, kind, cov, 24) for k in ks]))
                    cache.parent.mkdir(exist_ok=True)
                    np.savez(cache, beta=beta, null=null)
                null = null[~np.isnan(null).any(1)]
                names = (["log10 dH/dt"] if kind == "log" else ["dH/dt 10–30", "dH/dt ≥30"] if kind == "bins30"
                         else [f"dH/dt {n}" for n in exp10.BIN_NAMES[1:]])
                for j, nm in enumerate(names):
                    rows.append({"период": pname, "погода": spec, "регрессор": nm, "exp(β)": np.exp(beta[j]),
                                 "null 5–95%": f"{np.exp(np.quantile(null[:, j], .05)):.2f}–{np.exp(np.quantile(null[:, j], .95)):.2f}",
                                 "p (рост)": (np.sum(null[:, j] >= beta[j]) + 1) / (len(null) + 1),
                                 "зона‑часов": int((Z[..., j] > 0).sum()) if kind != "log" else int((~np.isnan(arrs["X"])).sum()),
                                 "сдвигов": len(null)})
                if kind != "log":
                    nulls[pname] = null[:, :k_x]
                print(pd.DataFrame(rows[-len(names):]).round(3).to_string(index=False), flush=True)
                pd.DataFrame(rows).to_csv(OUT / "method_b_eras.csv", index=False, float_format="%.4f")
    return pd.DataFrame(rows), nulls


# ---------- графики ----------

def storms_per_year():
    cat = pd.read_csv(PROC / "storm_catalog.csv", parse_dates=["dst_min_time"])
    cat = cat[cat.dst_min_time >= "2005-04-01"]
    y = cat.assign(y=cat.dst_min_time.dt.year)
    return pd.DataFrame({"Dst ≤ −100": y[y.dst_min <= -100].groupby("y").size(),
                         "Dst ≤ −200": y[y.dst_min <= -200].groupby("y").size()}).fillna(0).astype(int)


def plot(ra, rb, nulls):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax = axes[0]
    spy = storms_per_year()
    ax.bar(spy.index, spy["Dst ≤ −100"], color="#a0aec0", label="Dst ≤ −100")
    ax.bar(spy.index, spy["Dst ≤ −200"], color="#c05621", label="Dst ≤ −200")
    for x in (2015, 2023):
        ax.axvline(x - 0.5, color="#555", ls="--", lw=0.8)
    ax.set_title("Сильные бури по годам; пунктир — границы эпох", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[1]
    sub = ra[(ra["вариант"] == "+ температура") & ra["регион"].isin(REG)]
    for j, (r, c) in enumerate(zip(REG, ["#2b6cb0", "#a0aec0"])):
        s = sub[sub["регион"] == r]
        xs = np.arange(len(ERAS)) + (j - 0.5) * 0.35
        ax.bar(xs, s.RR, 0.35, color=c, label=r)
        for x, rr, p in zip(xs, s.RR, s["p (рост)"]):
            ax.text(x, rr + 0.03, f"p={p:.2f}", ha="center", fontsize=7)
    ax.axhline(1, color="#555", lw=0.8)
    ax.set_xticks(range(len(ERAS)))
    ax.set_xticklabels([e[0] for e in ERAS], fontsize=8)
    ax.set_ylabel("скачки: буря G2+ / quiet")
    ax.set_title("Метод A по эпохам (+ температура)", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[2]
    pname = "весь период 2005–2026"
    s = rb[(rb["период"] == pname) & rb["регрессор"].str.startswith("dH/dt")]
    null = nulls[pname]
    xs = np.arange(len(s))
    ax.fill_between(xs, np.exp(np.quantile(null, .05, axis=0)), np.exp(np.quantile(null, .95, axis=0)),
                    color="#cbd5e0", label="случайные сдвиги удара (5–95%)")
    ax.plot(xs, s["exp(β)"], "o-", color="#c53030", label="факт")
    ax.axhline(1, color="#555", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(s["регрессор"].str.replace("dH/dt ", "") + "\nнТл/мин", fontsize=8)
    ax.set_title("Метод B, 2005–2026: доза–ответ (зона×месяц×час, + температура)", fontsize=9)
    ax.legend(fontsize=8)
    fig.suptitle("MISO 2005–2026: скачки перегрузки в узлах и геомагнитные бури", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "long_period.png", dpi=150)
    print(f"\nГрафик: {FIG / 'long_period.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="пересчитать скачки по узлам за весь период")
    ap.add_argument("--shifts-a", type=int, default=100)
    ap.add_argument("--shifts-b", type=int, default=60)
    ap.add_argument("--skip-a", action="store_true", help="взять готовый method_a_eras.csv")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = panel(args.rebuild)
    g = d.groupby(d.time_utc.dt.year)
    yr = g.agg(зон=("lba", "nunique"), скачков=("n_spikes", "sum"),
               покрытие_T=("temp_c", lambda x: x.notna().mean()), покрытие_dHdt=("dhdt", lambda x: x.notna().mean()))
    yr.insert(1, "узлов_в_среднем", (g.n_nodes.sum() / g.time_utc.nunique()).round(0))
    yr.to_csv(OUT / "coverage_by_year.csv", float_format="%.3f")
    print(yr.round(3).to_string(), flush=True)
    storms_per_year().to_csv(OUT / "storms_per_year.csv")

    if args.skip_a:
        ra = pd.read_csv(OUT / "method_a_eras.csv")
    else:
        arrs = wc13.to_arrays(d, WEATHER)
        ra = method_a(arrs, args.shifts_a)
        del arrs
    rb, nulls = method_b(d, args.shifts_b)
    plot(ra, rb, nulls)


if __name__ == "__main__":
    main()
