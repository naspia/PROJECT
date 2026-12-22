"""Шаг 13: проверка с поправкой на погоду и нагрузку — остаётся ли что‑то от «эффекта бурь».

1. Эпизоды, на которых держались ложные эффекты: MISO 15–31.01.2026 (буря + похолодание) и запад
   01–15.10.2024 (буря G2–G3 7–8.10 + жара). По дням: скачки по регионам, аномалия температуры и нагрузки, Kp.
2. Метод A с погодой (оба рынка). Пуассон с одним набором эффектов «зона × месяц × 6‑ч блок»:
       O ~ n · b[зона, месяц, блок] · exp(β_рег · буря·[регион] + γ · погода)
   Выборка — часы бури G2+ и спокойные (Kp ≤ 2), как в MH‑версии (src/08). exp(β_рег) — аналог RR региона.
   Погода зоны: HDD = max(15 − T, 0) и CDD = max(T − 20, 0) в десятках °C и их квадраты; log нагрузки зоны;
   доля ветра и солнца в спросе всего рынка (MISO; CISO для запада). Значимость — сдвиги ряда Kp на k недель.
3. Метод B с погодой: модель src/10 (эффекты часа и зоны × месяца [× часа]) + погода зоны в Z.
   Значимость — сдвиги карты удара dH/dt; погода при этом не сдвигается.

Вход:  node_analysis/lba_hour_spikes.parquet, west_analysis/node_hour_spikes.parquet,
       weather_load/*.parquet (src/12), miso_lba_exposure.parquet, caiso_node_exposure.parquet
Выход: data/processed/weather_controls/*.csv, docs/fig/weather_episodes.png, docs/fig/weather_controls.png
Запуск: python src/13_weather_controls.py [--shifts 100] [--bins-only]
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
WL = PROC / "weather_load"
OUT = PROC / "weather_controls"
FIG = ROOT / "docs" / "fig"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


west11 = _load("west11", "11_west_analysis.py")
node08, exp10 = west11.node08, west11.exp10
WORKERS = exp10.WORKERS
REGIONS = ("север", "середина", "юг")
WEATHER = ["hdd", "cdd", "hdd2", "cdd2"]
LOAD = ["log_load"]
SYSTEM = ["wind_share", "solar_share"]
MARKET_BA = {"MISO": "MISO", "CAISO+WEIM": "CISO"}


# ---------- данные ----------

def market_panel(market):
    """Зона × час: скачки, регион, удар dH/dt, погода, нагрузка, доли ветра и солнца рынка."""
    if market == "MISO":
        sp = pd.read_parquet(PROC / "node_analysis" / "lba_hour_spikes.parquet")
        reg = node08.lba_table().region
        ex = pd.read_parquet(PROC / "miso_lba_exposure.parquet")[["time_utc", "lba", "dhdt_idw"]]
    else:
        sp = pd.read_parquet(PROC / "west_analysis" / "node_hour_spikes.parquet")
        reg = west11.node_table().region
        ex = pd.read_parquet(PROC / "caiso_node_exposure.parquet").rename(columns={"node": "lba"})[
            ["time_utc", "lba", "dhdt_idw"]]
    d = sp.merge(ex, on=["time_utc", "lba"], how="left").rename(columns={"dhdt_idw": "dhdt"})
    d["region"] = d.lba.map(reg)
    t = pd.read_parquet(WL / "temp_zone_hour.parquet", columns=["market", "zone", "time_utc", "temp_c"])
    t = t[t.market == market].rename(columns={"zone": "lba"}).drop(columns="market")
    L = pd.read_parquet(WL / "load_zone_hour.parquet", columns=["market", "zone", "time_utc", "load_mw"])
    L = L[L.market == market].rename(columns={"zone": "lba"}).drop(columns="market")
    d = d.merge(t, on=["lba", "time_utc"], how="left").merge(L, on=["lba", "time_utc"], how="left")
    ba = pd.read_parquet(WL / "ba_hour.parquet")
    ba = ba[ba.ba == MARKET_BA[market]].set_index("time_utc")
    d["wind_share"] = d.time_utc.map((ba.wind / ba.demand).clip(0, 1.5))
    d["solar_share"] = d.time_utc.map((ba.solar / ba.demand).clip(0, 1.5))
    d["hdd"] = np.clip(15 - d.temp_c, 0, None) / 10
    d["cdd"] = np.clip(d.temp_c - 20, 0, None) / 10
    d["hdd2"], d["cdd2"] = d.hdd ** 2, d.cdd ** 2
    d["log_load"] = np.log(d.load_mw.where(d.load_mw > 0))
    d["n_bc"] = 0.0
    return d


def to_arrays(d, cols):
    """Как src/10.to_arrays, плюс ковариаты погоды (час × зона × k) и регион каждой зоны."""
    arrs = exp10.to_arrays(d)
    hours, lbas = arrs["hours"], arrs["lbas"]
    W = [d.pivot(index="time_utc", columns="lba", values=c).reindex(index=hours, columns=lbas).to_numpy(float)
         for c in cols]
    arrs["W"] = np.stack(W, -1) if W else np.zeros((len(hours), len(lbas), 0))
    arrs["region"] = d.drop_duplicates("lba").set_index("lba").region.reindex(lbas).to_numpy()
    return arrs


# ---------- метод A: Пуассон с одним набором эффектов ----------

def fit_poisson_1fe(O, N, Z, g, n_g, iters=100, tol=1e-8):
    """Пуассон с эффектами (зона × группа часов g) и β при Z (час × зона × k)."""
    ok = ~(np.isnan(O) | np.isnan(N) | np.isnan(Z).any(-1)) & (N > 0)
    O = np.where(ok, O, 0.0)
    N = np.where(ok, N, 0.0)
    Z = np.where(ok[..., None], Z, 0.0)
    H, L, K = Z.shape
    code = g[:, None] * L + np.arange(L)[None, :]
    beta = np.zeros(K)
    num = np.bincount(code.ravel(), O.ravel(), n_g * L)
    for _ in range(iters):
        eta = np.exp(Z @ beta)
        den = np.bincount(code.ravel(), (N * eta).ravel(), n_g * L)
        b = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
        mu = N * b[code] * eta
        score = ((O - mu)[..., None] * Z).sum((0, 1))
        info = np.einsum("hl,hlk,hlj->kj", mu, Z, Z)
        # профилирование эффектов: вычитаем проекцию Z на группы (иначе Ньютон по β шагает слишком широко)
        zbar = np.stack([np.bincount(code.ravel(), (mu * Z[..., k]).ravel(), n_g * L) for k in range(K)], -1)
        mug = np.bincount(code.ravel(), mu.ravel(), n_g * L)
        info = info - np.einsum("gk,gj->kj", zbar, zbar / np.maximum(mug, 1e-300)[:, None])
        if np.any(np.diag(info) < 1e-9):
            return np.full(K, np.nan), np.full(K, np.nan)
        step = np.clip(np.linalg.solve(info + 1e-9 * np.eye(K), score), -2, 2)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(info)), 0, None))
    return beta, se


def storm_design(arrs, kp_bin, cov):
    """Z для метода A: буря × регион (3 колонки) + выбранные ковариаты; часы вне G2+/quiet — NaN."""
    storm = np.isin(kp_bin, node08.STORM)
    use = storm | (kp_bin == "quiet")
    S = [(storm[:, None] & (arrs["region"] == r)[None, :]).astype(float) for r in REGIONS]
    Z = np.stack(S, -1)
    if cov:
        Z = np.concatenate([Z, arrs["W"][..., cov]], -1)
    return np.where(use[:, None, None], Z, np.nan)


def kp_bins_for(hours):
    kpb = node08.kp_hourly()
    return kpb.kp_bin.reindex(hours).fillna("—").astype(str).to_numpy()   # pd.NA ломает сравнения numpy


def method_a(arrs, cov, kp_bin):
    g, n_g = exp10.fe_groups(arrs, 4)
    beta, se = fit_poisson_1fe(arrs["O"], arrs["N"], storm_design(arrs, kp_bin, cov), g, n_g)
    return beta[:3], se[:3]


_SHARED = {}


def _init(arrs, kp_bin):
    _SHARED.update(arrs=arrs, kp_bin=kp_bin)


def _a_shift(job):
    k, cov = job
    return method_a(_SHARED["arrs"], cov, np.roll(_SHARED["kp_bin"], int(k) * 168))[0]


def _b_shift(job):
    k, blocks, cov = job
    arrs = _SHARED["arrs"]
    X = np.log10(np.clip(np.roll(arrs["X"], int(k) * 168, axis=0), 0.1, None))[..., None]
    Z = np.concatenate([X, arrs["W"][..., cov]], -1)
    beta, *_ = exp10.fit_poisson_2fe(arrs["O"], arrs["N"], Z, *exp10.fe_groups(arrs, blocks), iters=60)
    return beta[0]


def _bins_shift(job):
    k, blocks, cov = job
    arrs = _SHARED["arrs"]
    Z = np.concatenate([exp10.design(np.roll(arrs["X"], int(k) * 168, axis=0), "bins"), arrs["W"][..., cov]], -1)
    beta, *_ = exp10.fit_poisson_2fe(arrs["O"], arrs["N"], Z, *exp10.fe_groups(arrs, blocks), iters=60)
    return beta[:len(exp10.BIN_NAMES) - 1]


def method_b_bins(panels, cols, cov, n_shifts):
    """Доза–ответ по ступеням dH/dt (база < 10 нТл/мин) с погодой и эффектами зона × месяц × час."""
    rows = []
    for market, d in panels.items():
        d = d.copy()
        d.loc[d[cols].isna().any(axis=1), ["n_spikes", "n_nodes"]] = np.nan
        arrs = to_arrays(d, cols)
        ks = shifts(len(arrs["hours"]), n_shifts)
        for spec, cv in (("без погоды", []), ("+ температура и нагрузка", cov)):
            Z = np.concatenate([exp10.design(arrs["X"], "bins"), arrs["W"][..., cv]], -1)
            beta, se, *_ = exp10.fit_poisson_2fe(arrs["O"], arrs["N"], Z, *exp10.fe_groups(arrs, 24))
            with mp.Pool(WORKERS, initializer=_init, initargs=(arrs, None)) as pool:
                null = np.array(pool.map(_bins_shift, [(k, 24, cv) for k in ks]))
            null = null[~np.isnan(null).any(1)]
            for j, nm in enumerate(exp10.BIN_NAMES[1:]):
                rows.append({"рынок": market, "погода": spec, "ступень dH/dt": nm, "exp(β)": np.exp(beta[j]),
                             "null 5–95%": f"{np.exp(np.quantile(null[:, j], .05)):.2f}–{np.exp(np.quantile(null[:, j], .95)):.2f}",
                             "p (рост)": (np.sum(null[:, j] >= beta[j]) + 1) / (len(null) + 1),
                             "зона-часов": int((Z[..., j] > 0).sum()), "сдвигов": len(null)})
            print(pd.DataFrame(rows[-3:]).round(3).to_string(index=False), flush=True)
            pd.DataFrame(rows).to_csv(OUT / "method_b_bins_weather.csv", index=False, float_format="%.4f")


def shifts(n_hours, n, seed=0):
    weeks = n_hours // 168
    return np.random.default_rng(seed).choice(np.arange(2, weeks - 2), size=min(n, weeks - 4), replace=False)


# ---------- эпизоды ----------

def episodes(panels):
    kp = pd.read_csv(PROC / "kp_gfz_3h.csv", parse_dates=["time"]).set_index("time").Kp
    spec = [("MISO", "2026-01-10", "2026-02-05", "MISO, январь 2026"),
            ("CAISO+WEIM", "2024-09-28", "2024-10-18", "Запад, октябрь 2024")]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    rows = []
    for ax, (market, a, b, title) in zip(axes, spec):
        d = panels[market]
        clim = d.assign(m=d.time_utc.dt.month, h=d.time_utc.dt.hour).groupby(["lba", "m", "h"])
        d = d.assign(t_anom=d.temp_c - clim.temp_c.transform("mean"),
                     load_anom=np.exp(d.log_load - clim.log_load.transform("mean")) - 1)
        w = d[(d.time_utc >= a) & (d.time_utc < b)].assign(day=lambda x: x.time_utc.dt.floor("D"))
        day = w.groupby(["day", "region"]).agg(spikes=("n_spikes", "sum"), t_anom=("t_anom", "mean"),
                                                load_anom=("load_anom", "mean")).unstack("region")
        day[("Kp_max", "")] = kp[a:b].resample("D").max().reindex(day.index)
        flat = day.copy()
        flat.columns = [f"{x}_{y}" if y else x for x, y in flat.columns]
        rows.append(flat.reset_index().assign(market=market))
        x = np.arange(len(day))
        for i, (r, c) in enumerate([("север", "#2b6cb0"), ("середина", "#a0aec0"), ("юг", "#c05621")]):
            if ("spikes", r) in day:
                ax.bar(x + (i - 1) * 0.27, day[("spikes", r)], 0.27, color=c, label=f"скачки: {r}")
        ax.set_ylabel("скачков за сутки")
        ax2 = ax.twinx()
        for r, c in [("север", "#2b6cb0"), ("юг", "#c05621")]:
            if ("t_anom", r) in day:
                ax2.plot(x, day[("t_anom", r)], color=c, lw=1.5, ls="--", label=f"аномалия T: {r}")
        ax2.plot(x, day[("Kp_max", "")], color="#6b46c1", lw=2, label="Kp макс.")
        ax2.axhline(0, color="#888", lw=0.5)
        ax2.set_ylabel("°C от нормы месяца / Kp")
        ax.set_xticks(x[::2])
        ax.set_xticklabels([t.strftime("%d.%m") for t in day.index[::2]], fontsize=8)
        ax.set_title(title, fontsize=10)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "weather_episodes.png", dpi=150)
    ep = pd.concat(rows, ignore_index=True)
    ep.to_csv(OUT / "episodes_daily.csv", index=False, float_format="%.2f")
    return ep


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", type=int, default=100)
    ap.add_argument("--bins-only", action="store_true", help="только доза–ответ по ступеням dH/dt с погодой")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    panels = {m: market_panel(m) for m in ("MISO", "CAISO+WEIM")}
    if args.bins_only:
        cols = WEATHER + LOAD
        method_b_bins(panels, cols, list(range(len(cols))), args.shifts)
        return
    for m, d in panels.items():
        print(f"{m}: зона‑часов {len(d)}, покрытие T {d.temp_c.notna().mean():.3f}, нагрузки "
              f"{d.load_mw.notna().mean():.3f}, ветра {d.wind_share.notna().mean():.3f}", flush=True)

    ep = episodes(panels)
    print("\nЭпизоды по дням:\n" + ep.round(1).to_string(index=False), flush=True)

    cols = WEATHER + LOAD + SYSTEM
    idx = {c: i for i, c in enumerate(cols)}
    a_specs = {"без погоды": [], "+ температура": [idx[c] for c in WEATHER],
               "+ температура и нагрузка": [idx[c] for c in WEATHER + LOAD],
               "+ температура, нагрузка, ветер и солнце": [idx[c] for c in cols]}
    b_specs = {"без погоды": [], "+ температура и нагрузка": [idx[c] for c in WEATHER + LOAD]}

    res_a, res_b = [], []
    for market, d in panels.items():
        # общая выборка: часы, где есть все ковариаты, — чтобы варианты сравнивались на одних данных
        d = d.copy()
        d.loc[d[cols].isna().any(axis=1), ["n_spikes", "n_nodes"]] = np.nan
        arrs = to_arrays(d, cols)
        kp_bin = kp_bins_for(arrs["hours"])
        ks = shifts(len(arrs["hours"]), args.shifts)
        with mp.Pool(WORKERS, initializer=_init, initargs=(arrs, kp_bin)) as pool:
            for spec, cov in a_specs.items():
                beta, se = method_a(arrs, cov, kp_bin)
                null = np.array(pool.map(_a_shift, [(k, cov) for k in ks]))
                null = null[~np.isnan(null).any(1)]
                for j, r in enumerate(REGIONS):
                    res_a.append({"рынок": market, "вариант": spec, "регион": r, "RR": np.exp(beta[j]),
                                  "ДИ95 наивный": f"{np.exp(beta[j]-1.96*se[j]):.2f}–{np.exp(beta[j]+1.96*se[j]):.2f}",
                                  "null медиана": np.exp(np.median(null[:, j])),
                                  "p (рост)": (np.sum(null[:, j] >= beta[j]) + 1) / (len(null) + 1)})
                diff, dn = beta[0] - beta[2], null[:, 0] - null[:, 2]
                res_a.append({"рынок": market, "вариант": spec, "регион": "север − юг (log)", "RR": diff,
                              "null медиана": np.median(dn), "p (рост)": (np.sum(dn >= diff) + 1) / (len(dn) + 1)})
                print(pd.DataFrame(res_a[-4:]).round(3).to_string(index=False), flush=True)
                pd.DataFrame(res_a).to_csv(OUT / "method_a_weather.csv", index=False, float_format="%.4f")

            for spec, cov in b_specs.items():
                for fe, blocks in (("зона×месяц", 1), ("зона×месяц×час", 24)):
                    X = np.log10(np.clip(arrs["X"], 0.1, None))[..., None]
                    Z = np.concatenate([X, arrs["W"][..., cov]], -1)
                    beta, se, *_ = exp10.fit_poisson_2fe(arrs["O"], arrs["N"], Z, *exp10.fe_groups(arrs, blocks))
                    null = np.array(pool.map(_b_shift, [(k, blocks, cov) for k in ks]))
                    null = null[~np.isnan(null)]
                    res_b.append({"рынок": market, "погода": spec, "эффекты": fe, "exp(β) log10 dH/dt": np.exp(beta[0]),
                                  "null 5–95%": f"{np.exp(np.quantile(null, .05)):.2f}–{np.exp(np.quantile(null, .95)):.2f}",
                                  "p (рост)": (np.sum(null >= beta[0]) + 1) / (len(null) + 1), "сдвигов": len(null)})
                    print(pd.DataFrame(res_b[-1:]).round(3).to_string(index=False), flush=True)
                    pd.DataFrame(res_b).to_csv(OUT / "method_b_weather.csv", index=False, float_format="%.4f")

    ra = pd.DataFrame(res_a)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    specs = list(a_specs)
    colors = ["#a0aec0", "#ed8936", "#c05621", "#7b341e"]
    for ax, market in zip(axes, panels):
        sub = ra[(ra["рынок"] == market) & ra["регион"].isin(REGIONS)]
        for i, spec in enumerate(specs):
            s = sub[sub["вариант"] == spec].set_index("регион").reindex(REGIONS)
            ax.bar(np.arange(3) + (i - 1.5) * 0.2, s.RR, 0.2, color=colors[i], label=spec)
            for x, (rr, p) in enumerate(zip(s.RR, s["p (рост)"])):
                ax.text(x + (i - 1.5) * 0.2, rr + 0.03, f"{p:.2f}", ha="center", fontsize=6, rotation=90)
        ax.axhline(1, color="#555", lw=0.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(REGIONS)
        ax.set_title(market, fontsize=10)
        ax.set_ylabel("отношение частот скачков: буря G2+ / quiet")
    axes[0].legend(fontsize=7)
    fig.suptitle("Метод A с поправкой на погоду и нагрузку (над столбцами — перестановочный p)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "weather_controls.png", dpi=150)
    print(f"\nГрафики: {FIG / 'weather_episodes.png'}, {FIG / 'weather_controls.png'}")


if __name__ == "__main__":
    main()
