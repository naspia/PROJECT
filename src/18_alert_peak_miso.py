"""Шаг 18: MISO 2005–2026 — проверка на ложность версии «бури действуют через операторов» (документ 09, раздел 6).

В ISO-NE 2003–2010 при тревоге Kp 7–9 скачки перегрузки сосредоточены на пике нагрузки (×2–6), а в прочие часы
почти исчезают — так выглядело бы снижение пределов сечений по процедуре NPCC C‑15. Но держится это на четырёх
супербурях. Здесь тот же тест на MISO, где с 04.2015 действует NERC EOP‑010‑1.

Тревога: ±12 ч вокруг наблюдённого Kp ≥ порога (6−, 7−, 8−); архив тревог SWPC здесь не используется.
Пик нагрузки:
  нагрузка — верхние 20 % часов месяца по нагрузке зоны MISO (EIA‑930, src/12; с 06.2013);
  прокси   — будни 14–20 ч по центральному поясному времени (UTC−6), примерно те же 20 % часов (весь 2005–2026).
Модель: Пуассон с эффектами «зона × месяц × 6 ч» (src/13) и температурой; Z = [тревога·пик, тревога·прочие, пик].
Значимость — сдвиги ряда тревоги на целое число недель (пик и погода не сдвигаются).
Варианты: весь период; по эпохам E1/E2/E3 (src/14); без окон супербурь Dst ≤ −250 (05.2024 и 10.2024).

Вход:  data/processed/long_period/lba_hour_spikes.parquet (src/14), weather_load/*.parquet (src/12),
       kp_gfz_3h.csv, storm_catalog.csv
Выход: data/processed/alert_peak/alert_peak_miso.csv, cache/*.npz
Запуск: python src/18_alert_peak_miso.py [--shifts 40] [--workers 1]
"""
import argparse
import importlib.util
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "alert_peak"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lp14 = _load("lp14", "14_long_period.py")
wc13, exp10, node08 = lp14.wc13, lp14.exp10, lp14.node08
ALERTS = {"Kp ≥ 6−": 5.6, "Kp ≥ 7−": 6.6, "Kp ≥ 8−": 7.6}   # в GFZ 6− = 5,667: порог ниже ступени


def peaks(arrs):
    H, lbas = arrs["hours"], arrs["lbas"]
    local = H - pd.Timedelta(hours=6)
    proxy = np.asarray((local.hour >= 14) & (local.hour <= 20) & (local.dayofweek < 5))
    L = pd.read_parquet(PROC / "weather_load" / "load_zone_hour.parquet", columns=["market", "zone", "time_utc", "load_mw"])
    L = L[L.market == "MISO"].pivot_table(index="time_utc", columns="zone", values="load_mw").reindex(index=H, columns=lbas)
    q = L.groupby(H.to_period("M")).transform(lambda s: s.quantile(0.8))
    load = np.where(L.isna(), np.nan, (L >= q).astype(float)).astype(float)
    return np.broadcast_to(proxy[:, None], arrs["N"].shape).astype(float), load


def alert_hours(kp, thr, half=12):
    return pd.Series(kp >= thr).rolling(2 * half + 1, center=True, min_periods=1).max().fillna(0).astype(bool).to_numpy()


def superstorm_hours(H):
    st = pd.read_csv(PROC / "storm_catalog.csv", parse_dates=["onset_time", "recovery_time"])
    w = np.zeros(len(H), bool)
    for s in st[st.dst_min <= -250].itertuples():
        w |= (H >= s.onset_time) & (H <= s.recovery_time + pd.Timedelta(hours=24))
    return w


_S = {}


def _init(arrs, g, n_g, pk=None, N=None, al=None):
    _S.update(arrs=arrs, g=g, n_g=n_g, pk=pk, N=N, al=al)


def fit(al, pk, N):
    arrs = _S["arrs"]
    a = al[:, None]
    Z = np.stack([a * pk, a * (1 - pk), pk], -1)
    Z = np.concatenate([Z, arrs["W"]], -1)
    return wc13.fit_poisson_1fe(arrs["O"], N, Z, _S["g"], _S["n_g"])[0][:2]


def _shift(k):
    return fit(np.roll(_S["al"], int(k) * 168), _S["pk"], _S["N"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", type=int, default=40)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    d = lp14.panel(False)
    arrs = wc13.to_arrays(d, lp14.WEATHER)
    del d
    H = arrs["hours"]
    proxy, load = peaks(arrs)
    kp = node08.kp_hourly().Kp.reindex(H).to_numpy()
    sup = superstorm_hours(H)
    era = lp14.era_of(H)
    g, n_g = exp10.fe_groups(arrs, 4)
    _init(arrs, g, n_g)
    ks = wc13.shifts(len(H), a.shifts, seed=18)

    def N_for(period, excl_sup, pk):
        keep = np.ones(len(H), bool)
        if period != "весь период":
            keep &= era == [e[0] for e in lp14.ERAS].index(period)
        if excl_sup:
            keep &= ~sup
        N = np.where(keep[:, None], arrs["N"], np.nan)
        return np.where(np.isnan(pk), np.nan, N)

    variants = [("нагрузка", "весь период", lab, False) for lab in ALERTS]
    variants += [("нагрузка", "весь период", lab, True) for lab in ("Kp ≥ 6−", "Kp ≥ 7−")]
    variants += [("прокси", "весь период", "Kp ≥ 7−", False), ("прокси", lp14.ERAS[0][0], "Kp ≥ 7−", False)]
    variants += [("нагрузка", e[0], "Kp ≥ 7−", False) for e in lp14.ERAS[1:]]
    rows = []
    for pkname, period, lab, ex in variants:
        pk = proxy if pkname == "прокси" else load
        pk0 = np.nan_to_num(pk)
        N = N_for(period, ex, pk)
        al = alert_hours(kp, ALERTS[lab])
        cache = OUT / "cache" / f"{pkname}_{period.split()[0]}_{ALERTS[lab]}_{int(ex)}_{a.shifts}.npz"
        if cache.exists():
            c = np.load(cache)
            beta, null = c["beta"], c["null"]
        else:
            beta = fit(al, pk0, N)
            if a.workers > 1:   # каждый процесс держит свою копию массивов: на 8 ГБ — не больше 1–2
                with mp.Pool(a.workers, initializer=_init, initargs=(arrs, g, n_g, pk0, N, al)) as pool:
                    null = np.array(pool.map(_shift, ks))
            else:
                _S.update(pk=pk0, N=N, al=al)
                null = np.array([_shift(k) for k in ks])
            np.savez(cache, beta=beta, null=null)
        null = null[~np.isnan(null).any(1)]
        used = ~np.isnan(N)
        for j, part in enumerate(("пик", "прочие")):
            m = used & (al[:, None] & ((pk0 == 1) if j == 0 else (pk0 == 0)))
            rows.append({"пик": pkname, "период": period, "тревога": lab, "без супербурь": ex, "часы": part,
                         "зона-часов тревоги": int(m.sum()), "скачков": int(np.nansum(arrs["O"][m])),
                         "RR": np.exp(beta[j]),
                         "нуль 5–95 %": f"{np.exp(np.quantile(null[:, j], .05)):.2f}–{np.exp(np.quantile(null[:, j], .95)):.2f}",
                         "p (рост)": (1 + (null[:, j] >= beta[j]).sum()) / (1 + len(null)), "сдвигов": len(null)})
        print(pd.DataFrame(rows[-2:]).round(3).to_string(index=False, header=len(rows) == 2), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "alert_peak_miso.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
