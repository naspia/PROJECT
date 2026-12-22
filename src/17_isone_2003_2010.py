"""Шаг 17: ISO-NE 03.2003–2010 — сильнейшие бури 23‑го цикла (Dst до −422) до процедур NERC.

Данные: годовые файлы ISO-NE «SMD Hourly Data» (8 зон нагрузки, почасовые DA/RT LMP с компонентами энергии,
перегрузки CC и потерь, температура зоны). Часы в файлах — «hour ending» по восточному времени, всегда 24 в сутках,
поэтому считаем их часами EST (UTC−5); летом возможен сдвиг на 1 ч.
Удар: обсерватория OTT (Оттава, ближайшая к Новой Англии; FRD — проверка), dH/dt как в src/09.

Скачки (по зоне, порог — 99‑й процентиль зоны за месяц и не меньше 5 $/МВт·ч):
  rt — |RT_CC| (перегрузка в реальном времени);
  rd — |RT_CC − DA_CC| (неожиданная перегрузка: не было в плане на сутки вперёд).
Метод A: Пуассон с эффектами «зона × месяц × 6 ч» (src/13), буря G2+ × регион (север ME/NH/VT, юг — остальные)
         [и буря × эпоха 2003–2005 / 2006–2010] [+ HDD/CDD]; значимость — сдвиги Kp на k недель.
Метод B: тот же Пуассон с эффектами «зона × месяц × час суток»; удар dH/dt OTT (log10 и ступени) [+ погода];
         значимость — сдвиги ряда dH/dt на k недель.
Эпизоды: каждая буря Dst ≤ −100 — скачки факт / ожидание по модели с погодой без бурь.
Действия операторов (процедура NPCC C‑15: при тревоге Kp 7–9 — снизить загрузку сечений до 90 % пределов):
  1) скачки в часы «тревоги» (±12 ч от Kp ≥ порога) отдельно на пике нагрузки CT (верхние 20 % месяца) и в прочие
     часы, с главным эффектом пика; то же без окон четырёх супербурь Dst ≤ −250;
  2) импорт из Квебека (HQ Phase I/II, Highgate) и общий импорт ISO-NE в часы тревоги, эффекты недели и часа суток.

Вход:  data/raw/isone/{2003..2010}_smd_hourly.xls, {2003..2005}_smd_interchange.xls,
       data/raw/magnetometers/{ott,frd}/ (докачиваются 2003–03.2005), kp_gfz_3h.csv, omni2_hourly.csv, storm_catalog.csv
Выход: data/processed/isone/*.csv, docs/fig/isone_*.png
Запуск: python src/17_isone_2003_2010.py [--shifts 200] [--episodes-only] [--operators-only]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "isone"
OUT = PROC / "isone"
FIG = ROOT / "docs" / "fig"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


wc13 = _load("wc13", "13_weather_controls.py")
mag09 = _load("mag09", "09_magnetometers.py")
node08, exp10 = wc13.node08, wc13.exp10
YEARS = range(2003, 2011)
# центры зон нагрузки (примерно, по крупнейшим городам зоны)
ZONES = {"ME": (44.6, -69.5), "NH": (43.2, -71.5), "VT": (44.3, -72.7), "CT": (41.6, -72.7), "RI": (41.8, -71.4),
         "SEMASS": (41.8, -70.9), "WCMASS": (42.3, -72.4), "NEMASSBOST": (42.4, -71.1)}
NORTH = ("ME", "NH", "VT")
ERAS = [("2003–2005", 2003, 2005), ("2006–2010", 2006, 2010)]
WEATHER = ["hdd", "cdd", "hdd2", "cdd2"]
OUTCOMES = {"rt": "перегрузка RT", "rd": "RT вне плана DA"}
OBS = ("ott", "frd")


# ---------- данные ----------

def prices():
    rows = []
    for y in YEARS:
        x = pd.ExcelFile(RAW / f"{y}_smd_hourly.xls")
        for z in ZONES:
            d = pd.read_excel(x, sheet_name=z, usecols=["Date", "Hour", "DA_CC", "RT_CC", "RT_LMP", "DryBulb"])
            d["zone"] = z
            rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["time_utc"] = d.Date + pd.to_timedelta(d.Hour.astype(int) - 1 + 5, unit="h")
    d["temp_c"] = (d.DryBulb - 32) / 1.8
    d["rd"] = d.RT_CC - d.DA_CC
    d["ym"] = d.time_utc.dt.to_period("M")
    for k, col in (("rt", "RT_CC"), ("rd", "rd")):
        a = d[col].abs()
        p99 = a.groupby([d.zone, d.ym]).transform(lambda s: s.quantile(0.99))
        d[k] = ((a > p99) & (a > node08.MIN_MCC)).astype(float)
    return d.drop(columns=["Date", "Hour", "DryBulb"])


def mag_hourly(obs):
    for ym in pd.period_range("2003-01", "2005-03", freq="M"):
        st = mag09.fetch_month(obs, str(ym))[2]
        if st != "есть":
            print(f"  {obs} {ym}: {st}", flush=True)
    h = mag09.hourly_dhdt(obs)
    return h[(h.time_utc >= "2003-03-01") & (h.time_utc < "2011-01-02")].set_index("time_utc").dhdt_max


def arrays(d, dh):
    hours = pd.date_range(d.time_utc.min(), d.time_utc.max(), freq="h")
    zones = list(ZONES)

    def mat(col):
        return d.pivot_table(index="time_utc", columns="zone", values=col).reindex(index=hours, columns=zones).to_numpy(float)

    temp = mat("temp_c")
    W = np.stack([np.clip(15 - temp, 0, None) / 10, np.clip(temp - 20, 0, None) / 10], -1)
    W = np.concatenate([W, W ** 2], -1)
    m_codes, m_uni = pd.factorize(hours.to_period("M"))
    X = np.repeat(dh.reindex(hours).to_numpy(float)[:, None], len(zones), 1)
    kp = node08.kp_hourly().reindex(hours)
    return {"hours": hours, "zones": zones, "month": m_codes, "n_months": len(m_uni), "hour": hours.hour.to_numpy(),
            "rt": mat("rt"), "rd": mat("rd"), "N": np.where(np.isnan(mat("rt")), np.nan, 1.0), "W": W, "X": X,
            "north": np.isin(zones, NORTH), "year": hours.year.to_numpy(),
            "kp_bin": kp.kp_bin.fillna("").to_numpy(str), "Kp": kp.Kp.to_numpy()}


# ---------- метод A ----------

def design_a(arr, kp_bin, split, cov):
    storm = np.isin(kp_bin, node08.STORM)
    use = storm | (kp_bin == "quiet")
    if split == "регион":
        cols = [storm[:, None] & arr["north"][None, :], storm[:, None] & ~arr["north"][None, :]]
    else:
        cols = [np.broadcast_to(((arr["year"] >= a) & (arr["year"] <= b) & storm)[:, None], arr["N"].shape)
                for _, a, b in ERAS]
    Z = np.stack(cols, -1).astype(float)
    if cov:
        Z = np.concatenate([Z, arr["W"]], -1)
    return np.where(use[:, None, None], Z, np.nan)


def method_a(arr, n_shifts):
    rng = np.random.default_rng(17)
    ks = rng.choice(np.arange(4, len(arr["hours"]) // 168 - 4), n_shifts, replace=False)
    g, n_g = exp10.fe_groups(arr, 4)
    rows = []
    for out in OUTCOMES:
        for split, names in (("регион", ["север", "юг"]), ("эпоха", [e[0] for e in ERAS])):
            for cov in (False, True):
                fit = lambda kb: wc13.fit_poisson_1fe(arr[out], arr["N"], design_a(arr, kb, split, cov), g, n_g)[0][:2]
                beta = fit(arr["kp_bin"])
                null = np.array([fit(np.roll(arr["kp_bin"], int(k) * 168)) for k in ks])
                null = null[~np.isnan(null).any(1)]
                for j, nm in enumerate(names):
                    rows.append({"скачки": OUTCOMES[out], "погода": cov, "разрез": split, "группа": nm,
                                 "RR": np.exp(beta[j]), "медиана нуля": np.exp(np.median(null[:, j])),
                                 "нуль 5–95 %": f"{np.exp(np.quantile(null[:, j], .05)):.2f}–{np.exp(np.quantile(null[:, j], .95)):.2f}",
                                 "p (рост)": (1 + (null[:, j] >= beta[j]).sum()) / (1 + len(null))})
                if split == "регион":
                    dd, dn = beta[0] - beta[1], null[:, 0] - null[:, 1]
                    rows.append({"скачки": OUTCOMES[out], "погода": cov, "разрез": split, "группа": "север / юг",
                                 "RR": np.exp(dd), "медиана нуля": np.exp(np.median(dn)),
                                 "нуль 5–95 %": f"{np.exp(np.quantile(dn, .05)):.2f}–{np.exp(np.quantile(dn, .95)):.2f}",
                                 "p (рост)": (1 + (dn >= dd).sum()) / (1 + len(dn))})
    return pd.DataFrame(rows)


# ---------- метод B ----------

def design_b(X, kind, north):
    if kind == "log":
        lx = np.log10(np.clip(X, 0.1, None))
        return np.stack([lx, lx * north[None, :]], -1)
    return exp10.design(X, "bins")


def method_b(arr, X, obs, n_shifts):
    rng = np.random.default_rng(18)
    ks = rng.choice(np.arange(4, len(arr["hours"]) // 168 - 4), n_shifts, replace=False)
    g, n_g = exp10.fe_groups(arr, 24)
    rows = []
    for out in OUTCOMES:
        for kind, names in (("log", ["log10 dH/dt", "× север"]), ("bins", ["10–30", "30–100", "≥ 100"])):
            for cov in (False, True):
                def fit(Xs):
                    Z = design_b(Xs, kind, arr["north"])
                    if cov:
                        Z = np.concatenate([Z, arr["W"]], -1)
                    Z = np.where(np.isnan(Xs)[..., None], np.nan, Z)
                    return wc13.fit_poisson_1fe(arr[out], arr["N"], Z, g, n_g)[0][:len(names)]
                beta = fit(X)
                null = np.array([fit(np.roll(X, int(k) * 168, axis=0)) for k in ks])
                for j, nm in enumerate(names):
                    nj = null[:, j][~np.isnan(null[:, j])]
                    cells = int((np.nan_to_num(X[:, 0]) >= [10, 30, 100][j]).sum() if kind == "bins" else (~np.isnan(X[:, 0])).sum())
                    rows.append({"скачки": OUTCOMES[out], "обсерватория": obs.upper(), "погода": cov, "регрессор": nm,
                                 "exp(β)": np.exp(beta[j]),
                                 "нуль 5–95 %": f"{np.exp(np.quantile(nj, .05)):.2f}–{np.exp(np.quantile(nj, .95)):.2f}",
                                 "p (рост)": (1 + (nj >= beta[j]).sum()) / (1 + len(nj)), "часов": cells, "сдвигов": len(nj)})
    return pd.DataFrame(rows)


# ---------- эпизоды ----------

def expected(arr, out):
    """Ожидаемые скачки по модели «зона × месяц × 6 ч + погода» без бурь (оценка на всех часах)."""
    g, n_g = exp10.fe_groups(arr, 4)
    O, N, Z = arr[out], arr["N"], arr["W"]
    beta, _ = wc13.fit_poisson_1fe(O, N, Z, g, n_g)
    ok = ~(np.isnan(O) | np.isnan(Z).any(-1))
    L = O.shape[1]
    code = g[:, None] * L + np.arange(L)[None, :]
    eta = np.where(ok, np.exp(np.nan_to_num(Z) @ beta), 0.0)
    num = np.bincount(code[ok], O[ok], n_g * L)
    den = np.bincount(code[ok], eta[ok], n_g * L)
    return np.where(ok, eta * (num / np.maximum(den, 1e-300))[code], np.nan)


def episodes(arr, dh):
    st = pd.read_csv(PROC / "storm_catalog.csv", parse_dates=["dst_min_time", "onset_time", "recovery_time"])
    st = st[(st.dst_min <= -100) & (st.onset_time >= arr["hours"][0]) & (st.onset_time <= arr["hours"][-1])]
    E = {o: expected(arr, o) for o in OUTCOMES}
    rows = []
    for s in st.itertuples():
        m = (arr["hours"] >= s.onset_time) & (arr["hours"] <= s.recovery_time + pd.Timedelta(hours=24))
        r = {"буря (Dst min)": f"{s.dst_min_time:%Y-%m-%d}", "Dst": s.dst_min, "Kp max": s.kp_max_gfz,
             "OTT dH/dt max": float(np.nanmax(dh.reindex(arr["hours"][m]).to_numpy(), initial=np.nan)), "часов": int(m.sum())}
        for o in OUTCOMES:
            r[f"{o}: факт"] = int(np.nansum(arr[o][m]))
            r[f"{o}: ожид."] = float(np.nansum(E[o][m]))
            r[f"{o}: север факт"] = int(np.nansum(arr[o][m][:, arr["north"]]))
        rows.append(r)
    return pd.DataFrame(rows)


def window_test(arr):
    """Факт / ожидание в объединении окон бурь (окна 08 и 10.11.2004 совпадают — считаем один раз);
    нуль — те же окна, сдвинутые на ±4…180 недель."""
    st = pd.read_csv(PROC / "storm_catalog.csv", parse_dates=["dst_min_time", "onset_time", "recovery_time"])
    H = arr["hours"]
    st = st[(st.dst_min <= -100) & (st.onset_time >= H[0]) & (st.onset_time <= H[-1])]
    ks = np.r_[-180:-3, 4:181]
    rows = []
    for o in OUTCOMES:
        E = expected(arr, o)
        for lab, sel in (("все Dst ≤ −100", st), ("Dst ≤ −250", st[st.dst_min <= -250]), ("−250 < Dst ≤ −100", st[st.dst_min > -250])):
            w = np.zeros(len(H), bool)
            for s in sel.itertuples():
                w |= (H >= s.onset_time) & (H <= s.recovery_time + pd.Timedelta(hours=24))
            f, e = np.nansum(arr[o][w]), np.nansum(E[w])
            null = np.array([np.nansum(arr[o][np.roll(w, k * 168)]) / np.nansum(E[np.roll(w, k * 168)]) for k in ks])
            rows.append({"скачки": OUTCOMES[o], "бури": lab, "бурь": len(sel), "часов": int(w.sum()), "факт": int(f),
                         "ожид.": e, "факт/ожид.": f / e, "нуль 5–95 %": f"{np.quantile(null, .05):.2f}–{np.quantile(null, .95):.2f}",
                         "p (рост)": (1 + (null >= f / e).sum()) / (1 + len(null))})
    return pd.DataFrame(rows)


def superstorm_hours(H):
    st = pd.read_csv(PROC / "storm_catalog.csv", parse_dates=["onset_time", "recovery_time"])
    w = np.zeros(len(H), bool)
    for s in st[st.dst_min <= -250].itertuples():
        w |= (H >= s.onset_time) & (H <= s.recovery_time + pd.Timedelta(hours=24))
    return w


def alert_hours(kp, thr, half=12):
    """Прокси тревоги C‑15: ±half часов вокруг наблюдённого Kp ≥ thr (сами прогнозы STD не сохранились)."""
    return pd.Series(kp >= thr).rolling(2 * half + 1, center=True, min_periods=1).max().fillna(0).astype(bool).to_numpy()


def alert_peak_test(arr, n_shifts):
    H = arr["hours"]
    ct = pd.concat([pd.read_excel(RAW / f"{y}_smd_hourly.xls", sheet_name="CT", usecols=["Date", "Hour", "DEMAND"]) for y in YEARS])
    ct = ct.set_index(ct.Date + pd.to_timedelta(ct.Hour.astype(int) - 1 + 5, unit="h")).DEMAND
    ct = ct[~ct.index.duplicated()].reindex(H)
    hi = (ct >= ct.groupby(H.to_period("M")).transform(lambda s: s.quantile(0.8))).to_numpy()
    sup = superstorm_hours(H)
    g, n_g = exp10.fe_groups(arr, 4)
    shape = arr["N"].shape
    ks = np.random.default_rng(5).choice(np.arange(4, len(H) // 168 - 4), n_shifts, replace=False)
    rows = []
    for excl in (False, True):
        N = np.where(sup[:, None], np.nan, arr["N"]) if excl else arr["N"]
        for lab, thr in (("Kp ≥ 6−", 5.6), ("Kp ≥ 7−", 6.6), ("Kp ≥ 8−", 7.6)):
            al = alert_hours(arr["Kp"], thr)

            def fit(a, out):
                Z = np.stack([np.broadcast_to(v[:, None], shape) for v in (a & hi, a & ~hi, hi)], -1).astype(float)
                return wc13.fit_poisson_1fe(arr[out], N, np.concatenate([Z, arr["W"]], -1), g, n_g)[0][:2]
            for out in OUTCOMES:
                b = fit(al, out)
                null = np.array([fit(np.roll(al, int(k) * 168), out) for k in ks])
                null = null[~np.isnan(null).any(1)]
                for j, part in enumerate(("пик нагрузки CT", "прочие часы")):
                    rows.append({"без супербурь": excl, "тревога": lab, "скачки": OUTCOMES[out], "часы": part,
                                 "часов тревоги": int((al & (hi if j == 0 else ~hi) & ~(sup if excl else False)).sum()),
                                 "скачков": int(np.nansum(np.where(np.isnan(N), np.nan, arr[out])[al & (hi if j == 0 else ~hi)])),
                                 "RR": np.exp(b[j]),
                                 "нуль 5–95 %": f"{np.exp(np.quantile(null[:, j], .05)):.2f}–{np.exp(np.quantile(null[:, j], .95)):.2f}",
                                 "p (рост)": (1 + (null[:, j] >= b[j]).sum()) / (1 + len(null)) if np.isfinite(b[j]) else np.nan})
                print(rows[-2], flush=True)
    return pd.DataFrame(rows)


def interchange_test():
    fr = []
    for y in (2003, 2004, 2005):
        x = pd.ExcelFile(RAW / f"{y}_smd_interchange.xls")
        for s, nm in ((x.sheet_names[1], "весь импорт ISO-NE"), ("HQ_P1_P2", "HQ Phase I/II"), ("HQHIGATE", "Highgate")):
            d = pd.read_excel(x, sheet_name=s, header=2)[["Date", "Hour", "NetInt"]].dropna()
            d["t"] = pd.to_datetime(d.Date) + pd.to_timedelta(d.Hour.astype(str).str.extract(r"(\d+)")[0].astype(int) - 1 + 5, unit="h")
            d["s"] = nm
            fr.append(d)
    w = -pd.concat(fr).pivot_table(index="t", columns="s", values="NetInt").asfreq("h")   # импорт > 0
    kp = node08.kp_hourly().Kp.reindex(w.index).to_numpy()
    wk, hr = w.index.to_period("W").astype(str), w.index.hour

    def effect(y, a):
        df = pd.DataFrame({"y": y, "a": a.astype(float), "wk": wk, "hr": hr}).dropna()
        for _ in range(5):   # двусторонние эффекты недели и часа суток
            for g in ("wk", "hr"):
                df["y"] -= df.groupby(g).y.transform("mean")
                df["a"] -= df.groupby(g).a.transform("mean")
        return (df.y * df.a).sum() / (df.a ** 2).sum()
    n = len(w)
    ks = np.r_[-(n // 168 - 4):-3, 4:n // 168 - 4]
    rows = []
    for col in w.columns:
        for lab, thr in (("Kp ≥ 7−", 6.6), ("Kp ≥ 8−", 7.6)):
            a = alert_hours(kp, thr)
            b = effect(w[col].to_numpy(), a)
            null = np.array([effect(w[col].to_numpy(), np.roll(a, int(k) * 168)) for k in ks])
            rows.append({"поток": col, "тревога": lab, "часов": int(a.sum()), "средний импорт, МВт": w[col].mean(),
                         "сдвиг в тревогу, МВт": b, "нуль 5–95 %": f"{np.quantile(null, .05):+.0f}…{np.quantile(null, .95):+.0f}",
                         "p (снижение)": (1 + (null <= b).sum()) / (1 + len(null))})
    return pd.DataFrame(rows)


def plot(ep):
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(ep))
    for j, o in enumerate(OUTCOMES):
        ax.bar(x + (j - 0.5) * 0.4, ep[f"{o}: факт"], 0.4, label=f"{OUTCOMES[o]}: факт")
        ax.plot(x + (j - 0.5) * 0.4, ep[f"{o}: ожид."], "k_", ms=14, mew=2)
    ax.set_xticks(x, [f"{d}\nDst {v:.0f}" for d, v in zip(ep["буря (Dst min)"], ep["Dst"])], fontsize=7, rotation=90)
    ax.set_ylabel("зона‑часов со скачком (8 зон)")
    ax.set_title("ISO-NE: скачки перегрузки в окнах бурь Dst ≤ −100, 2003–2010 (черта — ожидание с погодой без бурь)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "isone_storms.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", type=int, default=200)
    ap.add_argument("--episodes-only", action="store_true", help="только эпизоды и тест окон (методы A и B уже посчитаны)")
    ap.add_argument("--operators-only", action="store_true", help="только проверки версии о действиях операторов (C‑15)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = prices()
    dh = {o: mag_hourly(o) for o in OBS}
    arr = arrays(d, dh["ott"])
    print(f"ISO-NE: {len(arr['hours'])} ч × {len(arr['zones'])} зон; доля скачков rt {np.nanmean(arr['rt']):.4f}, "
          f"rd {np.nanmean(arr['rd']):.4f}; часов G2+ {np.isin(arr['kp_bin'], node08.STORM).sum()}", flush=True)
    print("часов OTT ≥ 30 / ≥ 100:", int((dh["ott"] >= 30).sum()), int((dh["ott"] >= 100).sum()), flush=True)

    if a.operators_only:
        it = interchange_test()
        it.to_csv(OUT / "interchange_alerts.csv", index=False, float_format="%.2f")
        print(it.round(2).to_string(index=False), flush=True)
        ap_ = alert_peak_test(arr, a.shifts)
        ap_.to_csv(OUT / "alert_peak_test.csv", index=False, float_format="%.3f")
        print(ap_.round(3).to_string(index=False))
        return
    if not a.episodes_only:
        ra = method_a(arr, a.shifts)
        ra.to_csv(OUT / "method_a.csv", index=False, float_format="%.3f")
        print(ra.round(3).to_string(index=False), flush=True)
        rb = pd.concat([method_b(arr, arr["X"] if o == "ott" else np.repeat(dh[o].reindex(arr["hours"]).to_numpy(float)[:, None],
                                                                           len(arr["zones"]), 1), o, a.shifts // 2)
                        for o in OBS], ignore_index=True)
        rb.to_csv(OUT / "method_b.csv", index=False, float_format="%.3f")
        print(rb.round(3).to_string(index=False), flush=True)
    ep = episodes(arr, dh["ott"])
    ep.to_csv(OUT / "storm_episodes.csv", index=False, float_format="%.1f")
    print(ep.round(1).to_string(index=False))
    wt = window_test(arr)
    wt.to_csv(OUT / "storm_windows_test.csv", index=False, float_format="%.3f")
    print(wt.round(3).to_string(index=False))
    plot(ep)


if __name__ == "__main__":
    main()
