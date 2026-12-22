"""Шаг 16: ML‑прогноз аномалий перегрузки MISO 2005–2026 — эконометрика против бустинга, база против космической погоды.

Цель: аномалия в зоне за час — доля узлов зоны со скачком перегрузки (src/14: |MCC| > p99 узла за месяц и > 5 $)
не меньше 10 %. Частота ≈ 1,8 % зона‑часов (дисбаланс ≈ 1 : 54).

Модели (обе — на одних и тех же наборах признаков):
  логит   — эконометрический стандарт: календарь и зоны дамми, погода HDD/CDD с квадратами, лаги цели;
  бустинг — HistGradientBoosting (scikit‑learn), те же признаки, нелинейности и взаимодействия сам.
Наборы признаков:
  base — календарь (местный час, день недели, месяц, праздник), зона, геомагнитная широта, температура зоны,
         лаги цели в зоне и доля аномалий по рынку (не ближе горизонта h);
  sw   — base + космическая погода в час t («оракул»: возмущение поля в зоне, максимум за 3 и 24 ч, индекс бури,
         Dst, Bz, V, Ey, AE), то есть даём бурям максимальный шанс; swk — то же, но всё сдвинуто на h часов
         (известно в момент прогноза).
Космическая погода — в двух вариантах (--sw):
  hp60 — основной вариант (одинаковый шаг рядов): часовой индекс
         Hp60 (GFZ) и изменение поля за 30 минут ΔH30 (src/09 --dh30, большее из двух получасий часа);
  kp   — прежний: Kp, растянутый на три часа, и минутная dH/dt (максимум за час).
Базовые модели от варианта не зависят: в варианте hp60 их прогнозы берутся из кэша варианта kp.
Дисбаланс: в обучении все аномалии и 10 % обычных часов с весом 10 (вероятности остаются калиброванными);
для сравнения — бустинг с балансирующими весами.
Проверка: пять блоков лет (обучение на остальных, зазор 14 дней). Каждая буря Dst ≤ −100 оказывается вне
обучения своей модели — оценка по бурям «leave‑one‑storm‑out». Значимость прироста от космической погоды —
сдвиги всех её признаков на целое число недель (погода, календарь и лаги не сдвигаются).

Вход:  data/processed/long_period/lba_hour_spikes.parquet, miso_lba_exposure.parquet, weather_load/temp_zone_hour,
       kp_gfz_3h.csv, hp60_gfz.csv, omni2_hourly.csv, storm_catalog.csv
Выход: data/processed/ml/*.csv, data/processed/ml/cache/*.npz, docs/fig/ml_*.png; у варианта hp60 к именам
       добавлено «_hp60», файлы варианта kp называются как раньше
Запуск: python src/16_ml_models.py [--horizon 1] [--shifts 20] [--sw hp60|kp] [--quick]
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "ml"
FIG = ROOT / "docs" / "fig"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lp14 = _load("lp14", "14_long_period.py")
node08 = lp14.node08
SHARE = 0.10
FOLDS = [(2005, 2009), (2010, 2013), (2014, 2017), (2018, 2021), (2022, 2026)]
GAP_H = 14 * 24
NEG_FRAC = 0.10
CAL = ["hour", "dow", "month"]
BASE = ["zone", "geomag_lat", "holiday", "temp", "temp_d24", "hdd", "cdd", "hdd2", "cdd2"]
SW_SETS = {"hp60": ["lg_dh30", "lg_dh30_3", "lg_dh30_24", "Hp60", "Hp60_24", "Dst", "Dst24", "Bz", "V", "Ey", "AE",
                    "lg_dh30_n", "Hp60_n"],
           "kp": ["lg_dh", "lg_dh3", "lg_dh24", "Kp", "Kp24", "Dst", "Dst24", "Bz", "V", "Ey", "AE", "lg_dh_n", "Kp_n"]}
SUF = {"hp60": "_hp60", "kp": ""}
VARIANT, SW = "hp60", SW_SETS["hp60"]


def use_variant(v):
    global VARIANT, SW
    VARIANT, SW = v, SW_SETS[v]


# ---------- признаки ----------

def lag(a, k):
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out


def roll(a, w, how):
    return getattr(pd.DataFrame(a).rolling(w, min_periods=1), how)().to_numpy(np.float32)


def build(h):
    """Зона × час → плоская таблица признаков (строки по часам, внутри часа по зонам)."""
    d = lp14.panel(False)
    hours = pd.date_range(d.time_utc.min(), d.time_utc.max(), freq="h")
    zones = sorted(d.lba.unique())

    def piv(col):
        return d.pivot(index="time_utc", columns="lba", values=col).reindex(index=hours, columns=zones).to_numpy(np.float32)

    sp, nn, temp, dh = piv("n_spikes"), piv("n_nodes"), piv("temp_c"), piv("dhdt")
    del d
    ex = pd.read_parquet(PROC / "miso_lba_exposure.parquet", columns=["time_utc", "lba", "dh30_idw"])
    dh30 = ex.pivot(index="time_utc", columns="lba", values="dh30_idw").reindex(index=hours, columns=zones).to_numpy(np.float32)
    del ex
    y = sp / nn
    sys_share = (np.nansum(sp, 1) / np.nansum(np.where(np.isnan(sp), np.nan, nn), 1)).astype(np.float32)
    H, Z = y.shape
    lat = node08.lba_table().geomag_lat.reindex(zones).to_numpy(np.float32)
    local = hours - pd.Timedelta(hours=6)   # центральное стандартное время
    hol = np.isin(local.normalize(), USFederalHolidayCalendar().holidays(hours.min(), hours.max()))

    def hz(v):
        return np.broadcast_to(np.asarray(v, np.float32)[:, None], (H, Z))

    F = {"hour": hz(local.hour), "dow": hz(local.dayofweek), "month": hz(local.month), "holiday": hz(hol),
         "zone": np.broadcast_to(np.arange(Z, dtype=np.float32), (H, Z)), "geomag_lat": np.broadcast_to(lat, (H, Z)),
         "temp": temp, "temp_d24": temp - lag(temp, 24)}
    F["hdd"] = np.clip(15 - temp, 0, None) / 10
    F["cdd"] = np.clip(temp - 20, 0, None) / 10
    F["hdd2"], F["cdd2"] = F["hdd"] ** 2, F["cdd"] ** 2
    lags = [h, h + 1, 24 * int(np.ceil((h + 1) / 24)), 168]
    for k in lags:
        F[f"y_l{k}"] = lag(y, k)
    F["y_m24"] = lag(roll(y, 24, "mean"), h)
    F["y_x168"] = lag(roll(y, 168, "max"), h)
    F["sys_l"] = hz(lag(sys_share, h))
    F["sys_m24"] = hz(lag(roll(sys_share[:, None], 24, "mean")[:, 0], h))

    kp = node08.kp_hourly().Kp.reindex(hours).to_numpy(np.float32)
    hp = pd.read_csv(PROC / "hp60_gfz.csv", parse_dates=["time"]).set_index("time").Hp60.reindex(hours).to_numpy(np.float32)
    om = pd.read_csv(PROC / "omni2_hourly.csv", parse_dates=["time"]).set_index("time").reindex(hours)
    north = (lat >= 53).astype(np.float32)
    lg = np.log10(1 + dh)
    S = {"lg_dh": lg, "lg_dh3": np.log10(1 + roll(dh, 3, "max")), "lg_dh24": np.log10(1 + roll(dh, 24, "max")),
         "Kp": hz(kp), "Kp24": hz(roll(kp[:, None], 24, "max")[:, 0]),
         "Dst": hz(om.Dst), "Dst24": hz(roll(om.Dst.to_numpy()[:, None], 24, "min")[:, 0]),
         "Bz": hz(om.Bz_gsm), "V": hz(om.V_sw), "Ey": hz(om.E_y), "AE": hz(om.AE),
         "lg_dh_n": lg * north, "Kp_n": hz(kp) * north}
    lg30 = np.log10(1 + dh30)
    S.update({"lg_dh30": lg30, "lg_dh30_3": np.log10(1 + roll(dh30, 3, "max")), "lg_dh30_24": np.log10(1 + roll(dh30, 24, "max")),
              "Hp60": hz(hp), "Hp60_24": hz(roll(hp[:, None], 24, "max")[:, 0]), "lg_dh30_n": lg30 * north, "Hp60_n": hz(hp) * north})

    valid = ~np.isnan(y)
    idx = np.flatnonzero(valid.ravel())
    names = CAL + BASE + [f"y_l{k}" for k in lags] + ["y_m24", "y_x168", "sys_l", "sys_m24"]
    X = np.stack([np.ascontiguousarray(F[n]).ravel()[idx] for n in names], 1)
    del F
    tab = {"X": X, "names": names, "y": (y.ravel()[idx] >= SHARE).astype(np.int8), "idx": idx,
           "hour_idx": (idx // Z).astype(np.int32), "hours": hours, "zones": zones, "H": H, "Z": Z,
           "kp_t": kp[idx // Z], "dh_t": dh.ravel()[idx], "hp_t": hp[idx // Z], "dh30_t": dh30.ravel()[idx],
           "A": {"y": y, "sys": sys_share, "temp": temp}}
    return tab, S


def sw_matrix(tab, S, shift_h=0, lag_h=0):
    """Признаки космической погоды для строк таблицы; shift_h — нулевой сдвиг, lag_h — «известно к моменту t − h»."""
    cols = []
    for n in SW:
        a = np.ascontiguousarray(S[n])
        if lag_h:
            a = lag(a, lag_h)
        if shift_h:
            a = np.roll(a, shift_h, axis=0)
        cols.append(a.ravel()[tab["idx"]])
    return np.stack(cols, 1)


# ---------- модели ----------

def fold_masks(tab):
    years = tab["hours"].year.to_numpy()[tab["hour_idx"]]
    hrs = tab["hour_idx"]
    for a, b in FOLDS:
        test = (years >= a) & (years <= b)
        lo, hi = hrs[test].min(), hrs[test].max()
        train = ~test & ((hrs < lo - GAP_H) | (hrs > hi + GAP_H))
        yield f"{a}–{b}", train, test


def subsample(y, train, seed):
    rng = np.random.default_rng(seed)
    keep = train & ((y == 1) | (rng.random(len(y)) < NEG_FRAC))
    w = np.where(y[keep] == 1, 1.0, 1 / NEG_FRAC)
    return np.flatnonzero(keep), w


def fit_predict(kind, Xtr, ytr, w, Xte, names):
    if kind == "gb":
        cat = np.array([n == "zone" for n in names])
        m = HistGradientBoostingClassifier(learning_rate=0.08, max_iter=400, max_leaf_nodes=31, min_samples_leaf=200,
                                           l2_regularization=1.0, categorical_features=cat, early_stopping=True,
                                           validation_fraction=0.1, n_iter_no_change=20, random_state=0)
        m.fit(Xtr, ytr, sample_weight=w)
        return m.predict_proba(Xte)[:, 1].astype(np.float32)
    # логит: дамми календаря и зон, остальное стандартизовано, пропуски — средним по обучению
    num = [i for i, n in enumerate(names) if n not in CAL + ["zone", "temp"]]
    dum = [names.index(n) for n in CAL + ["zone"]]
    mu = np.nanmean(Xtr[:, num], 0)
    Xtr, Xte = Xtr.copy(), Xte.copy()
    for X in (Xtr, Xte):
        sub = X[:, num]
        np.copyto(sub, np.broadcast_to(mu, sub.shape), where=np.isnan(sub))
        X[:, num] = sub
    ct = ColumnTransformer([("d", OneHotEncoder(handle_unknown="ignore"), dum), ("n", StandardScaler(), num)])
    m = LogisticRegression(C=1.0, max_iter=500)
    m.fit(ct.fit_transform(Xtr), ytr, sample_weight=w)
    return m.predict_proba(ct.transform(Xte))[:, 1].astype(np.float32)


def oof(tab, kind, Xsw=None, balanced=False, seed=0):
    """Предсказания вне обучения по всем пяти блокам."""
    X = tab["X"] if Xsw is None else np.concatenate([tab["X"], Xsw], 1)
    names = tab["names"] + ([] if Xsw is None else SW)
    y = tab["y"]
    p = np.full(len(y), np.nan, np.float32)
    for i, (_, train, test) in enumerate(fold_masks(tab)):
        ix, w = subsample(y, train, seed + i)
        if balanced:
            w = np.where(y[ix] == 1, (y[ix] == 0).sum() / (y[ix] == 1).sum(), 1.0)
        p[test] = fit_predict(kind, X[ix], y[ix], w, X[test], names)
    return p


# ---------- оценка ----------

def subsets(tab, S, storms, shift_h=0):
    """Подвыборки по космической погоде; при нулевом сдвиге — по сдвинутой (ложные бури там, где их «видит» модель)."""
    win = np.zeros(tab["H"], bool)
    for s in storms.itertuples():
        win |= (tab["hours"] >= s.onset_time) & (tab["hours"] <= s.recovery_time + pd.Timedelta(hours=24))
    if VARIANT == "hp60":     # ступени ΔH30 100 и 200 нТл за 30 мин — примерно 30 и 100 нТл/мин прежней меры
        ix, dkey, iname, dname, steps = "Hp60", "lg_dh30", "Hp60", "ΔH30", (100, 200)
    else:
        ix, dkey, iname, dname, steps = "Kp", "lg_dh", "Kp", "dH/dt", (30, 100)
    kp, dh = S[ix][:, 0], 10 ** np.ascontiguousarray(S[dkey]) - 1
    win, kp, dh = (np.roll(a, shift_h, axis=0) for a in (win, kp, dh))
    hi, dh = tab["hour_idx"], dh.ravel()[tab["idx"]]
    return {"все часы": np.ones(len(hi), bool), f"бури G2+ ({iname} ≥ 6−)": kp[hi] >= 5.6, "окна бурь Dst ≤ −100": win[hi],
            f"удар {dname} ≥ {steps[0]}": dh >= steps[0], f"удар {dname} ≥ {steps[1]}": dh >= steps[1]}


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = {"n": len(y), "аномалий": int(y.sum()), "LL": log_loss(y, p, labels=[0, 1]), "Brier": brier_score_loss(y, p)}
    out["PR-AUC"] = average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan
    out["ROC-AUC"] = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
    return out


def gain(y, p0, p1, m):
    """Прирост от космической погоды на подвыборке: доля снижения log‑loss и разница PR‑AUC."""
    a, b = metrics(y[m], p0[m]), metrics(y[m], p1[m])
    return {"ΔLL %": 100 * (a["LL"] - b["LL"]) / a["LL"], "ΔPR-AUC": b["PR-AUC"] - a["PR-AUC"]}


def storm_table(tab, storms, P, models=("logit", "gb")):
    hrs = tab["hours"][tab["hour_idx"]]
    rows = []
    for s in storms.itertuples():
        m = (hrs >= s.onset_time) & (hrs <= s.recovery_time + pd.Timedelta(hours=24))
        if m.sum() == 0:
            continue
        y = tab["y"][m]
        r = {"буря (Dst min)": f"{s.dst_min_time:%Y-%m-%d}", "Dst": s.dst_min, "Kp max": s.kp_max_gfz,
             "зона‑часов": int(m.sum()), "аномалий": int(y.sum())}
        for k in models:
            ll0 = log_loss(y, np.clip(P[f"{k}_base"][m], 1e-6, 1 - 1e-6), labels=[0, 1])
            ll1 = log_loss(y, np.clip(P[f"{k}_sw"][m], 1e-6, 1 - 1e-6), labels=[0, 1])
            r[f"{k}: ΔLL %"] = 100 * (ll0 - ll1) / ll0
            r[f"{k}: ожид. base"] = float(P[f"{k}_base"][m].sum())
            r[f"{k}: ожид. sw"] = float(P[f"{k}_sw"][m].sum())
        rows.append(r)
    return pd.DataFrame(rows)


def plot(res, null, st, h):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    subs = list(res["подвыборка"].unique())
    for j, k in enumerate(("logit", "gb")):
        r = res[(res.модель == k) & (res.признаки == "sw")].set_index("подвыборка")["ΔLL %"].reindex(subs)
        nl = null[null.модель == k]
        x = np.arange(len(subs)) + (j - 0.5) * 0.35
        if len(nl):
            lo = nl.groupby("подвыборка")["ΔLL %"].quantile(0.05).reindex(subs)
            hi = nl.groupby("подвыборка")["ΔLL %"].quantile(0.95).reindex(subs)
            ax[0].vlines(x, lo, hi, color="0.6", lw=6, alpha=0.6)
        ax[0].plot(x, r.values, "o", ms=8, label={"logit": "логит", "gb": "бустинг"}[k])
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xticks(range(len(subs)), [s.replace(" (", "\n(").replace(" Dst", "\nDst").replace(" dH", "\ndH").replace(" ΔH", "\nΔH")
                                         for s in subs],
                     fontsize=8)
    ax[0].set_ylabel("снижение log‑loss от космической погоды, %")
    ax[0].set_title(f"Прирост от космической погоды ({'Hp60 и ΔH30' if VARIANT == 'hp60' else 'Kp и dH/dt'}, горизонт {h} ч);\n"
                    "серым — 5–95 % при сдвигах на k недель")
    ax[0].legend()
    ax[1].scatter(st["Dst"], st["gb: ΔLL %"], s=12 + st["аномалий"] / 5, alpha=0.7)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("Dst min, нТл")
    ax[1].set_ylabel("бустинг: снижение log‑loss в окне бури, %")
    ax[1].set_title("Каждая буря Dst ≤ −100 вне обучения своей модели\n(размер — число аномалий в окне)")
    fig.tight_layout()
    fig.savefig(FIG / f"ml_h{h}{SUF[VARIANT]}.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--shifts", type=int, default=20)
    ap.add_argument("--sw", choices=list(SW_SETS), default="hp60", help="вариант космической погоды")
    ap.add_argument("--quick", action="store_true", help="один блок, бустинг base/sw — для замера времени")
    a = ap.parse_args()
    h = a.horizon
    use_variant(a.sw)
    suf = SUF[a.sw]
    old = OUT / "cache" / f"oof_h{h}.npz"                 # кэш варианта kp: оттуда берутся прогнозы базовых моделей
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tab, S = build(h)
    y = tab["y"]
    print(f"таблица {tab['X'].shape}, аномалий {y.mean():.4f}, {time.time() - t0:.0f} с", flush=True)
    if a.quick:
        name, train, test = next(fold_masks(tab))
        ix, w = subsample(y, train, 0)
        for k, Xs in (("gb", None), ("gb", sw_matrix(tab, S)), ("logit", None)):
            X = tab["X"] if Xs is None else np.concatenate([tab["X"], Xs], 1)
            names = tab["names"] + ([] if Xs is None else SW)
            t1 = time.time()
            p = fit_predict(k, X[ix], y[ix], w, X[test], names)
            print(k, "sw" if Xs is not None else "base", name, metrics(y[test], p), f"{time.time() - t1:.0f} с", flush=True)
            if Xs is None and old.exists():                 # совпадает ли базовая модель с сохранённой
                print(f"  отличие от кэша {old.name}: {np.abs(np.load(old)[f'{k}_base'][test] - p).max():.2e}", flush=True)
        return

    storms = pd.read_csv(PROC / "storm_catalog.csv", parse_dates=["dst_min_time", "onset_time", "recovery_time"])
    storms = storms[(storms.dst_min <= -100) & (storms.dst_min_time >= tab["hours"][0])]
    subs = subsets(tab, S, storms)
    cache = OUT / "cache" / f"oof_h{h}{suf}.npz"
    if cache.exists():
        P = dict(np.load(cache))
    else:
        Xsw, Xswk = sw_matrix(tab, S), sw_matrix(tab, S, lag_h=h)
        P = {}
        if suf and old.exists():                          # базовые признаки те же — прогнозы берутся из кэша варианта kp
            Q = np.load(old)
            P = {k: Q[k] for k in ("logit_base", "gb_base", "gb_balanced") if len(Q[k]) == len(y)}
            print(f"из {old.name}: {', '.join(P)}", flush=True)
        for k in ("logit", "gb"):
            if f"{k}_base" not in P:
                P[f"{k}_base"] = oof(tab, k)
            P[f"{k}_sw"] = oof(tab, k, Xsw)
            print(k, f"{time.time() - t0:.0f} с", flush=True)
        P["gb_swk"] = oof(tab, "gb", Xswk)
        if "gb_balanced" not in P:
            P["gb_balanced"] = oof(tab, "gb", balanced=True)
        P = {k: P[k] for k in ("logit_base", "logit_sw", "gb_base", "gb_sw", "gb_swk", "gb_balanced")}
        np.savez(cache, **P)
        del Xsw, Xswk

    rows = []
    for key, p in P.items():
        k, f = key.split("_", 1)
        for sname, m in subs.items():
            r = {"модель": k, "признаки": f, "подвыборка": sname, **metrics(y[m], p[m])}
            if f != "base" and f != "balanced":
                r.update(gain(y, P[f"{k}_base"], p, m))
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"metrics_h{h}{suf}.csv", index=False, float_format="%.5f")
    print(res.round(4).to_string(index=False), flush=True)

    # нуль: сдвиги всех признаков космической погоды на k недель
    rng = np.random.default_rng(16)
    ks = rng.choice(np.arange(8, tab["H"] // 168 - 8), a.shifts, replace=False)
    nrows = []
    for j, k in enumerate(ks):
        f = OUT / "cache" / f"null_h{h}{suf}_{int(k)}.npz"
        if f.exists():
            Q = dict(np.load(f))
        else:
            Xs = sw_matrix(tab, S, shift_h=int(k) * 168)
            Q = {m: oof(tab, m, Xs) for m in ("logit", "gb")}
            np.savez(f, **Q)
            del Xs
        for m, p in Q.items():
            for sname, mask in subsets(tab, S, storms, int(k) * 168).items():
                nrows.append({"сдвиг, нед": int(k), "модель": m, "подвыборка": sname, **gain(y, P[f"{m}_base"], p, mask)})
        print(f"сдвиг {j + 1}/{len(ks)} ({int(k)} нед), {time.time() - t0:.0f} с", flush=True)
    null = pd.DataFrame(nrows)
    null.to_csv(OUT / f"null_h{h}{suf}.csv", index=False, float_format="%.5f")
    if len(null):
        real = res[res.признаки == "sw"].set_index(["модель", "подвыборка"])
        summ = []
        for (m, sname), g in null.groupby(["модель", "подвыборка"]):
            for c in ("ΔLL %", "ΔPR-AUC"):
                v = real.loc[(m, sname), c]
                summ.append({"модель": m, "подвыборка": sname, "метрика": c, "реальная": v,
                             "нуль 5 %": g[c].quantile(.05), "нуль медиана": g[c].median(), "нуль 95 %": g[c].quantile(.95),
                             "p (лучше нуля)": (1 + (g[c] >= v).sum()) / (1 + len(g)),
                             "p (хуже нуля)": (1 + (g[c] <= v).sum()) / (1 + len(g))})
        summ = pd.DataFrame(summ)
        summ.to_csv(OUT / f"null_summary_h{h}{suf}.csv", index=False, float_format="%.4f")
        print(summ.round(3).to_string(index=False))

    st = storm_table(tab, storms, P)
    st.to_csv(OUT / f"storms_h{h}{suf}.csv", index=False, float_format="%.3f")
    for k in ("logit", "gb"):
        print(f"{k}: бурь {len(st)}, прирост > 0 в {(st[f'{k}: ΔLL %'] > 0).sum()}, медиана {st[f'{k}: ΔLL %'].median():+.2f} %")
    plot(res, null, st, h)


if __name__ == "__main__":
    main()
