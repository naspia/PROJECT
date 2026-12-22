"""Шаг 8: узловой анализ MISO — скачки компоненты перегрузки и связывающие ограничения при геомагнитной активности.

Идея: GIC действуют локально (отдельные подстанции и линии), поэтому эффект ищем на уровне узлов и
ограничений сети, а не средних по штату (см. docs/03_первые_результаты.md).

Определения
  * Скачок перегрузки в узле: |MCC| в RT выше 99‑го перцентиля этого узла за тот же календарный месяц
    и выше 5 $/МВт·ч. Порог по месяцу снимает сезонность и погоду месяца.
  * Активность — Kp GFZ (3 ч, переносится на часы): quiet Kp ≤ 2; G1 = 5−…5+; G2 = 6−…6+;
    G3 = 7−…7+; G4+ ≥ 8−. «Буря» в основном сравнении — G2+ (Kp ≥ 6−).
  * Регион по геомагнитной широте штата LBA: север ≥ 53° (MN, WI, ND, MI), юг < 44° (LA, MS, AR).
Метод
  * Отношение частот (rate ratio) Мантеля–Хензеля «буря против quiet», страты = (месяц × 6‑часовой блок суток).
    Это сравнение внутри одного месяца и одного времени суток.
  * Доверительный интервал по Greenland–Robins. Он занижен: узлы и часы внутри бури зависимы.
    Поэтому основной тест — перестановочный: ряд Kp сдвигается по кругу на целое число недель
    (≥ 2 нед.), и считается доля сдвигов, где разность log RR «север − юг» не меньше фактической.
  * Ограничения: для каждого связывающего ограничения RT — отношение частоты «ограничение связывает
    в этот час» в часы G2+ и quiet (тоже MH по месяцам).
Выход: data/processed/node_analysis/*.csv, docs/fig/node_*.png

Запуск: python src/08_node_analysis.py [--rebuild]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MISO = PROC / "miso"
OUT = PROC / "node_analysis"
FIG = ROOT / "docs" / "fig"

GEOMAG_LAT = {"ND": 55.4, "MN": 54.7, "WI": 53.3, "MI": 53.2, "IA": 50.6, "IL": 48.8, "IN": 48.8,
              "MO": 47.0, "KY": 46.4, "AR": 43.5, "MS": 41.4, "LA": 39.6,
              "OH": 49.5}   # OH — только FE, 2005–2011
MIN_MCC = 5.0
BINS = [("quiet", -1, 2.01), ("G1", 4.6, 5.6), ("G2", 5.6, 6.6), ("G3", 6.6, 7.6), ("G4+", 7.6, 10)]
STORM = ("G2", "G3", "G4+")


def region(lat):
    return "север" if lat >= 53 else ("юг" if lat < 44 else "середина")


def lba_table():
    t = pd.read_csv(MISO / "miso_lba_states.csv", keep_default_na=False)
    t = t[t.confidence.isin(["high", "mixed", "?"])].copy()
    t["geomag_lat"] = t.state.map(GEOMAG_LAT)
    t["region"] = t.geomag_lat.map(region)
    return t.set_index("lba")


def kp_hourly():
    kp = pd.read_csv(PROC / "kp_gfz_3h.csv", parse_dates=["time"]).set_index("time")["Kp"]
    h = kp.resample("h").ffill()
    b = pd.Series(pd.NA, index=h.index, dtype="object")
    for name, lo, hi in BINS:
        b[(h > lo) & (h <= hi)] = name
    return pd.DataFrame({"Kp": h, "kp_bin": b})


# ---------- этап A: скачки по узлам (помесячно, чтобы уложиться в память) ----------

def build_spikes(lbas):
    files = sorted((MISO / "rt_lmp").rglob("*.parquet"))
    finals = {f.stem for f in files if not f.stem.endswith("_prelim")}
    files = [f for f in files if not (f.stem.endswith("_prelim") and f.stem[:8] in finals)]
    by_month = {}
    for f in files:
        by_month.setdefault(f.stem[:6], []).append(f)
    lba_hour, node_month = [], []
    for ym, fs in sorted(by_month.items()):
        d = pd.concat([pd.read_parquet(f, columns=["time_utc", "node", "type", "mcc"]) for f in fs], ignore_index=True)
        d = d[d["type"].astype(str).isin(["Loadzone", "Gennode"])]
        d["node"] = d["node"].astype(str)
        d["lba"] = d.node.str.split(".").str[0]
        d = d[d.lba.isin(lbas.index)]
        d["amcc"] = d["mcc"].abs()
        thr = d.groupby("node")["amcc"].quantile(0.99).clip(lower=MIN_MCC)
        d["spike"] = d["amcc"] > d["node"].map(thr)
        lba_hour.append(d.groupby(["lba", "time_utc"]).agg(n_nodes=("spike", "size"), n_spikes=("spike", "sum")))
        nm = d.groupby(["node", "lba", "time_utc"])["spike"].sum().reset_index()
        node_month.append(nm[nm.spike > 0])
        print(f"  {ym}: {d.node.nunique()} узлов, скачков {int(d.spike.sum())}", flush=True)
    lh = pd.concat(lba_hour).reset_index()
    ns = pd.concat(node_month, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lh.to_parquet(OUT / "lba_hour_spikes.parquet", index=False)
    ns.to_parquet(OUT / "node_spike_hours.parquet", index=False)
    return lh, ns


# ---------- статистика ----------

def mh_rate_ratio(df, exposed_col="exposed", events="events", persons="persons", stratum="stratum"):
    """Rate ratio Мантеля–Хензеля и 95% ДИ (Greenland–Robins)."""
    g = df.groupby([stratum, exposed_col])[[events, persons]].sum().unstack(exposed_col)
    if (events, True) not in g.columns or (events, False) not in g.columns:
        return np.nan, np.nan, np.nan, 0
    g = g.dropna()
    a, c = g[(events, True)], g[(events, False)]
    n1, n0 = g[(persons, True)], g[(persons, False)]
    N = n1 + n0
    num, den = (a * n0 / N).sum(), (c * n1 / N).sum()
    if num == 0 or den == 0:
        return np.nan, np.nan, np.nan, int(a.sum())
    rr = num / den
    var = (n1 * n0 * (a + c) / N ** 2).sum() / (num * den)
    se = np.sqrt(var)
    return rr, rr * np.exp(-1.96 * se), rr * np.exp(1.96 * se), int(a.sum())


def region_rr(lh, kpb, storm=STORM):
    """RR «буря против quiet» по регионам; lh — LBA‑часы с колонками region, n_spikes, n_nodes."""
    d = lh.join(kpb, on="time_utc")
    d = d[d.kp_bin.isin(storm + ("quiet",))]
    d["exposed"] = d.kp_bin.isin(storm)
    d["stratum"] = d.time_utc.dt.strftime("%Y-%m") + "_" + (d.time_utc.dt.hour // 6).astype(str)
    return {r: mh_rate_ratio(g, events="n_spikes", persons="n_nodes") for r, g in d.groupby("region")}


def permutation_test(lh, kpb, n_shifts=300, seed=0):
    """Круговой сдвиг ряда Kp на целое число недель (все сдвиги от 2 нед. до конца ряда − 2 нед.).

    Возвращает таблицу: для каждого сдвига — log RR по регионам и разность «север − юг»; первая строка — факт.
    Сдвиг сохраняет автокорреляцию и пачечность обоих рядов, поэтому null учитывает, что случайные
    ~600 часов обычно «промахиваются» мимо редких пачек скачков (RR < 1 и без всякого эффекта).
    """
    hours = kpb.loc[lh.time_utc.min():lh.time_utc.max()]
    weeks = len(hours) // 168
    rng = np.random.default_rng(seed)
    shifts = [0] + list(rng.choice(np.arange(2, weeks - 2), size=min(n_shifts, weeks - 4), replace=False))
    rows = []
    for k in shifts:
        shifted = pd.DataFrame({"kp_bin": np.roll(hours.kp_bin.values, k * 168)}, index=hours.index)
        r = region_rr(lh, shifted)
        row = {"shift_weeks": int(k)}
        row.update({f"logRR_{reg}": np.log(v[0]) for reg, v in r.items()})
        rows.append(row)
    t = pd.DataFrame(rows)
    t["diff_north_south"] = t["logRR_север"] - t["logRR_юг"]
    return t


def constraint_enrichment(kpb, lbas):
    files = sorted((MISO / "rt_bc").rglob("*.parquet"))
    bc = pd.concat([pd.read_parquet(f, columns=["time_utc", "constraint_id", "constraint_name", "lba"])
                    for f in files], ignore_index=True)
    bc["hour"] = bc.time_utc.dt.floor("h")
    bc = bc.drop_duplicates(["constraint_id", "hour"])
    hours = kpb.loc[bc.hour.min():bc.hour.max()]
    hours = hours[hours.kp_bin.isin(STORM + ("quiet",))].copy()
    hours["exposed"] = hours.kp_bin.isin(STORM)
    hours["month"] = hours.index.strftime("%Y-%m")
    n_by = hours.groupby(["month", "exposed"]).size()   # «время под наблюдением» в каждой страте
    bc = bc.join(hours[["exposed", "month"]], on="hour", how="inner")
    rows = []
    for cid, g in bc.groupby("constraint_id"):
        ev = g.groupby(["month", "exposed"]).size().reindex(n_by.index, fill_value=0)
        df = pd.DataFrame({"events": ev, "persons": n_by}).reset_index()
        df = df[df.month.isin(g.month.unique())]
        rr, lo, hi, a = mh_rate_ratio(df, stratum="month")
        lba = g.lba.mode().iat[0] if g.lba.notna().any() else None
        rows.append({"constraint_id": cid, "name": g.constraint_name.mode().iat[0], "lba": lba,
                     "state": lbas.state.get(lba, ""), "region": lbas.region.get(lba, "внешняя/нет"),
                     "binding_hours_storm": a, "binding_hours_quiet": int((~g.exposed).sum()),
                     "rr": rr, "rr_lo": lo, "rr_hi": hi})
    return pd.DataFrame(rows)


def constraint_null(kpb, lbas, n_shifts=60, seed=1, min_hours=10):
    """Та же процедура для ограничений при сдвинутых рядах Kp: сколько ограничений «обогащаются» случайно.

    Отбор «≥ min_hours часов связывания в бурю» сам по себе тянет вверх RR, поэтому сравниваем с null.
    """
    rng = np.random.default_rng(seed)
    weeks = len(kpb.loc["2023-01-01":"2026-10-29"]) // 168
    rows = []
    for k in [0] + list(rng.choice(np.arange(2, weeks - 2), size=n_shifts, replace=False)):
        h = kpb.loc["2023-01-01":"2026-10-29"]
        shifted = pd.DataFrame({"kp_bin": np.roll(h.kp_bin.values, int(k) * 168)}, index=h.index)
        ce = constraint_enrichment(shifted, lbas)
        sel = ce[ce.binding_hours_storm >= min_hours]
        enr = sel[sel.rr_lo > 1]
        rows.append({"shift_weeks": int(k), "n_selected": len(sel), "n_enriched": len(enr),
                     "n_enriched_north": int((enr.region == "север").sum()),
                     "median_log_rr": float(np.log(sel.rr).median()) if len(sel) else np.nan})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="пересчитать скачки по узлам заново")
    args = ap.parse_args()
    lbas = lba_table()
    kpb = kp_hourly()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    if args.rebuild or not (OUT / "lba_hour_spikes.parquet").exists():
        print("Этап A: скачки перегрузки по узлам")
        lh, ns = build_spikes(lbas)
    else:
        lh = pd.read_parquet(OUT / "lba_hour_spikes.parquet")
        ns = pd.read_parquet(OUT / "node_spike_hours.parquet")
    lh = lh.join(lbas[["state", "geomag_lat", "region"]], on="lba")

    # 1. Регионы: буря G2+ против quiet и доза–ответ
    rows = []
    for label, storm in [("G2+", STORM), ("G1", ("G1",)), ("G2", ("G2",)), ("G3", ("G3",)), ("G4+", ("G4+",))]:
        for reg, (rr, lo, hi, a) in region_rr(lh, kpb, storm).items():
            rows.append({"активность": label, "регион": reg, "RR": rr, "ДИ95_низ": lo, "ДИ95_верх": hi,
                         "скачков_в_бурю": a})
    reg = pd.DataFrame(rows)
    reg.to_csv(OUT / "region_rr.csv", index=False, float_format="%.3f")
    print("\nОтношение частот скачков перегрузки (буря / quiet, MH по месяцу и времени суток):")
    print(reg.round(3).to_string(index=False))

    # 2. Перестановочный тест: факт против сдвинутых рядов Kp
    perm = permutation_test(lh, kpb)
    perm.to_csv(OUT / "permutation.csv", index=False, float_format="%.4f")
    obs, null = perm.iloc[0], perm.iloc[1:].dropna()
    print(f"\nПерестановочный тест ({len(null)} сдвигов). p — доля сдвигов со статистикой ≥ факта:")
    for col in ["logRR_север", "logRR_середина", "logRR_юг", "diff_north_south"]:
        p_val = (np.sum(null[col] >= obs[col]) + 1) / (len(null) + 1)
        print(f"  {col:18s} факт {obs[col]:+.3f}  медиана null {null[col].median():+.3f}  p = {p_val:.3f}")
    stat = obs["diff_north_south"]
    p = (np.sum(null["diff_north_south"] >= stat) + 1) / (len(null) + 1)
    null = null["diff_north_south"].values

    # 3. По LBA
    lba_rows = []
    for lba, g in lh.groupby("lba"):
        rr, lo, hi, a = region_rr(g.assign(region=lba), kpb)[lba]
        lba_rows.append({"lba": lba, "state": lbas.state[lba], "geomag_lat": lbas.geomag_lat[lba],
                         "region": lbas.region[lba], "nodes": int(g.n_nodes.max()), "RR": rr,
                         "ДИ95_низ": lo, "ДИ95_верх": hi, "скачков_в_бурю": a})
    lba_rr = pd.DataFrame(lba_rows).sort_values("geomag_lat", ascending=False)
    lba_rr.to_csv(OUT / "lba_rr.csv", index=False, float_format="%.3f")

    # 4. Устойчивость: без каждой сильной бури по очереди (часы ±3 сут вокруг минимума Dst)
    cat = pd.read_csv(PROC / "storm_catalog.csv", parse_dates=["dst_min_time"])
    cat = cat[(cat.dst_min <= -100) & (cat.dst_min_time >= lh.time_utc.min())]
    loo = []
    for t in cat.dst_min_time:
        keep = (lh.time_utc < t - pd.Timedelta(days=3)) | (lh.time_utc > t + pd.Timedelta(days=3))
        r = region_rr(lh[keep], kpb)
        loo.append({"исключена_буря": t, "RR_север": r["север"][0], "RR_юг": r["юг"][0]})
    loo = pd.DataFrame(loo)
    loo.to_csv(OUT / "leave_one_storm_out.csv", index=False, float_format="%.3f")
    print(f"\nБез одной бури: RR север от {loo.RR_север.min():.2f} до {loo.RR_север.max():.2f}, "
          f"юг от {loo.RR_юг.min():.2f} до {loo.RR_юг.max():.2f}")

    # 5. Ограничения
    ce = constraint_enrichment(kpb, lbas)
    ce.to_csv(OUT / "constraint_enrichment.csv", index=False, float_format="%.3f")
    top = ce[(ce.binding_hours_storm >= 10)].sort_values("rr", ascending=False)
    print(f"\nОграничений, связывающих ≥ 10 часов в бури G2+: {len(top)}")
    print(top.head(20)[["constraint_id", "name", "lba", "state", "region", "binding_hours_storm",
                        "binding_hours_quiet", "rr", "rr_lo"]].round(2).to_string(index=False))
    sig = top[top.rr_lo > 1]
    print("\nС ДИ выше 1 (наивно), по регионам:", sig.region.value_counts().to_dict(),
          "| все с ≥10 ч:", top.region.value_counts().to_dict())
    cn = constraint_null(kpb, lbas)
    cn.to_csv(OUT / "constraint_permutation.csv", index=False, float_format="%.4f")
    o, nl = cn.iloc[0], cn.iloc[1:]
    print(f"\nОграничения против null ({len(nl)} сдвигов Kp):")
    for col in ["n_selected", "n_enriched", "n_enriched_north", "median_log_rr"]:
        p_c = (np.sum(nl[col] >= o[col]) + 1) / (len(nl) + 1)
        print(f"  {col:17s} факт {o[col]:.2f}  null медиана {nl[col].median():.2f} "
              f"[5–95%: {nl[col].quantile(.05):.2f}–{nl[col].quantile(.95):.2f}]  p = {p_c:.3f}")

    # Графики
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    for reg_name, color in (("север", "#2b6cb0"), ("середина", "#718096"), ("юг", "#d69e2e")):
        s = reg[(reg["регион"] == reg_name) & (reg["активность"] != "G2+")]
        ax.errorbar(s["активность"], s.RR, yerr=[s.RR - s["ДИ95_низ"], s["ДИ95_верх"] - s.RR],
                    marker="o", capsize=3, label=reg_name, color=color)
    ax.axhline(1, color="#555", lw=0.8)
    ax.set_title("Частота скачков |MCC|: активность / quiet", fontsize=10)
    ax.set_ylabel("rate ratio (MH)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ok = lba_rr.dropna(subset=["RR"])
    ax.scatter(ok.geomag_lat, ok.RR, s=np.sqrt(ok.nodes) * 6, c=ok.region.map(
        {"север": "#2b6cb0", "середина": "#718096", "юг": "#d69e2e"}), alpha=0.8)
    for r in ok.itertuples():
        ax.annotate(r.lba, (r.geomag_lat, r.RR), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax.axhline(1, color="#555", lw=0.8)
    ax.set_xlabel("геомагнитная широта штата, °")
    ax.set_title("RR (G2+ / quiet) по зонам LBA", fontsize=10)
    ax = axes[2]
    ax.hist(null, bins=30, color="#a0aec0")
    ax.axvline(stat, color="#c53030", lw=2, label=f"факт = {stat:.2f}, p = {p:.2f}")
    ax.set_title("Перестановочный тест: log RR север − юг", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle("MISO, 2023–2026: скачки компоненты перегрузки в узлах при геомагнитной активности", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "node_analysis.png", dpi=150)
    print(f"График: {FIG / 'node_analysis.png'}")


if __name__ == "__main__":
    main()
