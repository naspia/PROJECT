"""Шаг 11: запад (CAISO+WEIM) — та же проверка, что для MISO в шагах 8 и 10.

Единица — агрегированный узел OASIS (точка нагрузки зоны WEIM ELAP_*, DLAP_* и хабы TH_* CAISO), 28 узлов
в 10 штатах, 01.08.2023 → 10.2026 (глубже OASIS не хранит). Цены RT 5‑мин, сведены в часы (src/07).
  * Скачок перегрузки — час, когда |MCC| (среднее за час) выше 99‑го перцентиля узла за месяц и выше 5 $/МВт·ч,
    как в MISO. У зон WEIM MCC отражает в основном перегрузку переточных связей между зонами.
  * Метод A: Kp, буря G2+ против quiet, отношение частот Мантеля–Хензеля (месяц × 6 ч),
    север WA, MT против юга AZ, NM, CA; перестановочный тест сдвигом ряда Kp на целое число недель.
  * Метод B: удар dH/dt по узлу (IDW по станциям MEA, VIC, NEW, FRN, TUC, BOU; src/09), Пуассон с эффектами
    часа и узла × месяца [× блока суток], перестановки карты удара. Функции — из src/08 и src/10.
Вход:  data/processed/caiso/rt_hourly/…, data/processed/caiso_node_exposure.parquet
Выход: data/processed/west_analysis/*.csv, docs/fig/west_analysis.png
Запуск: python src/11_west_analysis.py [--shifts 150]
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
CAISO = PROC / "caiso"
OUT = PROC / "west_analysis"
FIG = ROOT / "docs" / "fig"


def _load(name, file):
    """Скрипты шагов начинаются с цифры и не импортируются обычным import; регистрация в sys.modules
    нужна, чтобы процессы multiprocessing (spawn на macOS) нашли функции по имени модуля."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


node08 = _load("node08", "08_node_analysis.py")
mag09 = _load("mag09", "09_magnetometers.py")
exp10 = _load("exposure10", "10_exposure_analysis.py")

NORTH, SOUTH = ("WA", "MT"), ("AZ", "NM", "CA")
MIN_MCC = node08.MIN_MCC


def node_table():
    t = pd.read_csv(CAISO / "caiso_node_states.csv", keep_default_na=False)
    t = t[(t.confidence != "foreign") & t.node.isin(mag09.CAISO_COORDS)].copy()
    t["geomag_lat"] = [mag09.geomag_lat(*mag09.CAISO_COORDS[n]) for n in t.node]
    t["region"] = np.where(t.state.isin(NORTH), "север", np.where(t.state.isin(SOUTH), "юг", "середина"))
    return t.set_index("node")


def build_spikes(nodes):
    d = pd.concat([pd.read_parquet(f, columns=["node", "time_utc", "mcc"])
                   for f in sorted((CAISO / "rt_hourly").glob("*.parquet"))], ignore_index=True)
    d["node"] = d["node"].astype(str)
    d = d[d.node.isin(nodes.index)].drop_duplicates(["node", "time_utc"]).dropna(subset=["mcc"])
    d["amcc"] = d.mcc.abs()
    d["ym"] = d.time_utc.dt.to_period("M")
    thr = d.groupby(["node", "ym"]).amcc.transform(lambda s: s.quantile(0.99)).clip(lower=MIN_MCC)
    d["n_spikes"] = (d.amcc > thr).astype(int)
    d["n_nodes"] = 1
    return d[["node", "time_utc", "n_spikes", "n_nodes"]].rename(columns={"node": "lba"})


def method_a(sp, nodes, kpb):
    lh = sp.join(nodes[["state", "geomag_lat", "region"]], on="lba")
    rows = []
    for label, storm in [("G2+", node08.STORM), ("G1", ("G1",)), ("G2", ("G2",)), ("G3", ("G3",)), ("G4+", ("G4+",))]:
        for reg, (rr, lo, hi, a) in node08.region_rr(lh, kpb, storm).items():
            rows.append({"активность": label, "регион": reg, "RR": rr, "ДИ95_низ": lo, "ДИ95_верх": hi,
                         "скачков_в_бурю": a})
    reg = pd.DataFrame(rows)
    reg.to_csv(OUT / "region_rr.csv", index=False, float_format="%.3f")
    print("Метод A. Отношение частот скачков (буря / quiet, MH по месяцу × 6 ч):")
    print(reg.round(3).to_string(index=False))

    perm = node08.permutation_test(lh, kpb)
    perm.to_csv(OUT / "permutation.csv", index=False, float_format="%.4f")
    obs, null = perm.iloc[0], perm.iloc[1:].dropna()
    prow = []
    for col in ["logRR_север", "logRR_середина", "logRR_юг", "diff_north_south"]:
        p_val = (np.sum(null[col] >= obs[col]) + 1) / (len(null) + 1)
        prow.append({"статистика": col, "факт": obs[col], "медиана_null": null[col].median(), "p_рост": p_val,
                     "сдвигов": len(null)})
    prow = pd.DataFrame(prow)
    prow.to_csv(OUT / "permutation_summary.csv", index=False, float_format="%.4f")
    print(f"\nПерестановочный тест ({len(null)} сдвигов Kp):")
    print(prow.round(3).to_string(index=False))

    node_rows = []
    for n, g in lh.groupby("lba"):
        rr, lo, hi, a = node08.region_rr(g.assign(region=n), kpb)[n]
        node_rows.append({"node": n, "state": nodes.state[n], "geomag_lat": nodes.geomag_lat[n],
                          "region": nodes.region[n], "RR": rr, "ДИ95_низ": lo, "ДИ95_верх": hi,
                          "скачков_в_бурю": a})
    nrr = pd.DataFrame(node_rows).sort_values("geomag_lat", ascending=False)
    nrr.to_csv(OUT / "node_rr.csv", index=False, float_format="%.3f")

    cat = pd.read_csv(PROC / "storm_catalog.csv", parse_dates=["dst_min_time"])
    cat = cat[(cat.dst_min <= -100) & (cat.dst_min_time >= lh.time_utc.min())]
    loo = []
    for t in cat.dst_min_time:
        keep = (lh.time_utc < t - pd.Timedelta(days=3)) | (lh.time_utc > t + pd.Timedelta(days=3))
        r = node08.region_rr(lh[keep], kpb)
        loo.append({"исключена_буря": t, "RR_север": r["север"][0], "RR_юг": r["юг"][0]})
    loo = pd.DataFrame(loo)
    loo.to_csv(OUT / "leave_one_storm_out.csv", index=False, float_format="%.3f")
    print(f"\nБез одной бури ({len(loo)}): RR север {loo.RR_север.min():.2f}…{loo.RR_север.max():.2f}, "
          f"юг {loo.RR_юг.min():.2f}…{loo.RR_юг.max():.2f}")
    return nrr, perm


def method_b(sp, n_shifts):
    ex = pd.read_parquet(PROC / "caiso_node_exposure.parquet")
    results, null_base = [], None
    for col, label in (("dhdt_idw", "IDW"), ("dhdt_nearest", "ближайшая станция")):
        d = sp.merge(ex[["time_utc", "node", col]].rename(columns={"node": "lba", col: "dhdt"}),
                     on=["time_utc", "lba"], how="inner").assign(n_bc=0.0)
        arrs = exp10.to_arrays(d)
        if col == "dhdt_idw":
            x = arrs["X"][~np.isnan(arrs["X"])]
            print(f"\nМетод B. Узлов {len(arrs['lbas'])}, часов {len(arrs['hours'])}; узел-часов с dH/dt ≥ 30: "
                  f"{(x >= 30).sum()}, ≥ 100: {(x >= 100).sum()}, ≥ 300: {(x >= 300).sum()}", flush=True)
            specs = exp10.FE_SPECS.items()
        else:
            specs = [("зона×месяц", 1)]
        for spec, blocks in specs:
            for kind in ("log", "bins"):
                r, null = exp10.run(arrs, "O", kind, n_shifts if blocks == 1 and col == "dhdt_idw" else 100, blocks)
                if col == "dhdt_idw" and blocks == 1 and kind == "bins":
                    null_base = null
                r.insert(0, "вариант", f"{label}, {spec.replace('зона', 'узел')}")
                results.append(r)
                print(r.drop(columns=["зависимая"]).round(3).to_string(index=False), flush=True)
                pd.concat(results, ignore_index=True).to_csv(OUT / "exposure_effects.csv", index=False,
                                                             float_format="%.4f")
    return pd.concat(results, ignore_index=True), null_base


def plot(nrr, perm, res, null_b):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    col = {"север": "#2b6cb0", "середина": "#a0aec0", "юг": "#c05621"}
    ok = nrr.dropna(subset=["RR"])
    ax.scatter(ok.geomag_lat, ok.RR, c=ok.region.map(col), s=25)
    for _, r in ok.iterrows():
        ax.annotate(r.node.replace("ELAP_", "").replace("DLAP_", "").replace("-APND", "").replace("_GEN", ""),
                    (r.geomag_lat, r.RR), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax.axhline(1, color="#555", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("геомагнитная широта узла, °")
    ax.set_ylabel("RR скачков: G2+ / quiet")
    ax.set_title("Метод A: узлы (синий — WA, MT; оранжевый — AZ, NM, CA)", fontsize=9)

    ax = axes[1]
    null = perm.iloc[1:].diff_north_south.dropna()
    ax.hist(null, bins=30, color="#cbd5e0")
    ax.axvline(perm.iloc[0].diff_north_south, color="#c53030", lw=2, label="факт")
    ax.set_xlabel("log RR север − log RR юг")
    ax.set_title("Метод A: перестановочный тест (сдвиги Kp)", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[2]
    sub = res[(res["вариант"] == "IDW, узел×месяц") & res["регрессор"].str.startswith("dH/dt")]
    xs = np.arange(len(sub))
    ax.fill_between(xs, np.exp(np.quantile(null_b, .05, axis=0)), np.exp(np.quantile(null_b, .95, axis=0)),
                    color="#cbd5e0", label="случайные сдвиги удара (5–95%)")
    ax.plot(xs, sub["exp(β)"], "o-", color="#c53030", label="факт")
    ax.axhline(1, color="#555", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(sub["регрессор"].str.replace("dH/dt ", "") + "\nнТл/мин", fontsize=8)
    ax.set_ylabel("отношение частот к узлам с dH/dt < 10")
    ax.set_title("Метод B: доза–ответ, узел×месяц", fontsize=9)
    ax.legend(fontsize=8)
    fig.suptitle("CAISO+WEIM 08.2023–10.2026: скачки перегрузки в узлах при геомагнитной активности", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "west_analysis.png", dpi=150)
    print(f"\nГрафик: {FIG / 'west_analysis.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", type=int, default=150)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    nodes = node_table()
    sp = build_spikes(nodes)
    sp.to_parquet(OUT / "node_hour_spikes.parquet", index=False)
    print(f"Узлов {sp.lba.nunique()}, узел-часов {len(sp)}, скачков {sp.n_spikes.sum()} "
          f"({sp.n_spikes.mean():.2%})\n")
    nrr, perm = method_a(sp, nodes, node08.kp_hourly())
    res, null_b = method_b(sp, args.shifts)
    plot(nrr, perm, res, null_b)


if __name__ == "__main__":
    main()
