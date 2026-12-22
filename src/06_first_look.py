"""Шаг 6: первичный описательный анализ — реагируют ли цены MISO на сильные бури (север против юга).

Дизайн (event study, описательный, НЕ причинный вывод):
  * события — бури с Dst ≤ −100 нТл (storm_catalog.csv), окно W = [начало бури, восстановление Dst > −30];
  * база B — те же часы на 7 суток раньше и позже (W ∓ 168 ч), часы других бурь исключаются;
  * группы внутри одного рынка (одинаковые правила): север — геомагн. широта ≥ 53°, юг — < 44°
    MISO: север MN, WI, ND, MI; юг LA, MS, AR.   CAISO+WEIM: север WA, MT; юг AZ, NM, CA;
  * эффект события = среднее по W − среднее по B для каждой метрики; «разность разностей» = север − юг.
Метрики: rt_mcc_absmax (макс. |компонента перегрузки| по узлам штата), rt_lmp_max (максимум LMP за час),
rt_da_spread (RT − DA), spike_rt — доля часов, где средняя RT LMP выше скользящего 99-го перцентиля
штата за 30 суток; только MISO — bc_abs_sum (сумма |теневых цен| связывающих ограничений в ветвях штата).

Выход: data/processed/first_look_events.csv, docs/fig/first_look.png
Запуск: python src/06_first_look.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "docs" / "fig"
GROUPS = {"MISO": (["MN", "WI", "ND", "MI"], ["LA", "MS", "AR"]),
          "CAISO+WEIM": (["WA", "MT"], ["AZ", "NM", "CA"])}
METRICS = ["rt_mcc_absmax", "rt_lmp_max", "rt_da_spread", "spike_rt", "bc_abs_sum"]
LABELS = {"rt_mcc_absmax": "max |MCC|, $/МВт·ч", "rt_lmp_max": "max LMP за час, $/МВт·ч",
          "rt_da_spread": "RT − DA, $/МВт·ч", "spike_rt": "доля ценовых пиков",
          "bc_abs_sum": "Σ|теневых цен| (MISO), $/МВт·ч"}


def add_metrics(p):
    p = p.sort_values(["state", "time_utc"]).copy()
    thr = (p.groupby("state")["rt_lmp_mean"]
             .transform(lambda s: s.shift(1).rolling(720, min_periods=240).quantile(0.99)))
    p["spike_rt"] = (p["rt_lmp_mean"] > thr).astype(float)
    p.loc[thr.isna(), "spike_rt"] = np.nan
    return p


def group_series(p, market, states):
    g = p[(p.market == market) & p.state.isin(states)].groupby("time_utc")
    return g[[m for m in METRICS if m in p]].mean(), g["storm_any"].max()


def event_table(p, cat):
    """Строка на (бурю, рынок): эффекты для севера и юга и их разность."""
    rows = []
    for market, (north, south) in GROUPS.items():
        if not (p.market == market).any():
            continue
        series = {"north": group_series(p, market, north), "south": group_series(p, market, south)}
        for r in cat.itertuples():
            end = r.recovery_time if pd.notna(r.recovery_time) else r.dst_min_time + pd.Timedelta(hours=24)
            w = pd.date_range(r.onset_time, end, freq="h")
            rec = {"market": market, "dst_min_time": r.dst_min_time, "dst_min": r.dst_min,
                   "dst_class": r.dst_class, "kp_max": r.kp_max_gfz, "hours": len(w)}
            for name, (m, stormy) in series.items():
                base_idx = (w - pd.Timedelta(hours=168)).append(w + pd.Timedelta(hours=168))
                base = m.reindex(base_idx)
                base = base[~stormy.reindex(base_idx).astype("boolean").fillna(True).to_numpy(bool)]
                in_w = m.reindex(w)
                for k in m.columns:
                    rec[f"{name}_{k}_effect"] = in_w[k].mean() - base[k].mean()
            for k in METRICS:
                if f"north_{k}_effect" in rec:
                    rec[f"did_{k}"] = rec[f"north_{k}_effect"] - rec[f"south_{k}_effect"]
            rows.append(rec)
    return pd.DataFrame(rows)


def main():
    p = add_metrics(pd.read_parquet(PROC / "panel_state_hour.parquet"))
    t0, t1 = p.time_utc.min(), p.time_utc.max()
    cat = pd.read_csv(PROC / "storm_catalog.csv", parse_dates=["onset_time", "dst_min_time", "recovery_time"])
    cat = cat[(cat.dst_min <= -100) & (cat.onset_time >= t0 + pd.Timedelta(days=8)) & (cat.dst_min_time <= t1)]
    ev = event_table(p, cat)
    ev.to_csv(PROC / "first_look_events.csv", index=False, float_format="%.3f")

    print(f"Бурь (Dst ≤ −100) в периоде цен: {len(cat)}")
    out = []
    for market, e in ev.groupby("market"):
        for k in METRICS:
            if f"did_{k}" not in e or e[f"did_{k}"].isna().all():
                continue
            out.append({"рынок": market, "метрика": k,
                        "север: буря − база": e[f"north_{k}_effect"].median(),
                        "юг: буря − база": e[f"south_{k}_effect"].median(),
                        "север − юг": e[f"did_{k}"].median(),
                        "доля бурь, где север > юг": (e[f"did_{k}"] > 0).mean(),
                        "бурь": e[f"did_{k}"].notna().sum()})
    summary = pd.DataFrame(out)
    print("Медианы по бурям:")
    print(summary.round(3).to_string(index=False))
    summary.to_csv(PROC / "first_look_summary.csv", index=False, float_format="%.4f")

    FIG.mkdir(parents=True, exist_ok=True)
    plot = ["rt_mcc_absmax", "rt_lmp_max", "rt_da_spread", "spike_rt"]
    markets = list(ev.market.unique())
    fig, axes = plt.subplots(len(plot), len(markets), figsize=(max(10, 6.5 * len(markets)), 2.6 * len(plot)), squeeze=False)
    for j, market in enumerate(markets):
        e = ev[ev.market == market].reset_index(drop=True)
        north, south = GROUPS[market]
        x = np.arange(len(e))
        for i, k in enumerate(plot):
            ax = axes[i, j]
            ax.bar(x - 0.2, e[f"north_{k}_effect"], 0.4, label="север: " + ", ".join(north), color="#2b6cb0")
            ax.bar(x + 0.2, e[f"south_{k}_effect"], 0.4, label="юг: " + ", ".join(south), color="#d69e2e")
            ax.axhline(0, color="#555", lw=0.8)
            ax.set_title(f"{market} — {LABELS[k]}", fontsize=9)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{d:%y-%m-%d} ({v:.0f})" for d, v in zip(e.dst_min_time, e.dst_min)],
                               fontsize=5.5, rotation=90)
            ax.grid(axis="y", alpha=0.3)
        axes[0, j].legend(fontsize=7)
    fig.suptitle("Сильные бури (Dst ≤ −100): метрика в окне бури минус те же часы ±7 суток\n"
                 "подпись: дата минимума Dst (Dst, нТл)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "first_look.png", dpi=150)
    print(f"График: {FIG / 'first_look.png'}")


if __name__ == "__main__":
    main()
