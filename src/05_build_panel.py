"""Шаг 5: панель «штат × час» по всем скачанным рынкам, сведённая с космической погодой и каталогом бурь.

Вход:  data/processed/miso/{rt_lmp,da_lmp,rt_bc}/…   (src/03_miso_prices.py)
       data/processed/caiso/{rt_hourly,da_hourly}/…  (src/07_caiso_weim_prices.py), если есть
       data/processed/omni2_hourly.csv, kp_gfz_3h.csv, storm_catalog.csv (src/01_space_weather_catalog.py)
Выход: data/processed/panel_state_hour.parquet

Общие метрики по штату и часу:
  rt_lmp_mean, rt_lmp_max, rt_mcc_mean, rt_mcc_absmax, da_lmp_mean, rt_da_spread
  MISO: узлы Loadzone и Gennode, штат — по префиксу LBA; rt_lmp_max — максимум по узлам часовых LMP.
  CAISO+WEIM: агрегированные узлы ELAP/DLAP; rt_lmp_max — максимум 5‑мин LMP за час.
Только MISO: rt_lmp_p95 (95‑й перцентиль по узлам), hub_rt_lmp/hub_rt_mcc (хаб штата),
  bc_n, bc_abs_sum, bc_abs_max — связывающие ограничения RT в ветвях штата (за час).
Космическая погода (одинакова для всех штатов в этот час): Dst, Kp (GFZ), Bz_gsm, V_sw, P_dyn, E_y, AE, AL
Метки бурь: storm_any (от начала до восстановления бури с Dst ≤ −50), storm_strong (то же, Dst ≤ −100)

Запуск: python src/05_build_panel.py [--markets MISO,CAISO]
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MISO = PROC / "miso"
CAISO = PROC / "caiso"

# Геомагнитная широта центра штата, дипольное приближение (полюс ≈ 80.8° с.ш., 72.7° з.д.)
GEOMAG_LAT = {
    "ND": 55.4, "MN": 54.7, "MT": 54.0, "WI": 53.3, "MI": 53.2, "WA": 53.1, "ID": 50.9, "IA": 50.6,
    "WY": 50.3, "OR": 49.6, "IL": 48.8, "IN": 48.8, "MO": 47.0, "CO": 46.5, "KY": 46.4, "UT": 46.2,
    "NV": 45.6, "AR": 43.5, "CA": 43.2, "NM": 41.9, "MS": 41.4, "AZ": 41.2, "LA": 39.6, "TX": 39.6,
}


# ---------- MISO ----------

def lba_state_map():
    t = pd.read_csv(MISO / "miso_lba_states.csv", keep_default_na=False)
    lba = t[t.confidence.isin(["high", "mixed", "?"])].set_index("lba")["state"].to_dict()
    hubs = t[t.confidence == "hub"].set_index("lba")["state"].to_dict()
    return lba, hubs


def agg_lmp_day(path, lba2state, hubs, prefix):
    d = pd.read_parquet(path)
    d["node"] = d["node"].astype(str)
    hub = d[d.node.isin(hubs)].copy()
    hub["state"] = hub.node.map(hubs)
    d = d[d["type"].astype(str).isin(["Loadzone", "Gennode"])]
    d["state"] = d.node.str.split(".").str[0].map(lba2state)
    d = d.dropna(subset=["state"])
    d["abs_mcc"] = d["mcc"].abs()
    gb = d.groupby(["state", "time_utc"], observed=True)
    g = gb.agg(lmp_mean=("lmp", "mean"), lmp_max=("lmp", "max"),
               mcc_mean=("mcc", "mean"), mcc_absmax=("abs_mcc", "max"))
    g.insert(1, "lmp_p95", gb["lmp"].quantile(0.95))
    g.columns = [f"{prefix}_{c}" for c in g.columns]
    if prefix == "rt" and len(hub):
        h = hub.groupby(["state", "time_utc"]).agg(hub_rt_lmp=("lmp", "mean"), hub_rt_mcc=("mcc", "mean"))
        g = g.join(h, how="left")
    return g


def load_miso_lmp(kind, lba2state, hubs):
    files = sorted((MISO / kind).rglob("*.parquet"))
    # окончательный файл дня важнее предварительного
    finals = {f.stem for f in files if not f.stem.endswith("_prelim")}
    files = [f for f in files if not (f.stem.endswith("_prelim") and f.stem[:8] in finals)]
    return pd.concat([agg_lmp_day(f, lba2state, hubs, kind[:2]) for f in files])


def load_miso_bc(lba2state):
    files = sorted((MISO / "rt_bc").rglob("*.parquet"))
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d["state"] = d["lba"].map(lba2state)
    d = d.dropna(subset=["state"])
    d["hour"] = d["time_utc"].dt.floor("h")
    d["abs_sp"] = d["shadow_price"].abs()
    g = d.groupby(["state", "hour"]).agg(bc_n=("constraint_id", "nunique"),
                                         bc_abs_sum=("abs_sp", "sum"), bc_abs_max=("abs_sp", "max"))
    g.index.names = ["state", "time_utc"]
    return g


def miso_panel():
    lba2state, hubs = lba_state_map()
    p = load_miso_lmp("rt_lmp", lba2state, hubs).join(load_miso_lmp("da_lmp", lba2state, hubs), how="left")
    p = p.join(load_miso_bc(lba2state), how="left")
    p[["bc_n", "bc_abs_sum", "bc_abs_max"]] = p[["bc_n", "bc_abs_sum", "bc_abs_max"]].fillna(0)
    p = p.drop(columns=["da_lmp_p95", "da_lmp_max", "da_mcc_absmax"], errors="ignore")
    p = p.reset_index()
    p["market"] = "MISO"
    return p


# ---------- CAISO + WEIM ----------

def caiso_panel():
    if not (CAISO / "rt_hourly").exists():
        return pd.DataFrame()
    states = pd.read_csv(CAISO / "caiso_node_states.csv", keep_default_na=False)
    node2state = states[states.state != ""].set_index("node")["state"].to_dict()

    def load(kind):
        d = pd.concat([pd.read_parquet(f) for f in sorted((CAISO / kind).glob("*.parquet"))], ignore_index=True)
        d["state"] = d["node"].astype(str).map(node2state)
        d = d.dropna(subset=["state"]).drop_duplicates(["node", "time_utc"])
        d["abs_mcc"] = d["mcc"].abs()
        return d

    rt = load("rt_hourly")
    g = rt.groupby(["state", "time_utc"]).agg(rt_lmp_mean=("lmp", "mean"), rt_lmp_max=("lmp_max", "max"),
                                              rt_mcc_mean=("mcc", "mean"), rt_mcc_absmax=("abs_mcc", "max"))
    da = load("da_hourly").groupby(["state", "time_utc"]).agg(da_lmp_mean=("lmp", "mean"),
                                                             da_mcc_mean=("mcc", "mean"))
    p = g.join(da, how="left").reset_index()
    p["market"] = "CAISO+WEIM"
    return p


# ---------- космическая погода ----------

def space_weather():
    omni = pd.read_csv(PROC / "omni2_hourly.csv", parse_dates=["time"]).set_index("time")
    sw = omni[["Dst", "Bz_gsm", "V_sw", "P_dyn", "E_y", "AE", "AL"]].copy()
    kp = pd.read_csv(PROC / "kp_gfz_3h.csv", parse_dates=["time"]).set_index("time")["Kp"]
    sw["Kp"] = kp.reindex(sw.index, method="ffill", limit=2)
    cat = pd.read_csv(PROC / "storm_catalog.csv", parse_dates=["onset_time", "dst_min_time", "recovery_time"])
    sw["storm_any"] = False
    sw["storm_strong"] = False
    for r in cat.itertuples():
        end = r.recovery_time if pd.notna(r.recovery_time) else r.dst_min_time + pd.Timedelta(hours=24)
        sw.loc[r.onset_time:end, "storm_any"] = True
        if r.dst_min <= -100:
            sw.loc[r.onset_time:end, "storm_strong"] = True
    sw.index.name = "time_utc"
    return sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", default="MISO,CAISO", help="какие рынки включить в панель")
    markets = ap.parse_args().markets.split(",")
    builders = {"MISO": miso_panel, "CAISO": caiso_panel}
    parts = [p for p in (builders[m]() for m in markets) if len(p)]
    panel = pd.concat(parts, ignore_index=True)
    panel["rt_da_spread"] = panel["rt_lmp_mean"] - panel["da_lmp_mean"]
    panel["geomag_lat"] = panel["state"].map(GEOMAG_LAT)
    panel = panel.merge(space_weather().reset_index(), on="time_utc", how="left")
    panel = panel.sort_values(["market", "state", "time_utc"])
    panel.to_parquet(PROC / "panel_state_hour.parquet", compression="zstd", index=False)

    print(f"Панель: {len(panel):,} строк, {panel.state.nunique()} штатов, "
          f"{panel.time_utc.min()} … {panel.time_utc.max()}")
    print(panel.groupby("market").state.unique().to_string())
    print(f"Доля часов в буре: любые {panel.storm_any.mean():.2%}, сильные {panel.storm_strong.mean():.2%}")
    s = panel.groupby(["market", "state", "storm_strong"])[["rt_lmp_mean", "rt_mcc_absmax", "rt_da_spread"]].median()
    print("\nМедианы: спокойные часы (False) против сильных бурь (True)")
    print(s.round(2).to_string())


if __name__ == "__main__":
    main()
