"""Шаг 12: погода и нагрузка — главный конфаундер (см. docs/03 и docs/05: январь 2026, октябрь 2024).

Источники, оба без ключа:
  * Температура: METAR/ASOS аэропортов, Iowa Environmental Mesonet
    (https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py), плановые часовые сводки (report_type=3).
    Температура зоны = среднее 3 ближайших аэропортов в радиусе 300 км с весами 1/d².
  * Нагрузка и выработка: EIA‑930 (https://www.eia.gov/electricity/gridmonitor/), полугодовые файлы
    BALANCE (по операторам: спрос, ветер, солнце) и SUBREGION (MISO — по местным зонам ресурсов LRZ,
    CAISO — PGAE, SCE, SDGE, VEA). Время EIA — конец часа; переводим в начало часа UTC, как в ценах.
Соответствие ценовых зон и зон нагрузки: MISO LBA → подрегион MISO в EIA‑930; узел CAISO+WEIM → BA EIA.

Выход: data/raw/asos/<STATION>_<YYYY>.csv, data/raw/eia930/*.csv
       data/processed/weather_load/temp_zone_hour.parquet   (market, zone, time_utc, temp_c)
       data/processed/weather_load/load_zone_hour.parquet   (market, zone, time_utc, load_mw)
       data/processed/weather_load/ba_hour.parquet          (ba, time_utc, demand, wind, solar)
Температура — с 2005 (ASOS_YEARS), нагрузка MISO — с 2013 (архив MISO), EIA‑930 — с 2023.
Запуск: python src/12_weather_load.py
"""
import datetime as dt
import io
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "weather_load"
USER_AGENT = "geomag-lmp-research/0.1 (academic research script)"
YEARS = [2023, 2024, 2025, 2026]                 # EIA‑930: только период основного анализа
ASOS_YEARS = list(range(2005, 2027))             # температура: с начала рынка MISO (04.2005)
MISO_HIST_YEARS = range(2013, 2023)              # фактическая нагрузка MISO по LRZ из архива MISO (с 2013)
LRZ_CODE = {"LRZ1": "0001", "LRZ2_7": "0027", "LRZ3_5": "0035", "LRZ4": "0004", "LRZ6": "0006", "LRZ8_9_10": "8910",
            "LRZ8_9": "8910"}   # до выделения LRZ10 (2013) юг назывался LRZ8_9

import importlib.util, sys   # координаты зон — из шага 9
_spec = importlib.util.spec_from_file_location("mag09", ROOT / "src" / "09_magnetometers.py")
mag09 = importlib.util.module_from_spec(_spec); sys.modules["mag09"] = mag09; _spec.loader.exec_module(mag09)

# Аэропорты с длинными рядами METAR вокруг MISO и запада (коды IEM без «K»)
AIRPORTS = (
    "BIS FAR GFK MOT DLH INL STC MSP RST LSE EAU GRB MSN MKE AUW MQT IMT CMX DTW GRR LAN TVC "
    "DSM CID DBQ ALO MLI ORD RFD PIA SPI CMI IND FWA SBN EVV SDF OWB STL COU MCI SGF LIT TXK "
    "JAN MEI GPT MSY BTR LFT LCH SHV AEX MLU "
    "SEA BLI OLM GEG YKM PSC PDX EUG MFR RDM PDT DLS BOI PIH HLN MSO GTF BIL BZN SLC LAS RNO "
    "PHX TUS IGM ABQ ELP SMF SFO SJC FAT MOD BFL LAX BUR ONT SAN PSP IPL EED"
).split()

# MISO LBA → подрегион MISO в EIA‑930 (местные зоны ресурсов): 0001 LRZ1 (MN, ND, запад WI),
# 0027 LRZ2+7 (WI, UP, MI), 0035 LRZ3+5 (IA, MO), 0004 LRZ4 (IL), 0006 LRZ6 (IN, KY), 8910 LRZ8–10 (юг)
MISO_LRZ = {
    "0001": "MDU MP SMP GRE OTP NSP DPC",
    "0027": "ALTE WPS WEC MGE GLH UPPC MIUP DECO CONS",
    "0035": "MEC ALTW MPW CWLD AMMO WR",
    "0004": "AMIL CWLP SIPC CE",
    "0006": "IPL NIPS SIGE HE CIN BREC HMPL",
    "8910": "EAI SME EMBA LEPA CSWS CLEC EES LAFA LAGN",
}
LBA_LOADZONE = {lba: z for z, s in MISO_LRZ.items() for lba in s.split()}
# Узел CAISO+WEIM → (BA, подрегион или ""). AVRN — только генерация, нагрузки нет.
CAISO_LOADZONE = {
    "TH_NP15_GEN-APND": ("CISO", "PGAE"), "TH_SP15_GEN-APND": ("CISO", "SCE"), "TH_ZP26_GEN-APND": ("CISO", "PGAE"),
    "DLAP_PGAE-APND": ("CISO", "PGAE"), "DLAP_SCE-APND": ("CISO", "SCE"), "DLAP_SDGE-APND": ("CISO", "SDGE"),
    "DLAP_VEA-APND": ("CISO", "VEA"),
}
CAISO_LOADZONE.update({n: (n[5:-5].replace("LADWP", "LDWP"), "") for n in mag09.CAISO_COORDS
                       if n.startswith("ELAP_") and n != "ELAP_AVRN-APND"})


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.read()
        except (urllib.error.URLError, OSError) as e:
            err = e
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"{url}: {err}")


# ---------- температура ----------

def fetch_asos(station, year):
    dest = RAW / "asos" / f"{station}_{year}.csv"
    if dest.exists():
        return station, year, "есть"
    end = min(dt.date(year + 1, 1, 1), dt.date.today())
    params = [("station", station), ("data", "tmpf"), ("year1", year), ("month1", 1), ("day1", 1),
              ("year2", end.year), ("month2", end.month), ("day2", end.day), ("tz", "Etc/UTC"),
              ("format", "onlycomma"), ("latlon", "yes"), ("missing", "empty"), ("report_type", 3)]
    try:
        raw = get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urllib.parse.urlencode(params))
    except RuntimeError as e:
        return station, year, f"ошибка {e}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    time.sleep(1)
    n = raw.count(b"\n") - 1
    return station, year, f"{n} строк"


def station_hourly():
    frames = []
    for f in sorted((RAW / "asos").glob("*.csv")):
        d = pd.read_csv(f)
        if d.empty:
            continue
        frames.append(d)
    d = pd.concat(frames, ignore_index=True).dropna(subset=["tmpf"])
    d["time_utc"] = pd.to_datetime(d["valid"]).dt.floor("h")
    d["temp_c"] = (d.tmpf - 32) / 1.8
    d = d[d.temp_c.between(-50, 55)]
    coords = d.groupby("station")[["lat", "lon"]].median()
    h = d.groupby(["station", "time_utc"]).temp_c.mean().unstack("station")
    full = pd.date_range(h.index.min(), h.index.max(), freq="h")
    h = h.reindex(full).interpolate(limit=3, limit_area="inside")   # пропуски до 3 ч
    h.index.name = "time_utc"
    return h, coords


def zone_temps(h, coords, zones, market, k=3, max_km=300):
    out = []
    for z, (la, lo) in zones.items():
        dist = mag09.haversine_km(la, lo, coords.lat.values, coords.lon.values)
        near = pd.Series(dist, index=coords.index).nsmallest(k)
        near = near[near <= max_km]
        w = 1 / np.maximum(near, 10) ** 2
        v = h[near.index]
        t = (v * w).sum(1) / (v.notna() * w).sum(1).replace(0, np.nan)
        out.append(pd.DataFrame({"market": market, "zone": z, "time_utc": t.index, "temp_c": t.values.astype("float32"),
                                 "stations": " ".join(near.index)}))
    return pd.concat(out, ignore_index=True)


# ---------- нагрузка ----------

def eia_files():
    for y in YEARS:
        for half in ("Jan_Jun", "Jul_Dec"):
            if dt.date(y, 1 if half == "Jan_Jun" else 7, 1) <= dt.date.today():
                for kind in ("BALANCE", "SUBREGION"):
                    yield f"EIA930_{kind}_{y}_{half}.csv"


def fetch_eia(name):
    dest = RAW / "eia930" / name
    if dest.exists() and not name.startswith(f"EIA930_BALANCE_{dt.date.today().year}") \
            and not name.startswith(f"EIA930_SUBREGION_{dt.date.today().year}"):
        return name, "есть"
    raw = get("https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/" + name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    return name, f"{len(raw) / 1e6:.0f} МБ"


def miso_hist_load():
    """Архив MISO «Historical Forecasted and Actual Load» (YYYY12_dfal_HIST_xls.zip): ActualLoad по LRZ,
    MarketDay + HourEnding по EST. Зоны те же, что подрегионы MISO в EIA‑930 (LRZ_CODE)."""
    frames = []
    for y in MISO_HIST_YEARS:
        dest = RAW / "miso_load" / f"{y}12_dfal_HIST_xls.zip"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(get(f"https://docs.misoenergy.org/marketreports/{y}12_dfal_HIST_xls.zip"))
        with zipfile.ZipFile(dest) as z:
            x = pd.read_excel(io.BytesIO(z.read(z.namelist()[0])), header=None)
        hdr = x.index[x.iloc[:, 0].astype(str).str.strip() == "MarketDay"][0]
        d = x.iloc[hdr + 1:, :5].copy()
        d.columns = ["day", "he", "zone", "mtlf", "actual"]
        d = d[d.day.astype(str).str.strip() != "MarketDay"]   # в некоторых годах заголовок повторяется
        d = d[d.zone.astype(str).str.strip() != "MISO"].dropna(subset=["day", "he", "actual"])   # MISO — итог по рынку
        d["sub"] = d.zone.astype(str).str.strip().map(LRZ_CODE)
        unknown = sorted(set(d.zone[d["sub"].isna()].astype(str)))
        if unknown:
            print(f"  нагрузка MISO {y}: неизвестные зоны {unknown}", flush=True)
        d["time_utc"] = pd.to_datetime(d.day) + pd.to_timedelta(pd.to_numeric(d.he) - 1, unit="h") + pd.Timedelta(hours=5)
        frames.append(d.dropna(subset=["sub"])[["sub", "time_utc"]].assign(
            ba="MISO", demand=pd.to_numeric(d.actual, errors="coerce")))
    return pd.concat(frames, ignore_index=True).drop_duplicates(["sub", "time_utc"])


def utc_start(s):
    return pd.to_datetime(s, format="%m/%d/%Y %I:%M:%S %p") - pd.Timedelta(hours=1)


def load_eia():
    bas = {"MISO", "CISO"} | {ba for ba, _ in CAISO_LOADZONE.values()}
    bal, sub = [], []
    for f in sorted((RAW / "eia930").glob("EIA930_BALANCE_*.csv")):
        # до 07.2024 колонки «… from Wind», позже — «… without / with Integrated Battery Storage»: суммируем
        def src(c, fuel):
            return c.startswith(f"Net Generation (MW) from {fuel}") and "(Imputed)" not in c and "(Adjusted)" not in c
        d = pd.read_csv(f, thousands=",", low_memory=False,
                        usecols=lambda c: c in ("Balancing Authority", "UTC Time at End of Hour", "Demand (MW)")
                        or src(c, "Wind") or src(c, "Solar"))
        d = d[d["Balancing Authority"].isin(bas)]
        bal.append(pd.DataFrame({
            "ba": d["Balancing Authority"], "t_end": d["UTC Time at End of Hour"], "demand": d["Demand (MW)"],
            "wind": d[[c for c in d if src(c, "Wind")]].sum(axis=1, min_count=1),
            "solar": d[[c for c in d if src(c, "Solar")]].sum(axis=1, min_count=1)}))
    for f in sorted((RAW / "eia930").glob("EIA930_SUBREGION_*.csv")):
        d = pd.read_csv(f, usecols=["Balancing Authority", "Sub-Region", "UTC Time at End of Hour", "Demand (MW)"],
                        thousands=",", dtype={"Sub-Region": str}, low_memory=False)
        d = d.rename(columns={"Balancing Authority": "ba", "Sub-Region": "sub", "UTC Time at End of Hour": "t_end",
                              "Demand (MW)": "demand"})   # usecols сохраняет порядок файла, не списка
        sub.append(d[d.ba.isin(["MISO", "CISO"])])
    bal = pd.concat(bal, ignore_index=True)
    sub = pd.concat(sub, ignore_index=True)
    for d in (bal, sub):
        d["time_utc"] = utc_start(d.pop("t_end"))
    bal = bal.drop_duplicates(["ba", "time_utc"], keep="last")
    sub = sub.drop_duplicates(["ba", "sub", "time_utc"], keep="last")
    return bal, sub


def clean_load(s):
    """Нагрузка ≤ 0 и выбросы (> 3× медианы за месяц) — ошибки отчётности EIA‑930, ставим NaN."""
    med = s.groupby(s.index.to_period("M")).transform("median")
    return s.where((s > 0) & (s < 3 * med) & (s > med / 3))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("EIA‑930:", flush=True)
    for name in eia_files():
        print("  ", *fetch_eia(name), flush=True)

    print(f"ASOS: {len(AIRPORTS)} аэропортов × {len(ASOS_YEARS)} лет", flush=True)
    jobs = [(s, y) for s in AIRPORTS for y in ASOS_YEARS]
    with ThreadPoolExecutor(2) as ex:   # 2 параллельных запроса — щадящая нагрузка на IEM
        for st, y, msg in ex.map(lambda j: fetch_asos(*j), jobs):
            if msg != "есть":
                print(f"  {st} {y}: {msg}", flush=True)

    h, coords = station_hourly()
    print(f"\nСтанций с данными: {h.shape[1]}, часов {h.shape[0]}")
    t = pd.concat([zone_temps(h, coords, mag09.LBA_COORDS, "MISO"),
                   zone_temps(h, coords, mag09.CAISO_COORDS, "CAISO+WEIM")], ignore_index=True)
    t.to_parquet(OUT / "temp_zone_hour.parquet", compression="zstd", index=False)
    print(t.groupby(["market", "zone"]).agg(stations=("stations", "first"), cover=("temp_c", lambda x: x.notna().mean()))
          .round(3).to_string())

    bal, sub = load_eia()
    print("\nBA в EIA‑930:", sorted(bal.ba.unique()))
    print("Подрегионы:", sorted((sub.ba + ":" + sub["sub"]).unique()))
    bal.to_parquet(OUT / "ba_hour.parquet", compression="zstd", index=False)
    hist = miso_hist_load()   # MISO 2013–2022 из архива MISO; с 2023 — EIA‑930, как в основном анализе
    sub = pd.concat([hist[hist.time_utc < sub.time_utc[sub.ba == "MISO"].min()], sub], ignore_index=True)
    loads = []
    for lba, z in LBA_LOADZONE.items():
        s = sub[(sub.ba == "MISO") & (sub["sub"] == z)].set_index("time_utc").demand.sort_index()
        loads.append(pd.DataFrame({"market": "MISO", "zone": lba, "load_zone": z, "load_mw": clean_load(s)}))
    for node, (ba, sb) in CAISO_LOADZONE.items():
        src = sub[(sub.ba == ba) & (sub["sub"] == sb)] if sb else bal[bal.ba == ba]
        s = src.set_index("time_utc").demand.sort_index()
        loads.append(pd.DataFrame({"market": "CAISO+WEIM", "zone": node, "load_zone": f"{ba}:{sb}" if sb else ba,
                                   "load_mw": clean_load(s)}))
    L = pd.concat(loads).reset_index()
    L.to_parquet(OUT / "load_zone_hour.parquet", compression="zstd", index=False)
    print("\nНагрузка: покрытие и медиана по годам (MISO)")
    m = L[L.market == "MISO"].drop_duplicates(["load_zone", "time_utc"])
    print(m.groupby([m.time_utc.dt.year, "load_zone"]).load_mw.median().unstack().round(0).to_string())


if __name__ == "__main__":
    main()
