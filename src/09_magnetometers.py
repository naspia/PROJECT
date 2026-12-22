"""Шаг 9: минутные данные магнитных обсерваторий → почасовая скорость изменения поля → «удар» по зонам MISO.

Источник: INTERMAGNET через HAPI-сервер BGS (https://imag-data.bgs.ac.uk/GIN_V1/hapi), без ключа.
Набор best-avail/PT1M/xyzf: definitive, где уже есть, иначе quasi-definitive или оперативные.
Обсерватории вокруг MISO:
  BRD Брандон (Манитоба) — ближайшая к ND/MN, главный «датчик» севера MISO
  FCC Черчилл (Манитоба) — авроральная зона, показывает, где электроджет
  OTT Оттава, FRD Фредериксберг (VA), BOU Боулдер (CO) — для интерполяции
  BSL Стеннис (MS) — внутри южной части MISO, контроль
Запад (узлы CAISO+WEIM): MEA, VIC, NEW, FRN, TUC и BOU — отдельный набор WEST_OBS.
Метрика: dH/dt = sqrt(ΔX² + ΔY²) за минуту, нТл/мин — прямой драйвер геоэлектрического поля и GIC.
За час: максимум (dhdt_max), 95‑й перцентиль, среднеквадратичное, число валидных минут.
Удар по зоне LBA: интерполяция log10(dhdt_max) обратными квадратами расстояний от центра зоны
до обсерваторий (по дуге большого круга).
Вариант за 30 мин:
X и Y усредняются по получасам [hh:00, hh:30) и [hh:30, hh+1:00), dH30 = |ΔH̄| между соседними получасами,
нТл за 30 мин. Отметка времени — начало второго получаса; за час — максимум двух значений (dh30_max).
Колонки dh30_* добавляются к прежним (dhdt_*), удар по зонам — dh30_idw, dh30_nearest.

Выход: data/raw/magnetometers/<obs>/<YYYY-MM>.parquet  (минутные X, Y, Z, float32)
       data/processed/mag_hourly.parquet               (обсерватория × час)
       data/processed/miso_lba_exposure.parquet        (LBA × час: dhdt_max, интерполированный)
       data/processed/mag_hourly_west.parquet, caiso_node_exposure.parquet  (то же для запада, станции WEST_OBS)
       data/processed/mag_30min.parquet                (обсерватория × получас: dh30, все 11 станций)
Запуск: python src/09_magnetometers.py [--start 2023-01] [--end 2026-10]
        python src/09_magnetometers.py --dh30   (только добавить вариант за 30 мин к готовым таблицам)
"""
import argparse
import datetime as dt
import http.client
import io
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "magnetometers"
PROC = ROOT / "data" / "processed"
HAPI = "https://imag-data.bgs.ac.uk/GIN_V1/hapi/data"
USER_AGENT = "geomag-lmp-research/0.1 (academic research script)"

# Координаты обсерваторий (IAGA), градусы: широта, долгота
OBS = {"brd": (49.870, -99.974), "fcc": (58.759, -94.088), "ott": (45.403, -75.552),
       "frd": (38.205, -77.373), "bou": (40.137, -105.237), "bsl": (30.350, -89.635)}
# Запад (CAISO+WEIM): MEA Миноук (Альберта), VIC Виктория (BC), NEW Ньюпорт (WA), FRN Фресно (CA),
# TUC Тусон (AZ) и BOU. Отдельный набор, чтобы удар по зонам MISO считался ровно по прежним станциям.
WEST_OBS = {"mea": (54.616, -113.347), "vic": (48.520, -123.420), "new": (48.265, -117.123),
            "frn": (37.091, -119.719), "tuc": (32.174, -110.734), "bou": (40.137, -105.237)}
ALL_OBS = {**OBS, **WEST_OBS}
MAX_STEP = 3000.0   # нТл/мин: скачки больше — артефакты (сбои, перезапуски), отбрасываем

# Приблизительный центр зоны обслуживания LBA (широта, долгота). Оценка по столице/главному городу
# зоны; для узлового анализа хватает, но при уточнении — заменить на центроид подстанций из OSM/HIFLD.
LBA_COORDS = {
    "MDU": (46.8, -100.8), "MP": (47.0, -92.5), "SMP": (44.0, -93.5), "GRE": (45.5, -94.0),
    "OTP": (46.5, -96.5), "NSP": (45.0, -93.3), "ALTE": (43.3, -89.5), "WPS": (44.8, -88.8),
    "WEC": (43.5, -88.3), "MGE": (43.1, -89.4), "DPC": (44.0, -91.0), "DECO": (42.4, -83.2),
    "CONS": (43.0, -85.0), "GLH": (46.0, -87.0), "UPPC": (46.3, -87.5), "MIUP": (46.5, -88.0),
    "MEC": (41.8, -93.5), "ALTW": (42.3, -91.8), "MPW": (41.4, -91.0), "SIGE": (38.0, -87.5),
    "SIPC": (37.7, -89.0), "NIPS": (41.5, -87.0), "IPL": (39.8, -86.2), "CWLP": (39.8, -89.6),
    "AMIL": (40.0, -89.2), "HE": (39.0, -86.8), "CE": (41.8, -87.8), "CIN": (39.8, -86.5),
    "CWLD": (38.95, -92.3), "AMMO": (38.5, -91.5), "WR": (39.0, -94.5), "BREC": (37.5, -87.5),
    "HMPL": (37.8, -87.6), "EAI": (34.8, -92.3), "SME": (31.5, -89.5), "EMBA": (32.5, -90.0),
    "LEPA": (30.0, -91.0), "CSWS": (32.5, -93.7), "CLEC": (31.3, -92.4), "EES": (30.5, -91.5),
    "LAFA": (30.2, -92.0), "LAGN": (30.5, -91.2),
    # зоны 2005–2011
    "AMRN": (38.6, -90.2), "IP": (40.0, -89.0), "CILC": (40.7, -89.6), "FE": (41.1, -81.5),
}
# То же для агрегированных узлов CAISO+WEIM (src/07_caiso_weim_prices.py): центр зоны BAA / области DLAP.
CAISO_COORDS = {
    "TH_NP15_GEN-APND": (38.5, -121.5), "TH_SP15_GEN-APND": (34.5, -118.0), "TH_ZP26_GEN-APND": (35.5, -119.5),
    "DLAP_PGAE-APND": (38.0, -121.5), "DLAP_SCE-APND": (34.1, -117.8), "DLAP_SDGE-APND": (32.9, -117.0),
    "DLAP_VEA-APND": (36.2, -116.0), "ELAP_AVA-APND": (47.7, -117.4), "ELAP_AVRN-APND": (45.6, -120.5),
    "ELAP_AZPS-APND": (33.5, -112.1), "ELAP_BANC-APND": (38.6, -121.5), "ELAP_BPAT-APND": (46.0, -120.5),
    "ELAP_EPE-APND": (31.8, -106.4), "ELAP_IPCO-APND": (43.6, -116.2), "ELAP_LADWP-APND": (34.05, -118.25),
    "ELAP_NEVP-APND": (36.2, -115.1), "ELAP_NWMT-APND": (46.6, -112.0), "ELAP_PACE-APND": (40.8, -111.9),
    "ELAP_PACW-APND": (44.5, -122.5), "ELAP_PGE-APND": (45.5, -122.7), "ELAP_PNM-APND": (35.1, -106.6),
    "ELAP_PSEI-APND": (47.6, -122.2), "ELAP_SCL-APND": (47.6, -122.3), "ELAP_SRP-APND": (33.4, -111.9),
    "ELAP_TEPC-APND": (32.2, -110.9), "ELAP_TIDC-APND": (37.5, -120.8), "ELAP_TPWR-APND": (47.25, -122.45),
    "ELAP_WALC-APND": (34.5, -114.5),
}


def fetch_month(obs, ym):
    dest = RAW / obs / f"{ym}.parquet"
    if dest.exists():
        return obs, ym, "есть"
    start = dt.datetime.strptime(ym, "%Y-%m")
    end = (start.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    if start > dt.datetime.utcnow():
        return obs, ym, "будущее"
    # текущий месяц — до начала сегодняшних суток UTC (свежие минуты на сервере появляются с задержкой)
    stop = min(end, dt.datetime.combine(dt.datetime.utcnow().date(), dt.time()))
    params = {"id": f"{obs}/best-avail/PT1M/xyzf", "time.min": f"{start:%Y-%m-%dT%H:%M:%SZ}",
              "time.max": f"{stop:%Y-%m-%dT%H:%M:%SZ}", "format": "csv"}
    url = HAPI + "?" + urllib.parse.urlencode(params, safe="/:")
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as r:
                raw = r.read()
            break
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
            time.sleep(5 * (k + 1))
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:   # обрывы соединения
            last_err = type(e).__name__
            time.sleep(5 * (k + 1))
    else:
        return obs, ym, f"ошибка загрузки ({last_err})"
    if not raw.strip():
        return obs, ym, "пусто"
    d = pd.read_csv(io.BytesIO(raw), header=None, names=["time", "X", "Y", "Z", "F"])
    d["time"] = pd.to_datetime(d["time"].str.replace("Z", ""), format="%Y-%m-%dT%H:%M")
    for c in "XYZF":
        d.loc[d[c].abs() >= 88888, c] = np.nan   # заполнители 99999/88888
    dest.parent.mkdir(parents=True, exist_ok=True)
    d[["time", "X", "Y", "Z"]].astype({"X": "float32", "Y": "float32", "Z": "float32"}).to_parquet(
        dest, compression="zstd", index=False)
    return obs, ym, f"{d.X.notna().sum()} мин"


def minute_dhdt(path):
    """dH/dt внутри одного месячного файла. На стыке месяцев разность не считается: соседние месяцы бывают
    разного типа (definitive / quasi-definitive / reported) с разной базовой линией, и на стыке
    появляется ложная «ступенька» в сотни нТл."""
    d = pd.read_parquet(path).drop_duplicates("time").set_index("time").sort_index().asfreq("min")
    dx, dy = d.X.diff(), d.Y.diff()
    bad = (dx.abs() > MAX_STEP) | (dy.abs() > MAX_STEP)
    return np.sqrt(dx ** 2 + dy ** 2).where(~bad)


def hourly_dhdt(obs):
    files = sorted((RAW / obs).glob("*.parquet"))
    dh = pd.concat([minute_dhdt(f) for f in files]).sort_index()
    g = dh.resample("h")
    h = pd.DataFrame({"dhdt_max": g.max(), "dhdt_p95": g.quantile(0.95),
                      "dhdt_rms": np.sqrt((dh ** 2).resample("h").mean()), "n_min": g.count()})
    h.loc[h.n_min < 30, ["dhdt_max", "dhdt_p95", "dhdt_rms"]] = np.nan   # меньше получаса данных — не верим
    h["obs"] = obs
    return h.reset_index().rename(columns={"time": "time_utc"})


def halfhour_dh(path):
    """dH30 внутри одного месячного файла: средние X, Y за получас (не меньше 20 валидных минут из 30),
    затем модуль разности соседних получасов. Как и в minute_dhdt, через стык месяцев не считаем."""
    d = pd.read_parquet(path).drop_duplicates("time").set_index("time").sort_index().asfreq("min")
    dx, dy = d.X.diff(), d.Y.diff()
    bad = (dx.abs() > MAX_STEP) | (dy.abs() > MAX_STEP)   # минуты со сбоем не входят в средние
    d.loc[bad, ["X", "Y"]] = np.nan
    g = d[["X", "Y"]].resample("30min")
    m = g.mean().where(g.count().min(axis=1) >= 20, axis=0)
    full = m.index.to_series().diff() == pd.Timedelta("30min")
    return np.sqrt(m.X.diff() ** 2 + m.Y.diff() ** 2).where(full).rename("dh30")


def halfhour_series(obs):
    files = sorted((RAW / obs).glob("*.parquet"))
    s = pd.concat([halfhour_dh(f) for f in files]).sort_index()
    s = s[~s.index.duplicated()]
    return s.rename_axis("time_utc").reset_index().assign(obs=obs)


def hourly_dh30(h30):
    """Получасовой ряд → час: максимум и среднее двух получасов (нужны оба, иначе пропуск)."""
    g = h30.set_index("time_utc").groupby("obs").dh30.resample("h")
    h = pd.DataFrame({"dh30_max": g.max(), "dh30_mean": g.mean(), "n30": g.count()}).reset_index()
    h.loc[h.n30 < 2, ["dh30_max", "dh30_mean"]] = np.nan
    return h.drop(columns="n30")


def geomag_lat(lat, lon, pole=(80.8, -72.7)):
    """Геомагнитная широта в дипольном приближении."""
    la, lo, pla, plo = map(np.radians, (lat, lon, *pole))
    return np.degrees(np.arcsin(np.sin(la) * np.sin(pla) + np.cos(la) * np.cos(pla) * np.cos(lo - plo)))


def clean_cross_station(mag, obs=OBS, factor=2.0, floor=100.0, max_lat=52.0, isolated_factor=None,
                        col="dhdt_max", cols=("dhdt_max", "dhdt_p95", "dhdt_rms")):
    """Отбрасывает час станции, если её dH/dt > factor × максимум всех более северных (по геомагнитной
    широте) станций в тот же час и > floor нТл/мин. Проверяются только станции южнее max_lat (BOU, FRD, BSL):
    до них авроральный электроджет почти не доходит, и выброс там — сбой прибора (пример: BSL 02.01.2025,
    2410 нТл/мин). Высокоширотные станции не проверяем: в сильную бурю овал сползает к югу, и над BRD
    поле законно меняется сильнее, чем над FCC.
    isolated_factor (для западной сети): то же правило с множителем isolated_factor для станций любой
    широты, кроме самой северной (MEA — авроральная зона, её суббури законно сильнее всех) — одиночный
    выброс при спокойном поле у более северных станций (VIC 01.08.2025: 2159 нТл/мин при ≤ 8 у остальных; NEW 31.05.2023: 612 при ≤ 7).
    col — по какой колонке проверять, cols — что обнулять (для варианта за 30 мин: dh30_max и dh30_mean)."""
    wide = mag.pivot(index="time_utc", columns="obs", values=col)
    order = sorted(wide.columns, key=lambda o: -geomag_lat(*obs[o]))
    flagged = pd.DataFrame(False, index=wide.index, columns=wide.columns)
    for i, o in enumerate(order[1:], 1):
        if geomag_lat(*obs[o]) >= max_lat:
            continue
        north_max = wide[order[:i]].max(axis=1)
        flagged[o] = (wide[o] > factor * north_max) & (wide[o] > floor)
    if isolated_factor:
        for i, o in enumerate(order[1:], 1):
            north_max = wide[order[:i]].max(axis=1)
            flagged[o] |= (wide[o] > isolated_factor * north_max) & (wide[o] > floor)
    long = flagged.stack().rename("flag").reset_index()
    mag = mag.merge(long, on=["time_utc", "obs"], how="left")
    n = int(mag.flag.sum())
    mag.loc[mag.flag.fillna(False), list(cols)] = np.nan
    print(f"Отброшено станция‑часов как сбой ({col}): {n}")
    print(mag[mag.flag.fillna(False)][["obs", "time_utc"]].to_string(index=False))
    return mag.drop(columns="flag")


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def lba_exposure(mag, coords=LBA_COORDS, obs=OBS, key="lba", col="dhdt_max", prefix="dhdt"):
    """IDW (степень 2) по log10(col) с учётом пропусков на отдельных станциях → <prefix>_idw, <prefix>_nearest."""
    mag = mag[mag.obs.isin(obs)]
    wide = mag.pivot(index="time_utc", columns="obs", values=col)
    logv = np.log10(wide.clip(lower=0.1))
    rows = {}
    for lba, (la, lo) in coords.items():
        w = pd.Series({o: 1 / haversine_km(la, lo, *obs[o]) ** 2 for o in wide.columns})
        m = logv.notna()
        num = (logv.fillna(0) * w).sum(axis=1)
        den = (m * w).sum(axis=1)
        rows[lba] = 10 ** (num / den.replace(0, np.nan))
    e = pd.DataFrame(rows)
    e.index.name = "time_utc"
    nearest = {lba: min(obs, key=lambda o: haversine_km(*c, *obs[o])) for lba, c in coords.items()}
    long = e.stack().rename(f"{prefix}_idw").reset_index().rename(columns={"level_1": "lba"})
    near = wide.stack().rename(f"{prefix}_nearest").reset_index()
    near = near.rename(columns={"obs": "nearest_obs"})
    long["nearest_obs"] = long.lba.map(nearest)
    long = long.merge(near, on=["time_utc", "nearest_obs"], how="left")
    return long.rename(columns={"lba": key})


def add_dh30(floor=50.0):
    """Вариант за 30 мин поверх готовых таблиц: получасовой ряд всех станций, почасовые dh30_max/dh30_mean
    в mag_hourly*.parquet и удар по зонам dh30_idw/dh30_nearest. Сбои отсеиваются тем же правилом, что
    минутные (порог floor — в нТл за 30 мин), и выбрасываются из получасового ряда тоже."""
    h30 = pd.concat([halfhour_series(o) for o in ALL_OBS], ignore_index=True)
    hourly = hourly_dh30(h30)
    flags = []
    for name, obs, kw in (("mag_hourly", OBS, {}), ("mag_hourly_west", WEST_OBS, {"isolated_factor": 5.0})):
        mag = pd.read_parquet(PROC / f"{name}.parquet")
        mag = mag.drop(columns=[c for c in mag.columns if c.startswith("dh30_")])
        mag = mag.merge(hourly[hourly.obs.isin(obs)], on=["time_utc", "obs"], how="outer")
        before = mag.dh30_max.notna()
        mag = clean_cross_station(mag, obs, floor=floor, col="dh30_max", cols=("dh30_max", "dh30_mean"), **kw)
        flags.append(mag.loc[before & mag.dh30_max.isna(), ["time_utc", "obs"]])
        mag.sort_values(["obs", "time_utc"]).to_parquet(PROC / f"{name}.parquet", compression="zstd", index=False)
        print(f"\n{name}: ΔH за 30 мин, нТл (максимум за час):")
        print(mag.groupby("obs").dh30_max.describe(percentiles=[.5, .99, .999]).round(1).to_string())
    bad = pd.concat(flags).drop_duplicates()
    hour = h30.time_utc.dt.floor("h")
    drop = pd.MultiIndex.from_arrays([hour, h30.obs]).isin(pd.MultiIndex.from_frame(bad[["time_utc", "obs"]]))
    h30.loc[drop, "dh30"] = np.nan
    h30.astype({"dh30": "float32"}).to_parquet(PROC / "mag_30min.parquet", compression="zstd", index=False)

    for name, magname, coords, obs, key in (("miso_lba_exposure", "mag_hourly", LBA_COORDS, OBS, "lba"),
                                            ("caiso_node_exposure", "mag_hourly_west", CAISO_COORDS, WEST_OBS, "node")):
        mag = pd.read_parquet(PROC / f"{magname}.parquet")
        new = lba_exposure(mag, coords, obs, key=key, col="dh30_max", prefix="dh30")
        exp = pd.read_parquet(PROC / f"{name}.parquet")
        exp = exp.drop(columns=[c for c in exp.columns if c.startswith("dh30_")])
        exp = exp.merge(new.drop(columns="nearest_obs"), on=["time_utc", key], how="outer")
        exp.to_parquet(PROC / f"{name}.parquet", compression="zstd", index=False)
        print(f"{name}: dh30_idw есть в {exp.dh30_idw.notna().mean() * 100:.1f} % строк")
    exp = pd.read_parquet(PROC / "miso_lba_exposure.parquet")
    g = exp[exp.time_utc.between("2024-05-10 16:00", "2024-05-11 06:00")].groupby("lba")[["dhdt_idw", "dh30_idw"]].max()
    print("Пример — буря Gannon, максимум по зонам: dH/dt (нТл/мин) и ΔH за 30 мин (нТл):")
    print(g.sort_values("dh30_idw", ascending=False).round(0).head(12).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--dh30", action="store_true", help="только добавить вариант за 30 мин к готовым таблицам")
    args = ap.parse_args()
    if args.dh30:
        add_dh30()
        return
    months = [str(m) for m in pd.period_range(args.start, args.end or dt.date.today().strftime("%Y-%m"), freq="M")]
    jobs = [(o, m) for o in ALL_OBS for m in months]
    print(f"Скачивание: {len(ALL_OBS)} обсерваторий × {len(months)} мес.")
    with ThreadPoolExecutor(3) as ex:   # 3 параллельных запроса — щадящая нагрузка на сервер BGS
        for obs, ym, st in ex.map(lambda j: fetch_month(*j), jobs):
            if st not in ("есть",):
                print(f"  {obs} {ym}: {st}", flush=True)

    mag = clean_cross_station(pd.concat([hourly_dhdt(o) for o in OBS], ignore_index=True))
    mag.to_parquet(PROC / "mag_hourly.parquet", compression="zstd", index=False)
    print("\nПочасовая dH/dt, нТл/мин (максимум за час):")
    print(mag.groupby("obs").dhdt_max.describe(percentiles=[.5, .99, .999]).round(1).to_string())

    exp = lba_exposure(mag)
    exp.to_parquet(PROC / "miso_lba_exposure.parquet", compression="zstd", index=False)
    print(f"\nУдар по LBA: {exp.lba.nunique()} зон × {exp.time_utc.nunique()} часов")

    west = clean_cross_station(pd.concat([hourly_dhdt(o) for o in WEST_OBS], ignore_index=True), WEST_OBS,
                                isolated_factor=5.0)
    west.to_parquet(PROC / "mag_hourly_west.parquet", compression="zstd", index=False)
    print("\nЗапад, почасовая dH/dt, нТл/мин:")
    print(west.groupby("obs").dhdt_max.describe(percentiles=[.5, .99, .999]).round(1).to_string())
    wexp = lba_exposure(west, CAISO_COORDS, WEST_OBS, key="node")
    wexp.to_parquet(PROC / "caiso_node_exposure.parquet", compression="zstd", index=False)
    print(f"Удар по узлам CAISO+WEIM: {wexp.node.nunique()} узлов × {wexp.time_utc.nunique()} часов")
    g = exp[exp.time_utc.between("2024-05-10 16:00", "2024-05-11 06:00")].groupby("lba").dhdt_idw.max()
    print("Пример — буря Gannon, максимум dH/dt по зонам (нТл/мин):")
    print(g.sort_values(ascending=False).round(0).to_string())


if __name__ == "__main__":
    main()
