"""Шаг 20: рентген Солнца (GOES XRS) и солнечные протоны (GOES SGPS).

Зачем. Вспышки действуют на освещённую ионосферу (короткие дневные эффекты), энергичные частицы могут приходить
раньше бури. Для разборов отдельных бурь нужны минутный рентген и потоки протонов в окне бури, для статистики —
каталог вспышек за весь период MISO.

Источники (NOAA NCEI, научные данные L2, свободный доступ):
  * GOES-R (16, 18, 19): https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goesNN/l2/data/
      xrsf-l2-avg1m_science/YYYY/MM/…_dYYYYMMDD_….nc  — рентген 0,1–0,8 нм (XRS-B), 1 мин
      sgps-l2-avg5m/YYYY/MM/…_dYYYYMMDD_….nc            — протоны, 13 дифференциальных каналов 1–500 МэВ, 5 мин
      xrsf-l2-flsum_science/…_sYYYYMMDD_eYYYYMMDD_….nc  — каталог вспышек за всю миссию
  * GOES 10–15: https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goesNN/
      xrsf-l2-avg1m_science/…_yYYYY_….nc и xrsf-l2-flsum_science/…_yYYYY_….nc  — то же по годам
  * Протоны до марта 2020 года уже есть в OMNI2 (колонка 45, поток > 10 МэВ, см. src/01).

Серверы NOAA отдают 20–60 КБ/с. Окна разбираемых бурь (--cases) и каталоги вспышек (--flares) качаются за минуты,
полный ряд протонов GOES-R (--protons-full, ≈ 1,3 ГБ суточных файлов SGPS с ноября 2020 года) — несколько часов,
его лучше запускать на ночь отдельно от сеанса. Повторный запуск докачивает только недостающее.
Данных SGPS L2 раньше ноября 2020 года на сервере нет; март–октябрь 2020 года (минимум цикла) остаётся без протонов.

Выход (data/processed/):
  * goes_xrs_cases.parquet      — XRS-B (Вт/м²), 1 мин, окна бурь
  * goes_protons_cases.parquet  — поток протонов > 10 МэВ (pfu), 5 мин, окна бурь (GOES-R); сумма дифференциальных
                                  каналов SGPS от 11,6 МэВ и интегрального > 500 МэВ — оценка снизу потока NOAA > 10 МэВ
  * goes_flares.csv             — вспышки: начало, пик, конец (UT), пиковый поток XRS-B, класс, спутник
  * protons_omni2_hourly.csv    — поток протонов > 10 МэВ (pfu) из OMNI2, 1 ч, 2005 — март 2020 года
  * goes_protons_full.parquet   — то же, что goes_protons_cases, но за весь период GOES-R (5 мин, с ноября 2020 года)
  * protons_goes_hourly.csv     — максимум за час из goes_protons_full

Запуск:  python src/20_goes.py --download --cases --flares
         python src/20_goes.py --download --protons-full          (несколько часов)
Нужен пакет h5py (файлы — netCDF4/HDF5).
"""
import argparse
import functools
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "goes"
OUT = ROOT / "data" / "processed"
UA = "geomag-lmp-research/0.1 (academic research script)"

GOESR = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes{n}/l2/data/{prod}/"
LEGACY = "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes{n}/{prod}/"
EPOCH = pd.Timestamp("2000-01-01 12:00:00")             # время в файлах GOES-R и GOES 13–15: секунды от этого момента

# Окна разбираемых бурь (UT): раздел 5 и 8.1 полного ноутбука EDA, с запасом в сутки
CASES = {"Gannon": ("2024-05-06", "2024-05-22"), "10–11.10.2024": ("2024-10-07", "2024-10-18"),
         "ноябрь 2025": ("2025-11-08", "2025-11-26"), "19–20.01.2026": ("2026-01-16", "2026-01-27"),
         "17.03.2015": ("2015-03-13", "2015-03-25")}
# Каталог вспышек: какой спутник за какой период (основные спутники NOAA, без перекрытий)
FLARE_SATS = [(12, "2005-01-01", "2007-04-12"), (10, "2007-04-12", "2009-12-01"), (14, "2009-12-01", "2010-04-07"),
              (15, "2010-04-07", "2017-02-09"), (16, "2017-02-09", "2025-04-07"), (18, "2025-04-07", "2027-01-01")]
# Полный ряд протонов: основной спутник по периодам (как для вспышек) и запасные на дни без файла
PROTON_SATS = [(16, "2020-11-01", "2025-04-07", (17, 18)), (18, "2025-04-07", "2027-01-01", (19, 16))]
CASE_SATS = ("g18", "g16", "g19")                         # порядок спутников в окнах бурь (download_cases)
P10_MEV = 10_000.0                                        # порог интегрального потока протонов, кэВ


def fetch(url, dest, tries=4):
    # скачивание с повтором; недокачанный файл лежит как .part и докачивается с места обрыва
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for k in range(tries):
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": UA, **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            part.rename(dest)
            return dest
        except Exception as e:                            # обрыв: ждём и докачиваем
            print(f"    повтор {k + 1}: {type(e).__name__} {e}")
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"не скачан {url}")


@functools.lru_cache(maxsize=None)
def listing(url, tries=4):
    # имена файлов .nc в оглавлении каталога (оглавление месяца запрашивается один раз); нет каталога — пустой список
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return tuple(re.findall(r'href="([^"?/]+\.nc)"', r.read().decode("utf-8", "replace")))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return ()
            err = e
        except Exception as e:
            err = e
        time.sleep(10 * (k + 1))
    raise RuntimeError(f"нет оглавления {url}: {err}")


def goesr_daily(n, prod, day):
    # адрес и путь суточного файла GOES-R за день day; имя берём из оглавления месяца
    base = GOESR.format(n=n, prod=prod) + f"{day:%Y/%m}/"
    names = [f for f in listing(base) if f"_d{day:%Y%m%d}_" in f]
    return (base + names[-1], RAW / prod / f"g{n}" / names[-1]) if names else None


def fetch_all(tasks, workers=4):
    # сервер отдаёт 20–60 КБ/с на соединение, поэтому качаем в несколько потоков; файл, не скачанный за все повторы,
    # пропускается и докачивается при следующем запуске
    def one(t):
        try:
            return fetch(*t)
        except RuntimeError as e:
            print(f"    {e}")
    with ThreadPoolExecutor(workers) as ex:
        done = list(ex.map(one, tasks))
    failed = sum(d is None for d in done)
    print(f"  скачано {len(done) - failed} из {len(tasks)}" + (f", не скачано {failed} — запустите ещё раз" if failed else ""))
    return failed


def download_cases():
    tasks = []
    for name, (a, b) in CASES.items():
        days = pd.date_range(a, b, freq="D", inclusive="left")
        if days[0].year >= 2017:
            for d in days:
                for prod in ("xrsf-l2-avg1m_science", "sgps-l2-avg5m"):
                    for n in (18, 16, 19):                 # GOES-18 покрывает все окна с 2024 года; остальные — запас
                        if (t := goesr_daily(n, prod, d)) is not None:
                            tasks.append(t)
                            break
                    else:
                        print(f"    нет {prod} за {d:%d.%m.%Y}")
        else:                                             # GOES 15: годовой файл рентгена; протоны — из OMNI2
            base = LEGACY.format(n=15, prod="xrsf-l2-avg1m_science")
            f = [x for x in listing(base) if f"_y{days[0].year}_" in x][-1]
            tasks.append((base + f, RAW / "xrsf-l2-avg1m_science" / "g15" / f))
    print(f"Окна бурь: {len(tasks)} файлов")
    fetch_all(tasks)


def download_protons_full(start=None, end=None):
    # суточные файлы SGPS за весь период GOES-R: основной спутник периода, при пропуске дня — запасной
    end = pd.Timestamp(end) if end else pd.Timestamp.now("UTC").tz_localize(None).normalize()
    tasks, miss = [], []
    for n, a, b, spare in PROTON_SATS:
        a = max(pd.Timestamp(a), pd.Timestamp(start)) if start else pd.Timestamp(a)
        for d in pd.date_range(a, min(pd.Timestamp(b), end), freq="D", inclusive="left"):
            for m in (n, *spare):
                if (t := goesr_daily(m, "sgps-l2-avg5m", d)) is not None:
                    tasks.append(t)
                    break
            else:
                miss.append(d)
    have = sum(dest.exists() for _, dest in tasks)
    print(f"Протоны GOES-R: {len(tasks)} суточных файлов, из них уже есть {have}; дней без файла ни на одном спутнике — {len(miss)}"
          + (f" ({', '.join(f'{d:%d.%m.%Y}' for d in miss[:10])}{' …' if len(miss) > 10 else ''})" if miss else ""), flush=True)
    return fetch_all(tasks)


def download_flares():
    tasks = []
    for n, a, b in FLARE_SATS:
        if n >= 16:
            base = GOESR.format(n=n, prod="xrsf-l2-flsum_science")
            names = [f for f in listing(base) if "_s20" in f]          # файл за всю миссию
        else:
            base = LEGACY.format(n=n, prod="xrsf-l2-flsum_science")
            years = range(pd.Timestamp(a).year, pd.Timestamp(b).year + 1)
            names = [f for f in listing(base) if any(f"_y{y}_" in f for y in years)]
        tasks += [(base + f, RAW / "xrsf-l2-flsum_science" / f"g{n}" / f) for f in names]
    print(f"Каталоги вспышек: {len(tasks)} файлов")
    fetch_all(tasks)


def h5(path):
    import h5py
    return h5py.File(path, "r")


def nc_time(f):
    # начало отсчёта берём из атрибута units: у GOES-R и GOES 13–15 — 2000-01-01 12:00, у GOES 10–12 — 1970-01-01.
    # В ранних файлах SGPS (версия 1, 2020–2021 годы) время лежит в L2_SciData_TimeStamp
    tv = f["time"] if "time" in f else f["L2_SciData_TimeStamp"]
    units = tv.attrs["units"]
    units = units.decode() if isinstance(units, bytes) else str(units)
    t = tv[:].astype(float)
    t[(t == -9999) | (t < -1e30)] = np.nan
    return pd.Timestamp(units.split("since ")[1].replace(" UTC", "")) + pd.to_timedelta(t, unit="s")


def read_sgps():
    # поток протонов > 10 МэВ (pfu) из всех скачанных суточных файлов SGPS, 5 мин; столбец sat — спутник
    pro = []
    for path in sorted((RAW / "sgps-l2-avg5m").rglob("*.nc")):
        with h5(path) as f:
            j = f["AvgDiffProtonFlux"][:].astype(float)                 # (время, 2 блока, 13 каналов), 1/(см² ср кэВ с)
            lo, hi = f["DiffProtonLowerEnergy"][:].astype(float), f["DiffProtonUpperEnergy"][:].astype(float)
            j[j < 0] = np.nan
            # интеграл по каналам, целиком лежащим выше 10 МэВ (от 11,6 МэВ). Канал 5,8–11 МэВ не берётся: при подходе
            # ударной волны в нём растут частицы низких энергий, и доля «выше 10 МэВ» по плоскому спектру завышена
            integ = np.nansum(j * (hi - lo) * (lo >= P10_MEV), axis=2)
            integ += np.nan_to_num(f["AvgIntProtonFlux"][:].astype(float).clip(min=0))   # и канал > 500 МэВ
            pro.append(pd.DataFrame({"time": nc_time(f), "p10": np.nanmean(integ, axis=1), "sat": path.parent.name}))
    return pd.concat(pro).dropna(subset=["time"])


def in_cases(t):
    keep = np.zeros(len(t), bool)
    for a, b in CASES.values():
        keep |= ((t >= a) & (t < b)).to_numpy()
    return keep


def reduce_cases():
    xrs = []
    for path in sorted((RAW / "xrsf-l2-avg1m_science").rglob("*.nc")):
        with h5(path) as f:
            v = f["xrsb_flux"][:].astype(float)
            bad = (v <= 0) | (f["xrsb_flag"][:] & 2 > 0) if "xrsb_flag" in f else (v <= 0)
            v[bad] = np.nan
            xrs.append(pd.DataFrame({"time": nc_time(f), "xrs_long": v, "sat": path.parent.name}))
    x = pd.concat(xrs).dropna(subset=["xrs_long"]).sort_values(["time", "sat"]).drop_duplicates("time")
    p = read_sgps()
    p = p[in_cases(p.time) & p.sat.isin(CASE_SATS)]                     # в окнах — тот же спутник, что при загрузке
    p = p.assign(rank=p.sat.map({s: k for k, s in enumerate(CASE_SATS)})).sort_values(["time", "rank"])
    p = p.drop_duplicates("time").drop(columns="rank")
    keep = in_cases(x.time)                                             # годовые файлы GOES 15 — только окна
    x[keep].to_parquet(OUT / "goes_xrs_cases.parquet", index=False)
    p.to_parquet(OUT / "goes_protons_cases.parquet", index=False)
    print(f"XRS: {keep.sum()} мин, протоны: {len(p)} пятиминуток")


def reduce_protons_full():
    # ряд протонов за весь период GOES-R: в каждый момент — основной спутник периода, иначе запасной
    p = read_sgps()
    rank = np.full(len(p), 9)
    for n, a, b, spare in PROTON_SATS:
        m = ((p.time >= a) & (p.time < b)).to_numpy()
        for k, s in enumerate((n, *spare)):
            rank[m & (p.sat == f"g{s}").to_numpy()] = k
    p = p.assign(pri=rank)
    p = p[p.pri < 9].sort_values(["time", "pri"]).drop_duplicates("time").drop(columns="pri")
    p.to_parquet(OUT / "goes_protons_full.parquet", index=False)
    h = p.set_index("time").p10.resample("h").max().dropna()
    h.rename_axis("time").reset_index().to_csv(OUT / "protons_goes_hourly.csv", index=False)
    print(f"Протоны GOES-R: {len(p)} пятиминуток, {len(h)} ч, {h.index.min():%d.%m.%Y}–{h.index.max():%d.%m.%Y}; "
          f"по спутникам: {p.sat.value_counts().to_dict()}; часов ≥ 10 pfu: {(h >= 10).sum()}")


def omni2_protons(start=2005, end=2020):
    # поток протонов > 10 МэВ из OMNI2 (колонка 45, 1/(см² ср с) = pfu), 1 ч; после марта 2020 года в OMNI2 пусто
    frames = []
    for y in range(start, end + 1):
        r = pd.read_csv(ROOT / "data" / "raw" / "omni2" / f"omni2_{y}.dat", sep=r"\s+", header=None, usecols=[0, 1, 2, 45])
        t = pd.to_datetime(r[0].astype(str), format="%Y") + pd.to_timedelta(r[1] - 1, unit="D") + pd.to_timedelta(r[2], unit="h")
        frames.append(pd.DataFrame({"time": t, "p10": r[45].where(r[45] < 99999)}))
    p = pd.concat(frames).dropna()
    p.to_csv(OUT / "protons_omni2_hourly.csv", index=False)
    print(f"OMNI2: протоны > 10 МэВ за {len(p)} ч, {p.time.min():%d.%m.%Y}–{p.time.max():%d.%m.%Y}")


def flare_class(v):
    letter = np.select([v >= 1e-4, v >= 1e-5, v >= 1e-6, v >= 1e-7], ["X", "M", "C", "B"], "A")
    scale = np.select([v >= 1e-4, v >= 1e-5, v >= 1e-6, v >= 1e-7], [1e-4, 1e-5, 1e-6, 1e-7], 1e-8)
    return [f"{l}{x:.1f}" for l, x in zip(letter, v / scale)]


def reduce_flares():
    rows = []
    for n, a, b in FLARE_SATS:
        for path in sorted((RAW / "xrsf-l2-flsum_science" / f"g{n}").glob("*.nc")):
            with h5(path) as f:
                d = pd.DataFrame({"time": nc_time(f), "flux": f["xrsb_flux"][:].astype(float), "flare_id": f["flare_id"][:],
                                  "status": [x.decode() if isinstance(x, bytes) else str(x) for x in f["status"][:]]})
            d = d[d.time.notna() & (d.flare_id >= 0)]
            d.loc[d.flux <= 0, "flux"] = np.nan
            pk = d[d.status.str.startswith("EVENT_PEAK")].sort_values("flux").drop_duplicates("flare_id", keep="last")
            ev = pk.set_index("flare_id")[["time", "flux"]].rename(columns={"time": "peak", "flux": "peak_flux"})
            ev["start"] = d[d.status == "EVENT_START"].groupby("flare_id").time.min()
            ev["end"] = d[d.status == "EVENT_END"].groupby("flare_id").time.max()
            ev["saturated"] = ev.index.isin(d.flare_id[d.status == "EVENT_PEAK_SATURATED"])
            ev = ev[(ev.peak >= a) & (ev.peak < b)].dropna(subset=["peak_flux"]).reset_index(drop=True)
            ev["sat"] = f"GOES-{n}"
            rows.append(ev)
    fl = pd.concat(rows, ignore_index=True).sort_values("peak").drop_duplicates(["sat", "peak"])
    fl["start"] = fl.start.fillna(fl.peak)
    fl["end"] = fl.end.fillna(fl.peak + pd.Timedelta(minutes=30))
    fl["class"] = flare_class(fl.peak_flux.to_numpy())
    fl.to_csv(OUT / "goes_flares.csv", index=False)
    print(f"Вспышек: {len(fl)}, из них M и выше: {(fl.peak_flux >= 1e-5).sum()}, X: {(fl.peak_flux >= 1e-4).sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--flares", action="store_true")
    ap.add_argument("--protons-full", action="store_true")
    ap.add_argument("--start", help="начало полного ряда протонов (для пробы), ГГГГ-ММ-ДД")
    ap.add_argument("--end", help="конец полного ряда протонов (не включая), ГГГГ-ММ-ДД")
    args = ap.parse_args()
    omni2_protons()
    if args.cases:
        if args.download:
            download_cases()
        reduce_cases()
    if args.flares:
        if args.download:
            download_flares()
        reduce_flares()
    if args.protons_full:
        if args.download:
            for k in range(3):                                          # недокачанное — ещё два прохода
                if download_protons_full(args.start, args.end) == 0:
                    break
        reduce_protons_full()
