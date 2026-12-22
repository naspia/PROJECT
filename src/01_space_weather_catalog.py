"""Шаг 1 конвейера: почасовые данные космической погоды и каталог геомагнитных бурь.

Источники (скачиваются в data/raw/, см. docs/01_источники_и_данные.md):
  * NASA SPDF OMNI2, почасовые ряды: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_YYYY.dat
  * GFZ Potsdam, Kp/ap (3 ч): https://kp.gfz.de/app/files/Kp_ap_since_1932.txt
  * GFZ Potsdam, Hpo (Hp60/ap60 за 1 ч, Hp30/ap30 за 30 мин, с 1985 года, версия 3.0; Yamazaki et al.):
    https://kp.gfz.de/app/files/Hp60_ap60_complete_series.txt, …/Hp30_ap30_complete_series.txt.
    Hp строится как Kp, но шкала открыта сверху (бывает больше 9); ap60/ap30 — линейный аналог, как ap для Kp

Выход (data/processed/):
  * omni2_hourly.csv      — параметры ММП/солнечного ветра и индексы, 1 ч
  * kp_gfz_3h.csv         — Kp (определённый/предварительный) от GFZ
  * hp60_gfz.csv, hp30_gfz.csv — Hp60/ap60 и Hp30/ap30 (время — начало интервала, UT)
  * storm_catalog.csv     — бури с Dst_min <= -50 нТл, классы Loewe & Prölss (1997) и шкала NOAA G
  * storm_counts_by_year.csv

Запуск:  python src/01_space_weather_catalog.py [--download] [--start 2000]
"""
import argparse
import datetime as dt
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

OMNI_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"
GFZ_KP_URL = "https://kp.gfz.de/app/files/Kp_ap_since_1932.txt"
GFZ_HPO_URL = "https://kp.gfz.de/app/files/Hp{res}_ap{res}_complete_series.txt"

# Колонки формата OMNI2 (omni2.text на SPDF), 0-based индекс -> (имя, значение-заполнитель)
OMNI_COLS = {
    0: ("year", None), 1: ("doy", None), 2: ("hour", None),
    8: ("B_avg", 999.9),          # средний |B|, нТл
    12: ("Bx_gse", 999.9),
    15: ("By_gsm", 999.9),
    16: ("Bz_gsm", 999.9),        # ключевой драйвер: южная компонента ММП
    22: ("T_p", 9999999.),        # температура протонов, К
    23: ("N_p", 999.9),           # плотность, см^-3
    24: ("V_sw", 9999.),          # скорость солнечного ветра, км/с
    28: ("P_dyn", 99.99),         # динамическое давление, нПа
    35: ("E_y", 999.99),          # E = -V*Bz, мВ/м
    36: ("beta", 999.99),
    37: ("M_A", 999.9),           # альфвеновское число Маха
    38: ("Kp10", 99),             # Kp*10
    39: ("R_sunspot", 999),
    40: ("Dst", 99999),           # нТл (Kyoto: final / provisional / quicklook)
    41: ("AE", 9999),             # нТл
    49: ("ap", 999),
    50: ("F107", 999.9),          # солнечный радиопоток 10.7 см, sfu
    51: ("PC_N", 999.9),
    52: ("AL", 99999),
    53: ("AU", 99999),
}

# Классы интенсивности по Dst (Loewe & Prölss, 1997) — та же шкала, что на слайдах О. Хабаровой
DST_CLASSES = [(-350, "great"), (-200, "severe"), (-100, "strong"), (-50, "moderate"), (-30, "weak")]
# Шкала NOAA G по максимальному Kp: G1 = 5-…5+, G2 = 6-…6+, G3 = 7-…7+, G4 = 8-…9-, G5 = 9o
G_SCALE = [(8.9, "G5"), (7.6, "G4"), (6.6, "G3"), (5.6, "G2"), (4.6, "G1")]


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  {url}")
    urllib.request.urlretrieve(url, dest)


def load_omni(start_year, end_year):
    frames = []
    for year in range(start_year, end_year + 1):
        path = RAW / "omni2" / f"omni2_{year}.dat"
        if not path.exists() or path.stat().st_size == 0:
            continue
        raw = pd.read_csv(path, sep=r"\s+", header=None)
        df = pd.DataFrame({name: raw[i] for i, (name, _) in OMNI_COLS.items()})
        for i, (name, fill) in OMNI_COLS.items():
            if fill is not None:
                df.loc[df[name] >= fill, name] = np.nan
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = (pd.to_datetime(df["year"].astype(str), format="%Y")
                  + pd.to_timedelta(df["doy"] - 1, unit="D")
                  + pd.to_timedelta(df["hour"], unit="h"))
    df["Kp"] = df["Kp10"] / 10.0
    df = df.drop(columns=["year", "doy", "hour", "Kp10"]).set_index("time")
    # файл текущего года дополнен пустыми строками до 31 декабря — обрезаем хвост
    last = df[["Dst", "V_sw", "Bz_gsm"]].dropna(how="all").index.max()
    return df.loc[:last]


def load_gfz_kp():
    path = RAW / "gfz" / "Kp_ap_since_1932.txt"
    rows = [ln.split() for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    df = pd.DataFrame(rows, columns=["y", "m", "d", "hh", "hh_m", "days", "days_m", "Kp", "ap", "D"])
    df["time"] = pd.to_datetime(df[["y", "m", "d"]].astype(int).rename(columns={"y": "year", "m": "month", "d": "day"})) \
        + pd.to_timedelta(df["hh"].astype(float), unit="h")
    out = df[["time"]].copy()
    out["Kp"] = df["Kp"].astype(float)
    out["ap"] = df["ap"].astype(int)
    out["definitive"] = df["D"].astype(int) == 1   # 0 = предварительное/nowcast значение
    out.loc[out["Kp"] < 0, "Kp"] = np.nan
    return out.set_index("time")


def load_gfz_hpo(res):
    """Hp30/ap30 или Hp60/ap60. Пропуски в файле: Hp = −1, ap = −1."""
    path = RAW / "gfz" / f"Hp{res}_ap{res}_complete_series.txt"
    rows = [ln.split() for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    df = pd.DataFrame(rows, columns=["y", "m", "d", "hh", "hh_m", "days", "days_m", "Hp", "ap", "D"])
    df["time"] = pd.to_datetime(df[["y", "m", "d"]].astype(int).rename(columns={"y": "year", "m": "month", "d": "day"})) \
        + pd.to_timedelta(df["hh"].astype(float), unit="h")
    out = df[["time"]].copy()
    out[f"Hp{res}"] = df["Hp"].astype(float)
    out[f"ap{res}"] = df["ap"].astype(float)
    out.loc[out[f"Hp{res}"] < 0, [f"Hp{res}", f"ap{res}"]] = np.nan
    return out.set_index("time")


def classify_dst(v):
    for thr, name in DST_CLASSES:
        if v <= thr:
            return name
    return "quiet"


def classify_g(kp):
    for thr, name in G_SCALE:
        if kp >= thr:
            return name
    return "G0"


def build_catalog(omni, kp, threshold=-50, separation_h=48):
    """Бури = минимумы Dst <= threshold, разнесённые не менее чем на separation_h часов.

    Жадный отбор от самого глубокого минимума: многоступенчатые бури (2-3 погружения
    в течение двух суток) сливаются в одно событие с наиболее глубоким минимумом.
    """
    dst = omni["Dst"].dropna()
    candidates = dst[dst <= threshold].sort_values()
    picked = []
    for t, v in candidates.items():
        if all(abs((t - p).total_seconds()) / 3600 >= separation_h for p in picked):
            picked.append(t)

    records = []
    for t in sorted(picked):
        win = omni.loc[t - pd.Timedelta(hours=36): t + pd.Timedelta(hours=12)]
        before = dst.loc[t - pd.Timedelta(hours=72): t]
        quiet = before[before > -30]
        onset = quiet.index[-1] if len(quiet) else before.index[0]
        after = dst.loc[t: t + pd.Timedelta(hours=240)]
        rec = after[after > -30]
        recovery = rec.index[0] if len(rec) else pd.NaT
        kp_win = kp.loc[t - pd.Timedelta(hours=36): t + pd.Timedelta(hours=12), "Kp"]
        kp_max = kp_win.max()
        records.append({
            "dst_min_time": t,
            "dst_min": dst.loc[t],
            "dst_class": classify_dst(dst.loc[t]),
            "kp_max_gfz": kp_max,
            "kp_max_time": kp_win.idxmax() if kp_win.notna().any() else pd.NaT,
            "noaa_g": classify_g(kp_max) if pd.notna(kp_max) else None,
            "onset_time": onset,
            "main_phase_h": (t - onset).total_seconds() / 3600,
            "recovery_time": recovery,
            "bz_min": win["Bz_gsm"].min(),
            "v_max": win["V_sw"].max(),
            "pdyn_max": win["P_dyn"].max(),
            "ey_max": win["E_y"].max(),
            "ae_max": win["AE"].max(),
            "al_min": win["AL"].min(),
        })
    cat = pd.DataFrame(records)
    cat["dst_class"] = pd.Categorical(cat["dst_class"],
                                      categories=["moderate", "strong", "severe", "great"], ordered=True)
    return cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="скачать исходные файлы заново")
    ap.add_argument("--start", type=int, default=2000)
    args = ap.parse_args()
    end = dt.date.today().year

    if args.download:
        print("Скачивание:")
        download(GFZ_KP_URL, RAW / "gfz" / "Kp_ap_since_1932.txt")
        for res in (60, 30):
            download(GFZ_HPO_URL.format(res=res), RAW / "gfz" / f"Hp{res}_ap{res}_complete_series.txt")
        for y in range(args.start, end + 1):
            download(OMNI_URL.format(year=y), RAW / "omni2" / f"omni2_{y}.dat")

    OUT.mkdir(parents=True, exist_ok=True)
    omni = load_omni(args.start, end)
    kp = load_gfz_kp().loc[str(args.start):]
    omni.to_csv(OUT / "omni2_hourly.csv")
    kp.to_csv(OUT / "kp_gfz_3h.csv")
    for res in (60, 30):
        hpo = load_gfz_hpo(res).loc[str(args.start):]
        hpo.to_csv(OUT / f"hp{res}_gfz.csv")
        print(f"GFZ Hp{res}: {hpo.index.min()} … {hpo.index.max()}, пропусков {hpo[f'Hp{res}'].isna().sum()}")

    cat = build_catalog(omni, kp)
    cat.to_csv(OUT / "storm_catalog.csv", index=False, float_format="%.1f")
    counts = pd.crosstab(cat["dst_min_time"].dt.year, cat["dst_class"])
    counts.to_csv(OUT / "storm_counts_by_year.csv")

    last_dst = omni["Dst"].last_valid_index()
    print(f"OMNI2: {omni.index.min()} … {omni.index.max()}, последний Dst: {last_dst}")
    print(f"GFZ Kp: {kp.index.min()} … {kp.index.max()}")
    print(f"Бурь (Dst<=-50): {len(cat)}")
    print(cat["dst_class"].value_counts().sort_index().to_string())
    print("\nНаиболее сильные:")
    print(cat.nsmallest(20, "dst_min")[["dst_min_time", "dst_min", "dst_class", "kp_max_gfz", "noaa_g",
                                         "bz_min", "v_max"]].to_string(index=False))
    # Доля часов с бурей — оценка дисбаланса классов для ML
    share = (omni["Dst"] <= -50).mean() * 100
    share100 = (omni["Dst"] <= -100).mean() * 100
    print(f"\nДоля часов с Dst<=-50: {share:.2f}%, с Dst<=-100: {share100:.2f}%")
    kp3 = kp["Kp"]
    print(f"Доля 3-ч интервалов Kp>=5: {(kp3 >= 5).mean()*100:.2f}%, Kp>=7: {(kp3 >= 7).mean()*100:.3f}%")


if __name__ == "__main__":
    main()
