"""Шаг 15: проверка «ударных» эпизодов (документ 07, раздел 5) по внешним источникам.

1. DOE OE‑417 (электроаварии, годовые сводки 2005–2025, doe417.pnnl.gov/summaries/, без ключа):
   события с геомагнитной причиной и события в дни эпизодов.
2. MISO RT/DA ограничения: хронология редких ограничений Миннесоты 16–19.03.2015 рядом с dH/dt на BRD
   и как часто они были связывающими в 2014–2016.

Выход: data/raw/oe417/*.xls[x], data/processed/episode_check/*.csv
Запуск: python src/15_episode_check.py
"""
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "oe417"
OUT = ROOT / "data" / "processed" / "episode_check"
MISO = ROOT / "data" / "processed" / "miso"
UA = "geomag-lmp-research/0.1 (academic research script)"
DAYS = ["2015-03-16", "2015-03-17", "2015-03-18", "2015-09-08", "2015-09-09", "2015-09-10",
        "2025-11-11", "2025-11-12", "2025-11-13"]
RARE = {"Wakefield 115 кВ (NSP)": "WAKEFLD", "Split Rock TR7 345 кВ": "SPLIT_R_TR7",
        "Square Butte (OTP/GRE)": "SQBUTTE", "ROSEHOLW TR1 (ALTW)": "ROSEHOLW_TR1"}


def fetch_oe417():
    RAW.mkdir(parents=True, exist_ok=True)
    for y in range(2005, 2026):
        name = f"{y}_Annual_Summary.{'xlsx' if y >= 2024 else 'xls'}"
        dest = RAW / name
        if dest.exists():
            continue
        req = urllib.request.Request(f"https://doe417.pnnl.gov/summaries/{name}", headers={"User-Agent": UA})
        dest.write_bytes(urllib.request.urlopen(req, timeout=60).read())
        time.sleep(1)


def oe417_lines():
    """Все строки всех сводок одной текстовой таблицей: форматы 2005–2010, 2011–2023 и 2024+ разные."""
    rows = []
    for f in sorted(RAW.glob("*_Annual_Summary.xls*")):
        raw = pd.read_excel(f, header=None, dtype=str)
        for _, r in raw.iterrows():
            rows.append({"год": f.name[:4], "строка": " | ".join(v for v in r.values if isinstance(v, str))})
    return pd.DataFrame(rows)


def day_patterns(d):
    t = pd.Timestamp(d)
    return [f"{t:%Y-%m-%d}", f"{t:%m/%d/%Y}"]


def miso_rare_constraints():
    m = pd.read_parquet(ROOT / "data" / "raw" / "magnetometers" / "brd" / "2015-03.parquet").set_index("time")
    brd = np.hypot(m.X, m.Y).diff().abs().resample("h").max().rename("BRD dH/dt")
    kp = pd.read_csv(ROOT / "data" / "processed" / "kp_gfz_3h.csv", parse_dates=["time"]).set_index("time").Kp
    bc = pd.concat([pd.read_parquet(MISO / "rt_bc" / "2015" / f"201503{d}.parquet") for d in range(16, 21)])
    bc["h"] = bc.time_utc.dt.floor("h")
    cols = [bc[bc.constraint_name.str.contains(p, na=False)].groupby("h").shadow_price.min().rename(k)
            for k, p in RARE.items()]
    t = pd.concat([kp.resample("h").ffill().rename("Kp"), brd] + cols, axis=1).loc["2015-03-16":"2015-03-19 23:00"]
    timeline = t[t[list(RARE)].notna().any(axis=1) | (t["BRD dH/dt"] >= 60)]

    hist = []
    for kind in ("rt_bc", "da_bc"):
        fs = sorted(f for y in ("2014", "2015", "2016") for f in (MISO / kind / y).glob("*.parquet"))
        b = pd.concat([pd.read_parquet(f, columns=["time_utc", "constraint_name"]) for f in fs])
        b["h"] = b.time_utc.dt.floor("h")
        for k, p in RARE.items():
            x = b[b.constraint_name.str.contains(p, na=False)]
            days = x.groupby(x.h.dt.date).h.nunique()
            hist.append({"ограничение": k, "рынок": kind[:2].upper(), "часов 2014–2016": x.h.nunique(),
                         "дней": len(days), "дни": ", ".join(f"{d}({n})" for d, n in days.items())})
    return timeline, pd.DataFrame(hist)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fetch_oe417()
    lines = oe417_lines()
    geo = lines[lines["строка"].str.contains("geomag|solar|GMD|space weather", case=False)]
    print(f"OE‑417 2005–2025: строк {len(lines)}, с геомагнитной причиной: {len(geo)}")
    days = lines[lines["строка"].str.contains("|".join(p for d in DAYS for p in day_patterns(d)))]
    days.to_csv(OUT / "oe417_episode_days.csv", index=False)
    print(days.to_string(index=False, max_colwidth=200))

    timeline, hist = miso_rare_constraints()
    timeline.to_csv(OUT / "rare_constraints_201503.csv", float_format="%.1f")
    hist.to_csv(OUT / "rare_constraints_history.csv", index=False)
    print(timeline.round(0).to_string())
    print(hist.drop(columns="дни").to_string(index=False))


if __name__ == "__main__":
    main()
