"""Шаг 7: цены CAISO и западного балансирующего рынка WEIM (11 западных штатов) через OASIS, без ключа.

Источник: CAISO OASIS API, https://oasis.caiso.com/oasisapi/SingleZip (ответ — zip с CSV).
  * PRC_INTVL_LMP, market_run_id=RTM — 5‑мин RT цены (RTD). Это единственный рынок, где есть все
    зоны WEIM. Компоненты: LMP, MCC (перегрузка), MCL (потери), MCE (энергия), MGHG (парниковая надбавка).
  * PRC_LMP, market_run_id=DAM — почасовые DA цены. Только CAISO, с 05.2026 ещё и зоны EDAM (PACE, PACW).
Узлы — агрегированные точки, а не все ~2500 APNode:
  ELAP_<BAA>-APND — точка нагрузки каждой зоны WEIM; DLAP_* — точки нагрузки CAISO; TH_* — хабы CAISO.
5‑минутные значения сразу сводятся в часовые (среднее и максимум), время — начало часа UTC, как в OMNI2.
ГЛУБИНА ИСТОРИИ: OASIS хранит цены скользящим окном ~39 месяцев (на 30.10.2026 данные начинаются
между 01.07.2023 и 01.10.2023). Более старые запросы возвращают «No data returned». Архив стоит
обновлять регулярно, иначе начало ряда будет теряться.

Выход: data/processed/caiso/{rt_hourly,da_hourly}/<YYYY-MM-DD>.parquet (кусками по 7/31 суток),
       data/processed/caiso/caiso_node_states.csv
Запуск: python src/07_caiso_weim_prices.py --start 2023-01-01 [--end 2026-10-29]
Вежливость к серверу: пауза 6 с между запросами (OASIS отвечает 429 при частых запросах).
"""
import argparse
import datetime as dt
import io
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "caiso"
API = "https://oasis.caiso.com/oasisapi/SingleZip"
USER_AGENT = "geomag-lmp-research/0.1 (academic research script)"
PAUSE_S = 6

# Узел → (штат, уверенность). mixed — зона в нескольких штатах (указан основной); foreign — не США.
NODE_STATES = {
    "TH_NP15_GEN-APND": ("CA", "hub"), "TH_SP15_GEN-APND": ("CA", "hub"), "TH_ZP26_GEN-APND": ("CA", "hub"),
    "DLAP_PGAE-APND": ("CA", "high"), "DLAP_SCE-APND": ("CA", "high"), "DLAP_SDGE-APND": ("CA", "high"),
    "DLAP_VEA-APND": ("NV", "high"),
    "ELAP_AVA-APND": ("WA", "mixed"), "ELAP_AVRN-APND": ("OR", "mixed"), "ELAP_AZPS-APND": ("AZ", "high"),
    "ELAP_BANC-APND": ("CA", "high"), "ELAP_BPAT-APND": ("WA", "mixed"), "ELAP_BURBANK-APND": ("CA", "high"),
    "ELAP_CHPD-APND": ("WA", "high"), "ELAP_DOPD-APND": ("WA", "high"), "ELAP_EPE-APND": ("NM", "mixed"),
    "ELAP_GCPD-APND": ("WA", "high"), "ELAP_GLENDALE-APND": ("CA", "high"), "ELAP_IID-APND": ("CA", "high"),
    "ELAP_IPCO-APND": ("ID", "high"), "ELAP_LADWP-APND": ("CA", "high"), "ELAP_NEVP-APND": ("NV", "high"),
    "ELAP_NWMT-APND": ("MT", "high"), "ELAP_PACE-APND": ("UT", "mixed"), "ELAP_PACW-APND": ("OR", "mixed"),
    "ELAP_PGE-APND": ("OR", "high"), "ELAP_PNM-APND": ("NM", "high"), "ELAP_PSCO-APND": ("CO", "high"),
    "ELAP_PSEI-APND": ("WA", "high"), "ELAP_SCL-APND": ("WA", "high"), "ELAP_SRP-APND": ("AZ", "high"),
    "ELAP_TEPC-APND": ("AZ", "high"), "ELAP_TIDC-APND": ("CA", "high"), "ELAP_TPWR-APND": ("WA", "high"),
    "ELAP_WACM-APND": ("CO", "mixed"), "ELAP_WALC-APND": ("AZ", "mixed"), "ELAP_WAUW-APND": ("MT", "mixed"),
    "ELAP_AESO-APND": ("", "foreign"), "ELAP_BCHA-APND": ("", "foreign"), "ELAP_CEN-APND": ("", "foreign"),
}
COMPONENT = {"LMP": "lmp", "MCC": "mcc", "MCL": "mcl", "MCE": "mce", "MGHG": "mghg"}


def query(params):
    url = API + "?" + urllib.parse.urlencode(dict(params, resultformat=6), safe=",:")
    for k in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as r:
                raw = r.read()
            zf = zipfile.ZipFile(io.BytesIO(raw))
            name = zf.namelist()[0]
            if name.endswith(".xml"):   # OASIS кладёт ошибки в XML внутри zip
                msg = zf.read(name).decode(errors="ignore")
                if "No data returned" in msg:
                    return pd.DataFrame()
                raise RuntimeError(msg[:300])
            return pd.read_csv(zf.open(name))
        except urllib.error.HTTPError as e:
            time.sleep(PAUSE_S * (k + 2) * (3 if e.code == 429 else 1))
        except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile):
            time.sleep(PAUSE_S * (k + 2))
    raise RuntimeError(f"OASIS не ответил: {params.get('queryname')} {params.get('startdatetime')}")


def to_hourly(df, value_col):
    df = df[df["LMP_TYPE"].isin(COMPONENT)].copy()
    df["time_utc"] = pd.to_datetime(df["INTERVALSTARTTIME_GMT"], utc=True).dt.tz_localize(None).dt.floor("h")
    df["comp"] = df["LMP_TYPE"].map(COMPONENT)
    g = df.groupby(["NODE", "time_utc", "comp"])[value_col].agg(["mean", "max"]).unstack("comp")
    g.columns = [f"{c}_{s}" if s == "max" else c for s, c in g.columns]   # lmp, lmp_max, mcc, mcc_max …
    g = g.reset_index().rename(columns={"NODE": "node"})
    g["node"] = g["node"].astype("category")
    return g.astype({c: "float32" for c in g.columns if c not in ("node", "time_utc")})


def fetch_chunk(kind, start, days):
    dest = OUT / kind / f"{start:%Y-%m-%d}.parquet"
    if dest.exists():
        return "есть"
    end = start + dt.timedelta(days=days)
    nodes = ",".join(NODE_STATES)
    common = {"node": nodes, "startdatetime": f"{start:%Y%m%d}T08:00-0000",
              "enddatetime": f"{end:%Y%m%d}T08:00-0000"}
    if kind == "rt_hourly":
        df = query(dict(common, queryname="PRC_INTVL_LMP", market_run_id="RTM", version=3))
        val = "VALUE"
    else:
        # летом 31 сутки от 08:00 UTC задевают 32 торговых дня — больше лимита OASIS, поэтому две половины
        mid = start + dt.timedelta(days=days // 2)
        parts = [(start, mid), (mid, end)] if days > 16 else [(start, end)]
        df = pd.concat([query(dict(common, queryname="PRC_LMP", market_run_id="DAM", version=12,
                                   startdatetime=f"{a:%Y%m%d}T08:00-0000", enddatetime=f"{b:%Y%m%d}T08:00-0000"))
                        for a, b in parts], ignore_index=True)
        val = "MW"   # так в OASIS называется колонка цены у PRC_LMP
    time.sleep(PAUSE_S)
    if df.empty:
        return "нет данных"
    h = to_hourly(df, val)
    dest.parent.mkdir(parents=True, exist_ok=True)
    h.to_parquet(dest, compression="zstd", index=False)
    return f"{len(h)} строк"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default=None, help="по умолчанию — вчера")
    args = ap.parse_args()
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end) if args.end else dt.date.today() - dt.timedelta(days=1)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"node": n, "state": s, "confidence": c} for n, (s, c) in NODE_STATES.items()]).to_csv(
        OUT / "caiso_node_states.csv", index=False)

    for kind, step in (("rt_hourly", 7), ("da_hourly", 31)):
        d = start
        while d <= end:
            days = min(step, (end - d).days + 1)
            try:
                st = fetch_chunk(kind, d, days)
            except Exception as e:   # один неудачный кусок не должен ронять весь прогон
                st = f"ошибка: {e}"
            print(f"{kind:9s} {d} +{days}д  {st}", flush=True)
            d += dt.timedelta(days=days)


if __name__ == "__main__":
    main()
