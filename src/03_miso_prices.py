"""Шаг 3 конвейера: узловые цены и связывающие ограничения MISO (публичные отчёты, без ключа).

Источник: https://docs.misoenergy.org/marketreports/ (Market Reports, MISO)
  * YYYYMMDD_rt_lmp_final.csv  — RT LMP, почасовые, окончательные (≈ через неделю; до этого _prelim)
  * YYYYMMDD_da_expost_lmp.csv — DA LMP (ex-post), почасовые
  * YYYYMMDD_rt_bc.xls         — связывающие ограничения RT, 5 мин, теневые цены
                                 (файл с датой D содержит торговый день D-1)
  * YYYYMMDD_da_bc.xls         — связывающие ограничения DA, почасовые
                                 (файл с датой D содержит торговый день D+1)

В каждом LMP-файле ~2400 узлов (Hub, Loadzone, Gennode, Interface) и три величины:
LMP, MCC (компонента перегрузки), MLC (компонента потерь). Энергетическая компонента
MEC = LMP − MCC − MLC одинакова для всех узлов. Часы в отчётах — Hour Ending по EST
(без перехода на летнее время); здесь переводим в начало часа по UTC, как в OMNI2.

Архив до 2023 года (ежедневных файлов за эти годы на сервере нет) — помесячные zip с теми же дневными файлами:
  * YYYYMM_rt_lmp_final_csv.zip  — с 04.2005 (начало рынка Day‑2)
  * YYYYMM_rt_bc_xls.zip         — с ~2006; до ~2013 формат другой: нет ID ограничения (берём хеш имени),
                                   час — Hour Ending, а не интервал HH:MM
  * YYYYMM_da_expost_lmp_csv.zip — с ~2015; YYYYMM_da_bc_xls.zip — с ~2008
  Дата торгового дня ограничений берётся из самого файла («Market Date»), а не из имени.

Выход: data/processed/miso/<вид>/<YYYY>/<YYYYMMDD>.parquet (по дню; повторный запуск
докачивает только недостающее) и data/processed/miso/miso_lba_states.csv.

Запуск: python src/03_miso_prices.py --start 2023-01-01 [--end 2026-10-29] [--workers 8]
        python src/03_miso_prices.py --start 2005-04-01 --end 2022-12-31   (архив; процессы вместо потоков)
Зависимости: pandas, pyarrow, xlrd
"""
import argparse
import datetime as dt
import io
import re
import time
import urllib.error
import zipfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "miso"
BASE = "https://docs.misoenergy.org/marketreports/"
EST = pd.Timedelta(hours=5)  # EST = UTC−5 круглый год
USER_AGENT = "geomag-lmp-research/0.1 (academic research script)"  # честная подпись, не браузер

# Local Balancing Authority (префикс имени узла) → штат.
# conf: high — зона одного штата; mixed — несколько штатов (указан основной);
# ext — внешняя система/интерфейс; agg — агрегат; ? — не уверены, проверить.
LBA_STATES = {
    "NSP": ("MN", "mixed"), "OTP": ("MN", "mixed"), "MP": ("MN", "high"), "GRE": ("MN", "high"),
    "SMP": ("MN", "high"), "ALTW": ("IA", "mixed"), "MEC": ("IA", "mixed"), "MPW": ("IA", "high"),
    "MDU": ("ND", "mixed"), "ALTE": ("WI", "high"), "WEC": ("WI", "high"), "WPS": ("WI", "high"),
    "MGE": ("WI", "high"), "DPC": ("WI", "mixed"), "UPPC": ("MI", "high"), "MIUP": ("MI", "high"),
    "CONS": ("MI", "high"), "DECO": ("MI", "high"), "AMIL": ("IL", "high"), "CWLP": ("IL", "high"),
    "SIPC": ("IL", "high"), "AMMO": ("MO", "high"), "CWLD": ("MO", "high"), "CIN": ("IN", "high"),
    "IPL": ("IN", "high"), "NIPS": ("IN", "high"), "SIGE": ("IN", "high"), "HE": ("IN", "high"),
    "BREC": ("KY", "high"), "HMPL": ("KY", "high"), "EAI": ("AR", "high"), "EES": ("LA", "mixed"),
    "CLEC": ("LA", "high"), "LAFA": ("LA", "high"), "LAGN": ("LA", "high"), "LEPA": ("LA", "high"),
    "SME": ("MS", "high"), "EMBA": ("MS", "?"), "CSWS": ("LA", "?"), "GLH": ("MI", "?"),
    "WR": ("MO", "?"), "CE": ("IL", "?"),
    # зоны первых лет рынка (2005–2011), позже переименованы или вышли из MISO
    "AMRN": ("MO", "mixed"),   # Ameren до разделения на AMMO и AMIL (MO + IL)
    "IP": ("IL", "high"), "CILC": ("IL", "high"),   # Illinois Power, Central Illinois Light → AMIL
    "FE": ("OH", "high"),      # FirstEnergy, вышла из MISO в 06.2011
}
EXTERNAL = {"AECI", "TVA", "AEP", "SOCO", "ONT", "ONT_W", "PJMC", "OPPD", "EDE", "SECI", "SCEG",
            "PSEG", "DLCO", "MHEB", "SPA", "SWPP", "WAUE", "YAD", "LGEE", "EKPC", "OVEC", "IESO"}
HUB_STATES = {"MINN.HUB": "MN", "MICHIGAN.HUB": "MI", "ILLINOIS.HUB": "IL", "INDIANA.HUB": "IN",
              "ARKANSAS.HUB": "AR", "LOUISIANA.HUB": "LA", "MS.HUB": "MS", "TEXAS.HUB": "TX"}


def fetch(name, retries=6):
    for k in range(retries):
        try:
            req = urllib.request.Request(BASE + name, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(5 * 2 ** k)   # 5, 10, 20 … 160 с: сервер MISO иногда обрывает соединения
        except Exception:
            time.sleep(5 * 2 ** k)
    raise RuntimeError(f"не удалось скачать {name}")


def parse_lmp(raw, day):
    df = pd.read_csv(io.BytesIO(raw), skiprows=4)
    df = df.dropna(subset=["Node"])
    he_cols = [c for c in df.columns if c.startswith("HE ")]
    long = df.melt(id_vars=["Node", "Type", "Value"], value_vars=he_cols, var_name="he", value_name="v")
    long["he"] = long["he"].str[3:].astype(int)
    wide = long.pivot_table(index=["Node", "Type", "he"], columns="Value", values="v", aggfunc="first").reset_index()
    wide.columns.name = None
    t0 = pd.Timestamp(day)
    wide["time_utc"] = t0 + pd.to_timedelta(wide["he"] - 1, unit="h") + EST
    out = wide.rename(columns={"Node": "node", "Type": "type", "LMP": "lmp", "MCC": "mcc", "MLC": "mlc"})
    for c in ("lmp", "mcc", "mlc"):
        out[c] = out[c].astype("float32")
    out["node"] = out["node"].astype("category")
    out["type"] = out["type"].astype("category")
    return out[["time_utc", "node", "type", "lmp", "mcc", "mlc"]]


def parse_bc(raw, kind):
    """Форматы: современный (Constraint ID, RT‑час «HH:MM» — начало 5‑мин интервала), ~2008–2013
    (без Constraint ID, RT‑час — Hour Ending) и 2006 (ещё и без Flowgate и Contingency)."""
    x = pd.read_excel(io.BytesIO(raw), header=None)
    first = x.iloc[:6, 0].astype(str)
    mdate = first.str.extract(r"Market Date:\s*(\d{1,2}/\d{1,2}/\d{4})")[0].dropna()
    market_day = pd.to_datetime(mdate.iloc[0], format="%m/%d/%Y")
    is_hdr = x.apply(lambda r: r.astype(str).str.contains("Constraint Name", na=False).any(), axis=1)
    hdr_row = x.index[is_hdr][0]
    df = x.iloc[hdr_row + 1:].copy()
    df.columns = [" ".join(str(c).split()) for c in x.iloc[hdr_row]]
    df.columns = [c.replace("Constraint_ID", "Constraint ID") for c in df.columns]
    price_col = [c for c in df.columns if "Shadow Price" in c][0]
    hour_col = [c for c in df.columns if "Hour" in c][0]
    df = df.dropna(subset=[price_col])
    hh = df[hour_col].astype(str).str.strip()
    df, hh = df[hh.str.match(r"^\d")], hh[hh.str.match(r"^\d")]
    if hh.str.contains(":").all():   # "HH:MM", начало 5-минутного интервала
        offs = pd.to_timedelta(hh.str.slice(0, 2).astype(int), unit="h") + pd.to_timedelta(hh.str.slice(3, 5).astype(int), unit="m")
    else:                            # номер часа Hour Ending ("01" … "24")
        offs = pd.to_timedelta(pd.to_numeric(hh.str.slice(0, 2)) - 1, unit="h")
    branch = df.get("Branch Name ( Branch Type / From CA / To CA )", pd.Series("", index=df.index)).astype(str)
    lba = branch.str.extract(r"\(\w+[/,]([\w_]+)[/,]")[0]   # «(LN/ALTW/ALTW)»; в 2006 — «(XF,AEP,N/A)»
    names = df["Constraint Name"].astype(str)
    if "Constraint ID" in df:
        cid = pd.to_numeric(df["Constraint ID"], errors="coerce").astype("Int64")
    else:   # в старых отчётах ID нет: устойчивый номер из имени (вне диапазона настоящих ID)
        cid = (pd.util.hash_pandas_object(names, index=False) % 10 ** 12 + 10 ** 12).astype("Int64")
    contingency = df.get("Contingency Description", pd.Series("", index=df.index)).astype(str)
    return pd.DataFrame({
        "time_utc": market_day + offs.values + EST,
        "constraint_id": cid.values,
        "constraint_name": names.values,
        "branch": branch.values,
        "lba": lba.values,
        "contingency": contingency.values,
        "shadow_price": pd.to_numeric(df[price_col], errors="coerce").astype("float32").values,
    })


def task(kind, day):
    """kind: rt_lmp, da_lmp, rt_bc, da_bc. Возвращает (kind, day, статус)."""
    d = day.strftime("%Y%m%d")
    dest = OUT / kind / day.strftime("%Y") / f"{d}.parquet"
    if dest.exists():
        return kind, day, "есть"
    if kind == "rt_lmp":
        raw, status = fetch(f"{d}_rt_lmp_final.csv"), "final"
        if raw is None:
            raw, status = fetch(f"{d}_rt_lmp_prelim.csv"), "prelim"
        if raw is None:
            return kind, day, "нет файла"
        df = parse_lmp(raw, day)
        if status == "prelim":   # предварительные не кэшируем как окончательные
            dest = dest.with_name(f"{d}_prelim.parquet")
    elif kind == "da_lmp":
        raw, status = fetch(f"{d}_da_expost_lmp.csv"), "ok"
        if raw is None:
            return kind, day, "нет файла"
        df = parse_lmp(raw, day)
    else:   # *_bc: RT публикуется на следующий день, DA — накануне торгового дня
        shift = 1 if kind == "rt_bc" else -1
        pub = (day + dt.timedelta(days=shift)).strftime("%Y%m%d")
        raw, status = fetch(f"{pub}_{kind}.xls"), "ok"
        if raw is None:
            return kind, day, "нет файла"
        df = parse_bc(raw, kind[:2])
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest, compression="zstd", index=False)
    return kind, day, status


ARCHIVE = {"rt_lmp": "rt_lmp_final_csv", "da_lmp": "da_expost_lmp_csv", "rt_bc": "rt_bc_xls", "da_bc": "da_bc_xls"}


def task_month(kind, ym):
    """Архивный месяц: zip с дневными файлами → дневные parquet. Возвращает (kind, ym, статус)."""
    if kind in ("rt_lmp", "da_lmp"):
        y, m = int(ym[:4]), int(ym[4:])
        n_days = (dt.date(y + m // 12, m % 12 + 1, 1) - dt.date(y, m, 1)).days
        if all((OUT / kind / ym[:4] / f"{ym}{d:02d}.parquet").exists() for d in range(1, n_days + 1)):
            return kind, ym, "есть"
    done = OUT / kind / "_archive_done" / ym   # у ограничений не каждый день есть файл — отметка о месяце
    if done.exists():
        return kind, ym, "есть"
    raw = fetch(f"{ym}_{ARCHIVE[kind]}.zip")
    if raw is None:
        return kind, ym, "нет архива"
    z = zipfile.ZipFile(io.BytesIO(raw))
    days = {}
    for name in sorted(z.namelist()):
        try:
            if kind in ("rt_lmp", "da_lmp"):
                day = dt.datetime.strptime(re.match(r"(\d{8})", Path(name).name).group(1), "%Y%m%d")
                days[day.date()] = parse_lmp(z.read(name), day)
            else:
                df = parse_bc(z.read(name), kind[:2])
                for day, g in df.groupby((df.time_utc - EST).dt.date):
                    days.setdefault(day, []).append(g)
        except Exception as e:   # битый файл в архиве не должен ронять месяц
            print(f"    {kind} {name}: {e}", flush=True)
    for day, df in days.items():
        dest = OUT / kind / f"{day:%Y}" / f"{day:%Y%m%d}.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(df, list):   # ограничения дня могут лежать в двух соседних архивах
            parts = df + ([pd.read_parquet(dest)] if dest.exists() else [])
            df = pd.concat(parts, ignore_index=True).drop_duplicates()
        df.to_parquet(dest, compression="zstd", index=False)
    if kind.endswith("bc"):
        done.parent.mkdir(parents=True, exist_ok=True)
        done.touch()
    return kind, ym, f"{len(days)} дн."


def write_lba_table():
    rows = [{"lba": k, "state": s, "confidence": c} for k, (s, c) in LBA_STATES.items()]
    rows += [{"lba": k, "state": "", "confidence": "ext"} for k in sorted(EXTERNAL)]
    rows += [{"lba": h, "state": s, "confidence": "hub"} for h, s in HUB_STATES.items()]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "miso_lba_states.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default=None, help="по умолчанию — вчера")
    ap.add_argument("--kinds", default="rt_lmp,da_lmp,rt_bc,da_bc")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end) if args.end else dt.date.today() - dt.timedelta(days=1)
    days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    kinds = args.kinds.split(",")
    write_lba_table()

    arch = sorted({d.strftime("%Y%m") for d in days if d < dt.date(2023, 1, 1)})
    if arch:
        print(f"Архив: {len(arch)} мес. × {kinds}", flush=True)
        # цены — параллельно процессами (разбор CSV упирается в CPU); ограничения — по порядку месяцев,
        # потому что торговый день на стыке месяцев лежит в двух архивах и дописывается к уже сохранённому
        with ProcessPoolExecutor(args.workers) as ex:
            futs = [ex.submit(task_month, k, ym) for k in kinds if k.endswith("lmp") for ym in arch]
            for f in as_completed(futs):
                try:
                    k, ym, st = f.result()
                except Exception as e:   # месяц не скачался — допишется при повторном запуске
                    k, ym, st = "?", "?", f"ошибка: {e}"
                print(f"  {k} {ym}: {st}", flush=True)
        for k in [k for k in kinds if k.endswith("bc")]:
            for ym in arch:
                try:
                    st = task_month(k, ym)[2]
                except Exception as e:
                    st = f"ошибка: {e}"
                print(f"  {k} {ym}: {st}", flush=True)
        days = [d for d in days if d >= dt.date(2023, 1, 1)]

    jobs = [(k, d) for d in days for k in kinds]
    stats, errors = {}, []
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(task, k, d): (k, d) for k, d in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            k, d = futs[f]
            try:
                _, _, st = f.result()
            except Exception as e:  # не роняем весь прогон из-за одного дня
                st = "ошибка"
                errors.append(f"{k} {d}: {e}")
            stats[(k, st)] = stats.get((k, st), 0) + 1
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} за {time.time() - t0:.0f} с", flush=True)
    print("Итог:")
    for (k, st), n in sorted(stats.items()):
        print(f"  {k:7s} {st:10s} {n}")
    if errors:
        print("Ошибки (первые 20):", *errors[:20], sep="\n  ")


if __name__ == "__main__":
    main()
