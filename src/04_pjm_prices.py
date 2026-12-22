"""Шаг 4 конвейера: цены и ограничения PJM через Data Miner 2 API.

Нужен бесплатный ключ: зарегистрироваться на https://apiportal.pjm.com/, подписаться на продукт
«Data Miner 2», скопировать Primary key и задать переменную окружения:
    export PJM_API_KEY=...      (ключ в код и в git не класть)

Ограничения PJM для не-членов: не более 6 запросов в минуту (скрипт выдерживает паузу 11 с),
до 50 000 строк за запрос. Условия Data Miner запрещают распространять данные и производные
от них без членства в PJM. Поэтому сырые выгрузки не публикуем, в статье даём только
агрегаты, графики и ссылку на источник.

Потоки (feed):
  * rt_hrl_lmps       — RT LMP почасовые: total_lmp_rt, congestion_price_rt, marginal_loss_price_rt
  * da_hrl_lmps       — DA LMP почасовые (аналогичные поля *_da)
  * rt_marginal_value — связывающие ограничения RT и их теневые цены
  * da_marginal_value — то же для DA
Для LMP по умолчанию берём только узлы типов ZONE и HUB. Зоны PJM привязаны к штатам
(PJM_ZONE_STATES ниже). Все ~11 тыс. pnode за 4 года при лимите 6 запросов/мин качались бы сутками.

Выход: data/processed/pjm/<feed>/<YYYY-MM>.parquet
Запуск: python src/04_pjm_prices.py --start 2023-01 [--end 2026-10] [--feeds rt_hrl_lmps,da_hrl_lmps]
ВНИМАНИЕ: скрипт ещё не проверен на живом ключе — при первом запуске смотреть на ошибки.
"""
import argparse
import datetime as dt
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "pjm"
API = "https://api.pjm.com/api/v1/"
PAUSE_S = 11          # 6 запросов в минуту для не-членов PJM
ROWS = 50000

LMP_FEEDS = {"rt_hrl_lmps", "da_hrl_lmps"}
DEFAULT_FEEDS = "rt_hrl_lmps,da_hrl_lmps,rt_marginal_value,da_marginal_value"

# Зона PJM → основной штат (часть зон охватывает несколько штатов)
PJM_ZONE_STATES = {
    "AECO": "NJ", "JCPL": "NJ", "PSEG": "NJ", "RECO": "NJ", "BGE": "MD", "PEPCO": "MD/DC",
    "DPL": "DE/MD", "METED": "PA", "PECO": "PA", "PENELEC": "PA", "PPL": "PA", "DUQ": "PA",
    "APS": "PA/MD/WV/VA", "AEP": "OH/WV/VA/IN/MI/KY", "ATSI": "OH/PA", "DAY": "OH", "DEOK": "OH/KY",
    "OVEC": "OH", "COMED": "IL", "DOM": "VA/NC", "EKPC": "KY",
}


def get(feed, params, key):
    url = API + feed + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Ocp-Apim-Subscription-Key": key, "Accept": "application/json"})
    for k in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit(f"PJM отклонил ключ ({e.code}). Проверьте PJM_API_KEY и подписку на Data Miner 2.")
            time.sleep(PAUSE_S * (k + 2))   # 429/5xx — ждём дольше
    raise RuntimeError(f"не удалось получить {feed} {params}")


def month_ranges(ym, feed):
    """Диапазоны datetime_beginning_ept на месяц. LMP-данные старше 731 дня PJM хранит в архиве,
    и запрос, пересекающий границу архива, отклоняется (API Guide, разд. «Archiving»), — режем по ней."""
    start = dt.datetime.strptime(ym, "%Y-%m")
    end = (start.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    cuts = [start, end]
    if feed in LMP_FEEDS:
        archive = dt.datetime.combine(dt.date.today() - dt.timedelta(days=731), dt.time())
        if start < archive < end:
            cuts = [start, archive, end]
    return [f"{a:%m/%d/%Y %H:%M}to{b - dt.timedelta(minutes=1):%m/%d/%Y %H:%M}"
            for a, b in zip(cuts, cuts[1:])]


def download_month(feed, ym, key, types):
    dest = OUT / feed / f"{ym}.parquet"
    if dest.exists():
        return "есть"
    rows = []
    type_list = types if feed in LMP_FEEDS else [None]
    for rng in month_ranges(ym, feed):
        for t in type_list:
            start_row = 1
            while True:
                params = {"datetime_beginning_ept": rng, "rowCount": ROWS, "startRow": start_row}
                if t:
                    params["type"] = t   # в архиве фильтр по типу pnode разрешён, по конкретному pnode — нет
                data = get(feed, params, key)
                items = data.get("items", [])
                rows.extend(items)
                time.sleep(PAUSE_S)
                if len(items) < ROWS:
                    break
                start_row += ROWS
    if not rows:
        return "пусто"
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c.startswith("datetime_"):
            df[c] = pd.to_datetime(df[c])
    if "datetime_beginning_utc" in df:
        df = df.rename(columns={"datetime_beginning_utc": "time_utc"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest, compression="zstd", index=False)
    return f"{len(df)} строк"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01")
    ap.add_argument("--end", default=None, help="по умолчанию — текущий месяц")
    ap.add_argument("--feeds", default=DEFAULT_FEEDS)
    ap.add_argument("--types", default="ZONE,HUB", help="типы pnode для LMP-потоков")
    args = ap.parse_args()
    key = os.environ.get("PJM_API_KEY")
    if not key:
        raise SystemExit("Нет PJM_API_KEY. См. инструкцию в начале файла.")

    months = pd.period_range(args.start, args.end or dt.date.today().strftime("%Y-%m"), freq="M")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"zone": z, "states": s} for z, s in PJM_ZONE_STATES.items()]).to_csv(
        OUT / "pjm_zone_states.csv", index=False)
    for feed in args.feeds.split(","):
        for m in months:
            st = download_month(feed, str(m), key, args.types.split(","))
            print(f"{feed:18s} {m}  {st}", flush=True)


if __name__ == "__main__":
    main()
