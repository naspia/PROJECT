"""Сборщик оперативных данных NOAA SWPC, которые хранятся на сервере всего несколько часов.

Что сохраняется (data/raw/swpc_live/):
  * efield/<YYYYMMDD>/*.json.gz — карта геоэлектрического поля Ex, Ey (мВ/км), сетка 0.5°×0.5° по США.
    Продукт InterMagEarthScope = магнитометры INTERMAGNET + 3D МТ-импедансы EarthScope (EMTF).
    На сервере держится ~12 ч (≈700 файлов с шагом 1 мин), поэтому без сборщика архива не будет.
    В спокойные периоды пишем каждый 10-й файл, при Kp >= 5 — все минутные.
  * rtsw/, kp1m/, dst/, alerts/ — снимки 1-минутного солнечного ветра (L1), Kp, Dst (Kyoto quicklook)
    и текстов предупреждений NOAA. Снимки перекрываются, дубликаты убираются при сборке признаков.

Запуск каждые 10 мин (crontab -e):
  */10 * * * * cd "<папка проекта>" && python3 src/02_collect_realtime.py >> data/raw/swpc_live/collector.log 2>&1
Каталог можно вынести из iCloud: SWPC_LIVE_DIR=/путь python3 src/02_collect_realtime.py
"""
import datetime as dt
import gzip
import json
import os
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SWPC_LIVE_DIR", ROOT / "data" / "raw" / "swpc_live"))
BASE = "https://services.swpc.noaa.gov"
EFIELD_PRODUCT = "InterMagEarthScope"
SNAPSHOTS = {
    "rtsw": ["/json/rtsw/rtsw_mag_1m.json", "/json/rtsw/rtsw_wind_1m.json"],
    "kp1m": ["/json/planetary_k_index_1m.json"],
    "dst": ["/products/kyoto-dst.json"],
    "alerts": ["/products/alerts.json"],
}


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return r.read()


def save_gz(data, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wb") as f:
        f.write(data)


def current_kp():
    rows = json.loads(get("/json/planetary_k_index_1m.json"))
    return max(float(r.get("estimated_kp") or r.get("kp_index") or 0) for r in rows[-180:])


def collect_efield(storm):
    listing = get(f"/json/lists/rgeojson/{EFIELD_PRODUCT}/").decode()
    names = sorted(set(re.findall(r'href="(\d{8}T\d{6}-[^"]+\.json)"', listing)))
    n = 0
    for name in names:
        minute = int(name[11:13])
        if not storm and minute % 10:
            continue
        dest = OUT / "efield" / name[:8] / (name + ".gz")
        if dest.exists():
            continue
        save_gz(get(f"/json/lists/rgeojson/{EFIELD_PRODUCT}/{name}"), dest)
        n += 1
    return n, len(names)


def main():
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M")
    kp = current_kp()
    storm = kp >= 5
    for kind, paths in SNAPSHOTS.items():
        for p in paths:
            save_gz(get(p), OUT / kind / f"{now}_{Path(p).stem}.json.gz")
    n, total = collect_efield(storm)
    print(f"{now} Kp_max(3ч)={kp:.2f} storm={storm} efield: +{n} (на сервере {total})")


if __name__ == "__main__":
    main()
