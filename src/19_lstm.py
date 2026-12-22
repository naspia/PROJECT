"""Шаг 19: LSTM — третья модель к сравнению документа 08 (логит и бустинг, src/16).

Та же цель (аномалия: ≥ 10 % узлов зоны со скачком), те же пять блоков лет с зазором, та же обучающая выборка
(все аномалии + 10 % обычных часов с весом 10), те же подвыборки и сдвиговый нуль, что в src/16.

Отличие от бустинга — история рынка подаётся не ручными лагами, а последовательностью за 72 ч до t − h:
  шаг последовательности: доля аномалий в зоне (+ флаг пропуска), доля по рынку, температура, час (sin, cos)
                          [+ dH/dt зоны (log), Kp, Dst, Bz, V, Ey, AE — в варианте sw];
  «голова» на час t: зона (эмбеддинг), геомагнитная широта, календарь (sin/cos), праздник, погода, лаги недели
                     [+ все 13 признаков космической погоды в час t — «оракул», как в src/16].
Сеть: LSTM(32) → [h, голова, эмбеддинг зоны] → 64 → 1; Adam, до 8 эпох, ранняя остановка по 10 % обучения.

Выход: data/processed/ml/metrics_lstm_h*.csv, null_summary_lstm_h*.csv, storms_lstm_h*.csv, cache/oof_lstm_h*.npz
Запуск: python src/19_lstm.py [--horizon 1] [--shifts 10] [--quick]
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ml16 = _load("ml16", "16_ml_models.py")
OUT = ml16.OUT
L = 72
SEQ_SW = ["lg_dh30", "Hp60", "Dst", "Bz", "V", "Ey", "AE"]   # вариант hp60 src/16
HEAD = ["geomag_lat", "holiday", "temp", "temp_d24", "hdd", "cdd", "y_l168", "y_x168"]
EPOCHS, PATIENCE, BATCH = 8, 2, 2048
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(4)


# ---------- данные ----------

def zscore(a, rows):
    """Стандартизация по строкам обучения; пропуски → 0 (среднее). По столбцам на месте — 8 ГБ ОЗУ."""
    for j in range(a.shape[1]):
        c = a[:, j]
        r = c[rows]
        c -= np.nanmean(r)
        c /= np.nanstd(r) + 1e-6
        np.nan_to_num(c, copy=False)
    return a


class Data:
    def __init__(self, tab, S, h):
        self.tab, self.S, self.h = tab, S, h
        A, H, Z = tab["A"], tab["H"], tab["Z"]
        hours = tab["hours"] - pd.Timedelta(hours=6)
        ang = 2 * np.pi * hours.hour.to_numpy() / 24
        y = A["y"]
        self.seq_base = np.stack([np.nan_to_num(y), np.isnan(y).astype(np.float32),
                                  np.broadcast_to(np.nan_to_num(A["sys"])[:, None], (H, Z)),
                                  np.nan_to_num((A["temp"] - np.nanmean(A["temp"])) / np.nanstd(A["temp"])),
                                  np.broadcast_to(np.sin(ang)[:, None], (H, Z)),
                                  np.broadcast_to(np.cos(ang)[:, None], (H, Z))], -1).astype(np.float32)
        names = tab["names"]
        X = tab["X"]
        cal = []
        for n, per in (("hour", 24), ("dow", 7), ("month", 12)):
            a = 2 * np.pi * X[:, names.index(n)] / per
            cal += [np.sin(a), np.cos(a)]
        self.head_base = np.concatenate([X[:, [names.index(n) for n in HEAD]], np.stack(cal, 1)], 1).astype(np.float32)
        self.zone = X[:, names.index("zone")].astype(np.int64)
        del tab["X"]   # дальше src/16 нужны только индексы и цель
        self.shift, self.seq_sw, self.head_sw, self.head = None, None, None, None

    def set_shift(self, shift_h):
        """Признаки космической погоды (последовательность и голова), при нулевом сдвиге — сдвинутые на shift_h."""
        if self.shift == shift_h:
            return
        self.shift, self.seq_sw, self.head_sw = shift_h, None, None
        S = self.S
        seq = []
        for n in SEQ_SW:
            a = np.ascontiguousarray(S[n]).astype(np.float32)
            a = (a - np.nanmean(a)) / (np.nanstd(a) + 1e-6)
            seq.append(np.nan_to_num(np.roll(a, shift_h, axis=0) if shift_h else a))
        self.seq_sw = np.stack(seq, -1)
        self.head_sw = ml16.sw_matrix(self.tab, S, shift_h=shift_h)

    def fold(self, train_rows, sw):
        self.head = None
        if sw:
            self.set_shift(0 if self.shift is None else self.shift)
            head = np.concatenate([self.head_base, self.head_sw], 1)
        else:
            head = self.head_base.copy()
        self.head = zscore(head, train_rows)
        self.sw = sw

    def batch(self, rows):
        t = self.tab
        hi, z = t["hour_idx"][rows], t["idx"][rows] % t["Z"]
        steps = np.clip(hi[:, None] - self.h - L + 1 + np.arange(L), 0, None)
        seq = self.seq_base[steps, z[:, None]]
        if self.sw:
            seq = np.concatenate([seq, self.seq_sw[steps, z[:, None]]], -1)
        return (torch.from_numpy(seq).to(DEV), torch.from_numpy(self.head[rows]).to(DEV),
                torch.from_numpy(self.zone[rows]).to(DEV))


# ---------- сеть ----------

class Net(nn.Module):
    def __init__(self, fs, fh, nz, hid=32):
        super().__init__()
        self.lstm = nn.LSTM(fs, hid, batch_first=True)
        self.emb = nn.Embedding(nz, 8)
        self.out = nn.Sequential(nn.Linear(hid + fh + 8, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, seq, head, zone):
        _, (hn, _) = self.lstm(seq)
        return self.out(torch.cat([hn[-1], head, self.emb(zone)], 1)).squeeze(1)


def predict(net, D, rows):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 8192):
            out.append(torch.sigmoid(net(*D.batch(rows[i:i + 8192]))).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def fit_predict(D, ix, w, test_rows, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = D.tab["y"]
    val = rng.random(len(ix)) < 0.1
    tr, va, wtr, wva = ix[~val], ix[val], w[~val], w[val]
    s, hd, _ = D.batch(tr[:2])
    net = Net(s.shape[-1], hd.shape[-1], D.tab["Z"]).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    best, bad, state = np.inf, 0, None
    for ep in range(EPOCHS):
        net.train()
        perm = rng.permutation(len(tr))
        for i in range(0, len(tr), BATCH):
            b = perm[i:i + BATCH]
            logit = net(*D.batch(tr[b]))
            yt = torch.from_numpy(y[tr[b]].astype(np.float32)).to(DEV)
            wt = torch.from_numpy(wtr[b].astype(np.float32)).to(DEV)
            loss = (lossf(logit, yt) * wt).sum() / wt.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        p = np.clip(predict(net, D, va), 1e-6, 1 - 1e-6)
        yv = y[va]
        vl = -(wva * (yv * np.log(p) + (1 - yv) * np.log(1 - p))).sum() / wva.sum()
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(state)
    return predict(net, D, test_rows)


def oof(D, sw, quick=False):
    y = D.tab["y"]
    p = np.full(len(y), np.nan, np.float32)
    for i, (name, train, test) in enumerate(ml16.fold_masks(D.tab)):
        ix, w = ml16.subsample(y, train, i)   # те же строки, что у логита и бустинга
        D.fold(ix, sw)
        t0 = time.time()
        p[test] = fit_predict(D, ix, w, np.flatnonzero(test), i)
        print(f"  {'sw' if sw else 'base'} {name}: {time.time() - t0:.0f} с", flush=True)
        if quick:
            print(ml16.metrics(y[test], p[test]))
            break
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--shifts", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="один блок, вариант base — для замера времени")
    a = ap.parse_args()
    h = a.horizon
    t0 = time.time()
    tab, S = ml16.build(h)
    D = Data(tab, S, h)
    y = tab["y"]
    print(f"данные готовы, {time.time() - t0:.0f} с, устройство {DEV}", flush=True)
    if a.quick:
        oof(D, False, quick=True)
        return

    storms = pd.read_csv(ml16.PROC / "storm_catalog.csv", parse_dates=["dst_min_time", "onset_time", "recovery_time"])
    storms = storms[(storms.dst_min <= -100) & (storms.dst_min_time >= tab["hours"][0])]
    subs = ml16.subsets(tab, S, storms)
    cache = OUT / "cache" / f"oof_lstm_h{h}.npz"
    if cache.exists():
        P = dict(np.load(cache))
    else:
        P = {"lstm_base": oof(D, False), "lstm_sw": oof(D, True)}
        np.savez(cache, **P)
    rows = []
    for key, p in P.items():
        f = key.split("_", 1)[1]
        for sname, m in subs.items():
            r = {"модель": "lstm", "признаки": f, "подвыборка": sname, **ml16.metrics(y[m], p[m])}
            if f == "sw":
                r.update(ml16.gain(y, P["lstm_base"], p, m))
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"metrics_lstm_h{h}.csv", index=False, float_format="%.5f")
    print(res.round(4).to_string(index=False), flush=True)

    # нуль: те же сдвиги, что в src/16 (первые --shifts из того же генератора)
    rng = np.random.default_rng(16)
    ks = rng.choice(np.arange(8, tab["H"] // 168 - 8), 20, replace=False)[:a.shifts]
    nrows = []
    for j, k in enumerate(ks):
        f = OUT / "cache" / f"null_lstm_h{h}_{int(k)}.npz"
        if f.exists():
            p = np.load(f)["lstm"]
        else:
            D.set_shift(int(k) * 168)
            p = oof(D, True)
            np.savez(f, lstm=p)
        for sname, mask in ml16.subsets(tab, S, storms, int(k) * 168).items():
            nrows.append({"сдвиг, нед": int(k), "модель": "lstm", "подвыборка": sname,
                          **ml16.gain(y, P["lstm_base"], p, mask)})
        print(f"сдвиг {j + 1}/{len(ks)} ({int(k)} нед), {time.time() - t0:.0f} с", flush=True)
    null = pd.DataFrame(nrows)
    null.to_csv(OUT / f"null_lstm_h{h}.csv", index=False, float_format="%.5f")
    real = res[res.признаки == "sw"].set_index("подвыборка")
    summ = []
    for sname, g in null.groupby("подвыборка"):
        for c in ("ΔLL %", "ΔPR-AUC"):
            v = real.loc[sname, c]
            summ.append({"модель": "lstm", "подвыборка": sname, "метрика": c, "реальная": v,
                         "нуль 5 %": g[c].quantile(.05), "нуль медиана": g[c].median(), "нуль 95 %": g[c].quantile(.95),
                         "p (лучше нуля)": (1 + (g[c] >= v).sum()) / (1 + len(g)),
                         "p (хуже нуля)": (1 + (g[c] <= v).sum()) / (1 + len(g))})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / f"null_summary_lstm_h{h}.csv", index=False, float_format="%.4f")
    print(summ.round(3).to_string(index=False))

    st = ml16.storm_table(tab, storms, P, models=("lstm",))
    st.to_csv(OUT / f"storms_lstm_h{h}.csv", index=False, float_format="%.3f")
    print(f"lstm: бурь {len(st)}, прирост > 0 в {(st['lstm: ΔLL %'] > 0).sum()}, медиана {st['lstm: ΔLL %'].median():+.2f} %")


if __name__ == "__main__":
    main()
