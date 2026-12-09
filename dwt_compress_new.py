"""
DWT compression for water meter time series (horizontal / along-time), v2.

Each meter's series is placed on a fixed 6-hour grid and stored as two sparse parts:

  coarse  Haar DWT coefficients at levels >= COARSE_LEVEL plus the approximation.
          These carry the local mean over 8-day blocks and longer, which is where
          slow leaks and baseline shifts live.
  spikes  The largest 6-hour deviations from the coarse reconstruction, stored as
          (time index, value). A one-chunk burst costs 1 value here instead of
          ~5 fine Haar coefficients.

A budget of `keep * n` values per meter is split between the two parts
(`coarse_frac` to coarse, the rest to spikes). All values are quantized with a
step of `qstep * std(meter)`, and indices are stored as uint16 deltas, one parquet
row per meter. On the tuning sample this beats plain top-k on every axis:
smaller files, better leak and burst survival, lower error on normal usage.

The original method is still available as Codec(method="topk", qstep=None) so you
can reproduce earlier results and compare.

Install:  pip install PyWavelets polars numpy matplotlib
          (NOT `pip install pywaves`, which is an unrelated blockchain library)

Usage:
  python dwt_compress.py --inspect
  python dwt_compress.py --sample 300 --keep 0.02 0.05 0.08      # quick sweep
  python dwt_compress.py --out dwt_full --keep 0.02 0.05 0.08    # full dataset
  python dwt_compress.py --target-cr 20                           # find keep for a CR
"""
from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pywt

# ---- Column config: edit to match chunked_injected.parquet ----
METER_COL = "meter_id"
TIME_COL = "timestamp_utc"
VALUE_COL = "usage_m3"
ANOMALY_COL = "is_anomaly"  # boolean label from injection; None if absent
INJECTED_COL = "injected_m3"
ANOMALY_ID_COL = "anomaly_id"
BURST_COL = "is_burst"

GRID_EVERY = timedelta(hours=6)  # chunk length
RESOLUTION_M3 = 0.0000283168      # 0.001 ft3: finest meter resolution, for the lossless baseline
MODE = "periodization"

# Defaults tuned on the 490 injected anomalies + 500 random meters (see notebook)
DEFAULTS = dict(method="split", wavelet="haar", keep=0.05, coarse_level=6,
                coarse_frac=0.75, spike_frac=1.0, qstep=0.2, protect=0)


# ---------------------------------------------------------------------------
# Codec
# ---------------------------------------------------------------------------
class Codec:
    """Compress / decompress one series of fixed length n.

    method="split" (new):
        keep         values stored per sample (0.05 = 5% of n)
        coarse_level Haar levels >= this are "coarse" (level j detail spans 2^j chunks,
                     so 6 -> 64 chunks = 16 days; coarse part resolves 8-day means)
        coarse_frac  share of the budget for the largest coarse coefficients; any
                     budget the coarse pool can't use goes to spikes
        spike_frac   share of the remaining budget stored as time-domain spikes; the
                     rest goes to the largest fine Haar coefficients (1.0 = spikes only)
        qstep        quantization step as a fraction of the meter's std (None = float32)
    method="topk" (original): keep the `keep * n` largest coefficients, always
        keeping the approximation plus `protect` coarsest detail levels.
    """

    def __init__(self, n: int, **kw):
        cfg = {**DEFAULTS, **kw}
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise TypeError(f"unknown Codec options: {sorted(unknown)}")
        self.cfg, self.n = cfg, n
        for k, v in cfg.items():
            setattr(self, k, v)
        self.J = pywt.dwt_max_level(n, pywt.Wavelet(self.wavelet).dec_len)
        self.sizes = [c.size for c in pywt.wavedec(np.zeros(n), self.wavelet, level=self.J, mode=MODE)]
        self.n_coef = sum(self.sizes)
        # level of each flat coefficient: approximation -> J, details J..1
        self.lev = np.concatenate([np.full(s, self.J if i == 0 else self.J - i + 1)
                                   for i, s in enumerate(self.sizes)])
        n_forced = self.sizes[0] if self.method == "split" else sum(self.sizes[:1 + min(self.protect, self.J)])
        self.forced = np.arange(n_forced)
        is_coarse = self.lev >= self.coarse_level
        self.coarse_pool = np.flatnonzero(is_coarse)[n_forced:] if self.method == "split" else None
        self.fine_pool = np.flatnonzero(~is_coarse)

    # -- helpers --
    def _dwt(self, x):
        return np.concatenate(pywt.wavedec(x, self.wavelet, level=self.J, mode=MODE))

    def _idwt(self, flat):
        return pywt.waverec(np.split(flat, np.cumsum(self.sizes)[:-1]), self.wavelet, mode=MODE)[:self.n]

    @staticmethod
    def _top(pool, mag, k):
        if k <= 0 or pool.size == 0:
            return np.array([], dtype=np.int64)
        k = min(k, pool.size)
        return pool[np.argpartition(mag[pool], -k)[-k:]]

    def _q(self, v, step):
        if step is None:
            return v.astype(np.float32)
        q = np.round(v / step)
        if np.abs(q).max(initial=0) >= 2 ** 31:
            raise OverflowError("quantized value out of int32 range; raise qstep")
        return q.astype(np.int32)

    def _spikes(self, sidx, vals):
        """Each spike is a delta minus its mean over the dyadic block of B = 2^(coarse_level-1)
        chunks (the fine-level Haar projection of one chunk), so spikes never change block
        totals and the coarse part keeps the volume right."""
        out = np.zeros(self.n)
        if len(sidx) == 0:
            return out
        B = 2 ** (self.coarse_level - 1) if self.method == "split" else 1
        np.add.at(out, sidx, vals)
        if B > 1:
            blk = sidx // B
            sums = np.bincount(blk, weights=vals, minlength=-(-self.n // B))
            size = np.minimum(B, self.n - np.arange(sums.size) * B)
            out -= np.repeat(sums / size, B)[:self.n]
        return out

    def _dq(self, q, step):
        return q.astype(np.float64) * step if step is not None else q.astype(np.float64)

    # -- encode / decode --
    def encode(self, x: np.ndarray, obs: np.ndarray | None = None) -> dict:
        """x: series on the grid (gaps already filled). obs: True where a reading exists.
        Returns a record dict: step, cidx, cq, sidx, sq."""
        obs = np.ones(self.n, bool) if obs is None else obs
        xo = x[obs]
        scale = max(float(xo.std()), 1e-3 * float(np.abs(xo).mean()), 1e-9) if xo.size else 1e-9
        step = None if self.qstep is None else np.float32(self.qstep * scale)
        flat = self._dwt(x)
        k = max(1, math.ceil(self.keep * self.n))
        mag = np.abs(flat)
        sidx = np.array([], dtype=np.int64)
        sq = self._q(np.array([]), step)

        if self.method == "topk":
            rest = np.setdiff1d(np.arange(self.n_coef), self.forced)
            cidx = np.sort(np.concatenate([self.forced, self._top(rest, mag, k - self.forced.size)]))
            cq = self._q(flat[cidx], step)
        else:
            budget = k - self.forced.size
            kc = min(self.coarse_pool.size, int(round(budget * self.coarse_frac)))
            kf = max(0, budget - kc)
            ks = int(round(kf * self.spike_frac))
            cidx = np.sort(np.concatenate([self.forced, self._top(self.coarse_pool, mag, kc)]))
            cq = self._q(flat[cidx], step)
            if kf > 0:
                cf = np.zeros(self.n_coef)
                cf[cidx] = self._dq(cq, step)
                r1 = np.where(obs, x - self._idwt(cf), 0.0)  # what the coarse part misses
                sidx = np.sort(self._top(np.flatnonzero(obs), np.abs(r1), ks))
                B = 2 ** (self.coarse_level - 1)
                sq = self._q(r1[sidx] * B / (B - 1), step)  # value at the chunk after block compensation
                if kf - ks > 0:
                    r2 = r1 - self._spikes(sidx, self._dq(sq, step))
                    f2 = self._dwt(r2)
                    fidx = self._top(self.fine_pool, np.abs(f2), kf - ks)
                    order = np.argsort(np.concatenate([cidx, fidx]))
                    cidx = np.concatenate([cidx, fidx])[order]
                    cq = np.concatenate([cq, self._q(f2[fidx], step)])[order]
        if step is not None:  # zeros after quantization carry nothing
            keep_c = cq != 0
            keep_c[: self.sizes[0]] = True
            cidx, cq = cidx[keep_c], cq[keep_c]
            sidx, sq = sidx[sq != 0], sq[sq != 0]
        return dict(step=step, cidx=cidx.astype(np.int64), cq=cq, sidx=sidx.astype(np.int64), sq=sq)

    def decode(self, rec: dict, clip: bool = True) -> np.ndarray:
        """clip=True: negative reconstructions set to 0 (usage can't be negative), which
        biases totals up by ~2%. clip=False keeps meter totals within ~0.2%."""
        flat = np.zeros(self.n_coef)
        flat[rec["cidx"]] = self._dq(rec["cq"], rec["step"])
        xr = self._idwt(flat)
        xr += self._spikes(rec["sidx"], self._dq(rec["sq"], rec["step"]))
        return np.clip(xr, 0, None) if clip else xr

    def n_values(self, rec):
        return len(rec["cidx"]) + len(rec["sidx"])

    def roundtrip(self, x, obs=None, clip=True):
        rec = self.encode(x, obs)
        return self.decode(rec, clip), rec

    def to_json(self):
        return json.dumps({**self.cfg, "n": self.n})

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        return cls(d.pop("n"), **d)


def pack(ids, recs, missing) -> pl.DataFrame:
    """One row per meter. Indices as uint16 deltas (n < 65536), values int32 (or float32)."""
    def deltas(a):
        return np.diff(a, prepend=0).astype(np.uint16)
    quant = recs[0]["step"] is not None
    vt = pl.Int32 if quant else pl.Float32
    lst = lambda name, vals, dt: pl.Series(name, [v.tolist() for v in vals], dtype=pl.List(dt))
    df = pl.DataFrame([
        pl.Series(METER_COL, list(ids), dtype=pl.String),
        lst("cidx", [deltas(r["cidx"]) for r in recs], pl.UInt16),
        lst("cq", [r["cq"] for r in recs], vt),
        lst("sidx", [deltas(r["sidx"]) for r in recs], pl.UInt16),
        lst("sq", [r["sq"] for r in recs], vt),
        lst("miss", [np.asarray(m, np.uint16) for m in missing], pl.UInt16),
    ])
    if quant:
        df = df.with_columns(pl.Series("step", [r["step"] for r in recs], pl.Float32))
    return df


def unpack(row: dict) -> tuple[dict, np.ndarray]:
    rec = dict(step=row.get("step"),
               cidx=np.cumsum(np.asarray(row["cidx"], np.int64)), cq=np.asarray(row["cq"]),
               sidx=np.cumsum(np.asarray(row["sidx"], np.int64)), sq=np.asarray(row["sq"]))
    return rec, np.asarray(row["miss"], np.int64)


def parquet_bytes(df: pl.DataFrame) -> int:
    b = io.BytesIO()
    df.write_parquet(b, compression="zstd")
    return b.tell()


# ---------------------------------------------------------------------------
# Grid loading
# ---------------------------------------------------------------------------
def grid_spec(lf: pl.LazyFrame):
    """(t0, n_slots) of the fixed grid that covers every reading."""
    t = lf.select(pl.col(TIME_COL).min().alias("a"), pl.col(TIME_COL).max().alias("b")).collect()
    t0, t1 = t["a"][0], t["b"][0]
    return t0, int((t1 - t0) / GRID_EVERY) + 1


def _fill_gaps(X):
    """Forward fill NaNs along time, then back fill leading NaNs; all-NaN rows -> 0."""
    m, n = X.shape
    def ffill(A):
        idx = np.where(~np.isnan(A), np.arange(n), 0)
        np.maximum.accumulate(idx, axis=1, out=idx)
        return A[np.arange(m)[:, None], idx]
    X = ffill(X)
    X = ffill(X[:, ::-1])[:, ::-1]
    return np.nan_to_num(X, nan=0.0)


def grid_times(t0, n):
    """numpy datetime64 timestamps of the grid (UTC, naive)."""
    base = np.datetime64(t0.replace(tzinfo=None), "s")
    return base + np.arange(n) * np.timedelta64(int(GRID_EVERY.total_seconds()), "s")


def load_grid(lf: pl.LazyFrame, meters, t0, n, truth=False):
    """Dense (meters x n) arrays. Gaps are forward/back filled for the encoder and
    flagged in OBS so they are excluded from metrics and from the decoded output."""
    cols = [METER_COL, TIME_COL, VALUE_COL]
    if truth:
        cols += [INJECTED_COL, ANOMALY_ID_COL, BURST_COL]
    df = (lf.filter(pl.col(METER_COL).is_in(list(meters)))
            .select(cols)
            .with_columns(((pl.col(TIME_COL) - pl.lit(t0)).dt.total_seconds()
                           // int(GRID_EVERY.total_seconds())).cast(pl.Int64).alias("_slot"))
            .collect())
    ids = list(meters)
    row = df[METER_COL].replace_strict({m: i for i, m in enumerate(ids)}, return_dtype=pl.Int64).to_numpy()
    slot = df["_slot"].to_numpy()
    X = np.full((len(ids), n), np.nan)
    X[row, slot] = df[VALUE_COL].to_numpy()
    OBS = ~np.isnan(X)
    X = _fill_gaps(X)
    out = dict(ids=ids, X=X, OBS=OBS)
    if truth:
        INJ = np.zeros((len(ids), n)); INJ[row, slot] = df[INJECTED_COL].fill_null(0).to_numpy()
        AID = np.full((len(ids), n), -1, np.int64); AID[row, slot] = df[ANOMALY_ID_COL].fill_null(-1).to_numpy()
        BUR = np.zeros((len(ids), n), bool); BUR[row, slot] = df[BURST_COL].fill_null(False).to_numpy()
        out.update(INJ=INJ, AID=AID, BURST=BUR)
    return out


def _meters(lf, sample=None, seed=42):
    m = lf.select(pl.col(METER_COL).unique().sort()).collect()[METER_COL]
    if sample:
        m = m.sample(min(sample, m.len()), seed=seed)
    return m.to_list()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def meter_metrics(x, xr, obs):
    x, xr = x[obs], xr[obs]
    if x.size == 0:
        return {}
    e = float(np.sqrt(np.mean((x - xr) ** 2)))
    sd, rg, tot = float(x.std()), float(x.max() - x.min()), float(x.sum())
    return dict(rmse=e,
                nrmse_std=e / sd if sd > 0 else 0.0,      # 1.0 = no better than the meter's mean
                nrmse_range=e / rg if rg > 0 else 0.0,    # original metric
                energy_retained=1 - float(np.sum((x - xr) ** 2) / max(np.sum(x ** 2), 1e-12)),
                volume_err=abs(float(xr.sum()) - tot) / tot if tot > 0 else 0.0)


def baseline_bytes(G) -> dict:
    """Same rows as stored, sorted by meter/time: float32 values and lossless integer
    counts at RESOLUTION_M3, both zstd parquet with the meter id column."""
    ids = np.repeat(np.array(G["ids"], dtype=object), G["OBS"].sum(1))
    v = G["X"][G["OBS"]]
    f32 = pl.DataFrame({METER_COL: ids, VALUE_COL: v.astype(np.float32)})
    i32 = pl.DataFrame({METER_COL: ids, "counts": np.round(v / RESOLUTION_M3).astype(np.int64)}) \
            .with_columns(pl.col("counts").cast(pl.Int32))
    return dict(f32=parquet_bytes(f32), int=parquet_bytes(i32))


# ---------------------------------------------------------------------------
# Full-dataset compression
# ---------------------------------------------------------------------------
def _kdir(out_dir, label):
    return Path(out_dir) / label


def default_label(cfg):
    if cfg.get("method", "split") == "topk":
        return f"topk_keep{cfg['keep']:g}" + (f"_p{cfg['protect']}" if cfg.get("protect") else "") \
               + ("_f32" if cfg.get("qstep", 0.2) is None else "")
    return f"split_keep{cfg['keep']:g}"


def run(path, out_dir, keeps=(0.05,), batch_size=1000, sample=None, **codec_kw):
    """Compress every meter (or a sample) at each keep ratio. Reads each batch once.
    Writes <out_dir>/<label>/{codec.json, coefs/part_*.parquet, metrics.parquet}.
    Returns one summary row per keep (disk CRs included)."""
    t0_clock = time.time()
    lf = pl.scan_parquet(path)
    t0, n = grid_spec(lf)
    meters = _meters(lf, sample)
    n_batches = math.ceil(len(meters) / batch_size)
    codecs = {k: Codec(n, **{**codec_kw, "keep": k}) for k in keeps}
    labels = {k: default_label(c.cfg) for k, c in codecs.items()}
    print(f"{len(meters):,} meters | {n_batches} batches | grid {n} x {GRID_EVERY} from {t0} | keep={list(keeps)}")
    for k, c in codecs.items():
        d = _kdir(out_dir, labels[k])
        shutil.rmtree(d / "coefs", ignore_errors=True)
        (d / "coefs").mkdir(parents=True)
        (d / "codec.json").write_text(json.dumps({"codec": json.loads(c.to_json()), "t0": str(t0),
                                                  "t0_epoch_s": t0.timestamp(),
                                                  "every_s": GRID_EVERY.total_seconds()}))
    metrics = {k: [] for k in keeps}
    base = {"f32": 0, "int": 0}
    for bi in range(n_batches):
        batch = meters[bi * batch_size:(bi + 1) * batch_size]
        G = load_grid(lf, batch, t0, n, truth=False)
        for key, v in baseline_bytes(G).items():
            base[key] += v
        for k, c in codecs.items():
            recs = []
            for i, mid in enumerate(G["ids"]):
                xr, rec = c.roundtrip(G["X"][i], G["OBS"][i])
                recs.append(rec)
                metrics[k].append({METER_COL: mid, "n_obs": int(G["OBS"][i].sum()),
                                   "n_values": c.n_values(rec), **meter_metrics(G["X"][i], xr, G["OBS"][i])})
            pack(G["ids"], recs, [np.flatnonzero(~o) for o in G["OBS"]]) \
                .write_parquet(_kdir(out_dir, labels[k]) / "coefs" / f"part_{bi:05d}.parquet", compression="zstd")
        el = time.time() - t0_clock
        print(f"\rbatch {bi + 1}/{n_batches}  elapsed {el:.0f}s  eta {el / (bi + 1) * (n_batches - bi - 1):.0f}s   ",
              end="", flush=True)
    print()
    rows = []
    for k in keeps:
        d = _kdir(out_dir, labels[k])
        m = pl.DataFrame(metrics[k])
        m.write_parquet(d / "metrics.parquet")
        mb = sum(f.stat().st_size for f in (d / "coefs").glob("*.parquet"))
        rows.append({"label": labels[k], "keep": k, "meters": m.height,
                     "values_per_meter": m["n_values"].mean(),
                     "disk_mb": mb / 1e6, "baseline_f32_mb": base["f32"] / 1e6, "baseline_int_mb": base["int"] / 1e6,
                     "disk_cr_f32": base["f32"] / mb, "disk_cr_int": base["int"] / mb,
                     "median_nrmse_std": m["nrmse_std"].median(), "median_nrmse_range": m["nrmse_range"].median(),
                     "median_volume_err": m["volume_err"].median(), "mean_energy": m["energy_retained"].mean()})
    print(f"done in {time.time() - t0_clock:.0f}s")
    return pl.DataFrame(rows)


def decompress(kdir, meters=None, clip=True) -> pl.DataFrame:
    """Read a compressed directory back to long format: meter_id | timestamp_utc | usage_m3.
    Gaps in the original data are left out."""
    kdir = Path(kdir)
    meta = json.loads((kdir / "codec.json").read_text())
    cfg = meta["codec"]
    codec = Codec(cfg.pop("n"), **cfg)
    t0 = datetime.fromtimestamp(meta["t0_epoch_s"], tz=timezone.utc)
    every = timedelta(seconds=meta["every_s"])
    lf = pl.scan_parquet(kdir / "coefs" / "*.parquet")
    if meters is not None:
        lf = lf.filter(pl.col(METER_COL).is_in(list(meters)))
    times = pl.datetime_range(t0, t0 + every * (codec.n - 1), every, eager=True, time_zone="UTC")
    out = []
    for row in lf.collect().iter_rows(named=True):
        rec, miss = unpack(row)
        xr = codec.decode(rec, clip)
        keep = np.ones(codec.n, bool); keep[miss] = False
        out.append(pl.DataFrame({METER_COL: row[METER_COL], TIME_COL: times.filter(keep), VALUE_COL: xr[keep]}))
    return pl.concat(out) if out else pl.DataFrame()


def calibrate_keep(path, target_cr, sample=300, vs="f32", lo=0.002, hi=0.3, **codec_kw):
    """Bisection on keep so the disk CR (vs the float32 or lossless int baseline) on a
    sample of meters hits target_cr."""
    lf = pl.scan_parquet(path)
    t0, n = grid_spec(lf)
    G = load_grid(lf, _meters(lf, sample), t0, n)
    base = baseline_bytes(G)[vs]
    miss = [np.flatnonzero(~o) for o in G["OBS"]]
    def cr(keep):
        c = Codec(n, **{**codec_kw, "keep": keep})
        return base / parquet_bytes(pack(G["ids"], [c.encode(G["X"][i], G["OBS"][i]) for i in range(len(G["ids"]))], miss))
    for _ in range(18):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if cr(mid) > target_cr else (lo, mid)
    return math.sqrt(lo * hi)


# ---------------------------------------------------------------------------
# Anomaly preservation test
# ---------------------------------------------------------------------------
def _settings(settings, n):
    """settings: {label: dict of Codec options} -> {label: Codec}"""
    return {lab: Codec(n, **kw) for lab, kw in settings.items()}


def evaluate(path, settings: dict, sample=500, survive_at=0.5, clip=True, seed=0):
    """One table row per setting, on all injected-anomaly meters plus `sample` random
    meters: disk CR (real parquet bytes) vs float32 and lossless int baselines, error on
    normal usage, and the share of bursts and leaks that survive.

      volume_retained = sum(recon(usage) - recon(usage - injected)) / sum(injected) in the
                        anomaly window; survived = volume_retained >= survive_at
      snr             = (mean injected per chunk / std of clean series) * sqrt(chunks)
      *_det columns   = only anomalies with snr >= 2, i.e. visible in the raw data

    Returns (summary, per_anomaly)."""
    t_start = time.time()
    lf = pl.scan_parquet(path)
    t0, n = grid_spec(lf)
    anom = lf.filter(pl.col(ANOMALY_COL)).select(pl.col(METER_COL).unique()).collect()[METER_COL].to_list()
    rest = _meters(lf.filter(~pl.col(METER_COL).is_in(anom)), sample, seed) if sample else []
    G = load_grid(lf, sorted(anom) + rest, t0, n, truth=True)
    base = baseline_bytes(G)
    codecs = _settings(settings, n)
    CLEAN = np.clip(G["X"] - G["INJ"], 0, None)
    miss = [np.flatnonzero(~o) for o in G["OBS"]]
    summary, per = [], []
    for lab, c in codecs.items():
        recs, errs, R = [], [], {}
        for i in range(len(G["ids"])):
            xr, rec = c.roundtrip(G["X"][i], G["OBS"][i], clip)
            recs.append(rec); errs.append(meter_metrics(G["X"][i], xr, G["OBS"][i])); R[i] = xr
        nb = parquet_bytes(pack(G["ids"], recs, miss))
        for i in range(len(anom)):
            xc = c.roundtrip(CLEAN[i], G["OBS"][i], clip)[0]
            aid, sd = G["AID"][i], float(CLEAN[i][G["OBS"][i]].std())
            for a in np.unique(aid[aid >= 0]):
                w = (aid == a) & G["OBS"][i]
                inj = float(G["INJ"][i][w].sum())
                rel = (inj / w.sum()) / sd if sd > 0 else float("inf")
                per.append({"setting": lab, METER_COL: G["ids"][i], "anomaly_id": int(a),
                            "type": "burst" if G["BURST"][i][w].any() else "leak", "chunks": int(w.sum()),
                            "injected_total": inj, "rel_size": rel, "snr": rel * math.sqrt(w.sum()),
                            "volume_retained": float((R[i][w] - xc[w]).sum() / inj) if inj > 0 else None,
                            "window_err": float(np.abs(R[i][w] - G["X"][i][w]).sum() / inj) if inj > 0 else None})
        e = pl.DataFrame(errs)
        summary.append({"setting": lab, **{k: c.cfg[k] for k in ("method", "keep")},
                        "disk_cr_f32": base["f32"] / nb, "disk_cr_int": base["int"] / nb,
                        "values_per_meter": float(np.mean([c.n_values(r) for r in recs])),
                        "median_nrmse_std": e["nrmse_std"].median(), "median_nrmse_range": e["nrmse_range"].median(),
                        "median_volume_err": e["volume_err"].median()})
    per = (pl.DataFrame(per).filter(pl.col("injected_total") > 0.01)
             .with_columns((pl.col("volume_retained") >= survive_at).alias("survived")))
    surv = (per.group_by("setting").agg(
        *[pl.col("survived").filter(pl.col("type") == t).mean().alias(f"{t}_survived") for t in ("burst", "leak")],
        *[pl.col("survived").filter((pl.col("type") == t) & (pl.col("snr") >= 2)).mean().alias(f"{t}_survived_det")
          for t in ("burst", "leak")]))
    out = pl.DataFrame(summary).join(surv, on="setting", how="left")
    print(f"{len(anom)} anomaly meters + {len(rest)} others | {len(settings)} settings | {time.time() - t_start:.0f}s")
    return out, per


SNR_BINS, SNR_LABELS = [1.0, 2.0, 4.0, 8.0], ["<1", "1-2", "2-4", "4-8", ">8"]


def anomaly_summary(per: pl.DataFrame):
    """Survival by setting x type x SNR bin."""
    agg = [pl.len().alias("anomalies"), pl.col("survived").mean().alias("share_survived"),
           pl.col("volume_retained").median().alias("median_retained")]
    return (per.with_columns(pl.col("snr").cut(SNR_BINS, labels=SNR_LABELS).alias("snr_bin"))
               .group_by("setting", "type", "snr_bin").agg(agg).sort("setting", "type", "snr_bin"))


# ---------------------------------------------------------------------------
# Anomaly plots: full year (daily totals) + zoom on the anomaly (6-h chunks)
# ---------------------------------------------------------------------------
# Roughly the same file size (~11x vs float32 on the tuning sample)
DEFAULT_PLOT_SETTINGS = {
    "Original top-k, keep 3%": dict(method="topk", keep=0.03, qstep=None),
    "New coarse+spikes, keep 8%": dict(keep=0.08),
}
SETTING_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def plot_anomaly(data, meter, settings=None, pad_days=7, save_dir=None, show=True):
    """One figure per injected anomaly on `meter`:
      1. Full year as daily totals: original vs each setting, anomaly shaded.
      2. Zoom at 6-h resolution: usage without the injection, injected volume in red,
         and each reconstruction.
      3. Injected signal vs the part that survived each setting.
    data: parquet path or LazyFrame. settings: {label: Codec options}.
    Returns per-anomaly stats (volume retained per setting)."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    settings = settings or DEFAULT_PLOT_SETTINGS
    lf = pl.scan_parquet(data) if isinstance(data, (str, Path)) else data
    t0, n = grid_spec(lf)
    G = load_grid(lf, [meter], t0, n, truth=True)
    if not G["OBS"].any():
        print(f"{meter}: not found")
        return None
    x, obs, inj = G["X"][0], G["OBS"][0], G["INJ"][0]
    clean = np.clip(x - inj, 0, None)
    aid, burst = G["AID"][0], G["BURST"][0]
    t = grid_times(t0, n)
    codecs = _settings(settings, n)
    recon = [(lab, c.roundtrip(x, obs)[0], c.roundtrip(clean, obs)[0]) for lab, c in codecs.items()]
    colors = SETTING_COLORS[:len(recon)]
    day = t.astype("datetime64[D]")
    days = np.unique(day)
    dsum = lambda v: np.array([v[day == d_].sum() for d_ in days])
    d_orig = dsum(np.where(obs, x, 0))
    d_rec = [dsum(np.where(obs, xr, 0)) for _, xr, _ in recon]

    anomalies = np.unique(aid[aid >= 0]) if (aid >= 0).any() else [None]
    stats, std = [], float(clean[obs].std())
    for a in anomalies:
        w = (aid == a) if a is not None else np.zeros(n, bool)
        st = {METER_COL: meter, "anomaly_id": None if a is None else int(a)}
        ret = []
        if w.any():
            i0, i1 = np.flatnonzero(w)[[0, -1]]
            nw, total = int(w.sum()), float(inj[w].sum())
            snr = (total / nw) / std * math.sqrt(nw) if std > 0 else float("inf")
            kind = "Burst" if burst[w].any() else "Leak"
            st.update(type=kind.lower(), chunks=nw, injected_m3=total, snr=snr, start=t[i0], end=t[i1])
            for lab, xr, xc in recon:
                r = float((xr[w] - xc[w]).sum() / total) if total > 0 else float("nan")
                st[f"retained | {lab}"] = r
                ret.append(r)
            pad = int(pad_days * timedelta(days=1) / GRID_EVERY)
            z0, z1 = max(i0 - pad, 0), min(i1 + pad + 1, n)
            dur = f"{nw * 6} hours" if nw < 4 else f"{nw / 4:.1f} days"
            title = (f"Meter {meter}   |   {kind}: {nw} chunk{'s' if nw != 1 else ''} ({dur}), "
                     f"{total:,.2f} m³ injected, SNR {snr:.1f}")
        else:
            title = f"Meter {meter}   |   no injected anomaly"
        stats.append(st)

        rows = [3, 3, 1.8] if w.any() else [3]
        fig, axes = plt.subplots(len(rows), 1, figsize=(15, sum(rows) * 1.25 + 1),
                                 gridspec_kw={"height_ratios": rows, "hspace": 0.6}, squeeze=False)
        axes = axes[:, 0]
        fig.suptitle(title, fontsize=13, fontweight="bold", x=0.01, ha="left")
        ax = axes[0]
        ax.fill_between(days, d_orig, color="#bbbbbb", alpha=0.6, lw=0, label="Original")
        for i, (lab, _, _) in enumerate(recon):
            ax.plot(days, d_rec[i], color=colors[i], lw=1.1, label=f"{lab} (compressed)")
        if w.any():
            ax.axvspan(day[i0], day[i1] + np.timedelta64(1, "D"), color="red", alpha=0.25, lw=0, label="Injected anomaly")
            ax.axvspan(t[z0], t[z1 - 1], fill=False, edgecolor="black", ls="--", lw=1, label="Zoom window")
        ax.set_title("Full year (daily totals)", loc="left", fontsize=11)
        ax.set_ylabel("m³ per day")
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=9, ncol=len(recon) + 3, frameon=False)
        ax.margins(x=0.005)
        if w.any():
            s = slice(z0, z1)
            ax = axes[1]
            ax.fill_between(t[s], 0, clean[s], step="mid", color="#bbbbbb", alpha=0.6, lw=0, label="Normal usage")
            ax.fill_between(t[s], clean[s], x[s], step="mid", color="red", alpha=0.45, lw=0, label="Injected volume")
            ax.step(t[s], x[s], where="mid", color="#666666", lw=0.6)
            for c_, (lab, xr, _) in zip(colors, recon):
                ax.step(t[s], xr[s], where="mid", color=c_, lw=1.6, label=f"{lab} (compressed)")
            ax.set_title(f"Zoom: anomaly ± {pad_days} days (6-hour chunks)", loc="left", fontsize=11)
            ax.set_ylabel("m³ per 6-h chunk")
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=9, ncol=len(recon) + 2, frameon=False)
            ax = axes[2]
            ax.fill_between(t[s], 0, inj[s], step="mid", color="red", alpha=0.3, lw=0, label="Injected signal (truth)")
            for c_, r, (lab, xr, xc) in zip(colors, ret, recon):
                ax.step(t[s], (xr - xc)[s], where="mid", color=c_, lw=1.6, label=f"Survived: {lab} ({r:.0%} of volume)")
            ax.axhline(0, color="black", lw=0.6)
            ax.set_title("Injected signal vs what survived", loc="left", fontsize=11)
            ax.set_ylabel("m³ per 6-h chunk")
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=9, ncol=len(recon) + 1, frameon=False)
            for ax in axes[1:]:
                loc = mdates.AutoDateLocator(minticks=6, maxticks=12)
                ax.xaxis.set_major_locator(loc)
                ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
                ax.set_xlim(t[z0], t[z1 - 1])
        for ax in axes:
            ax.grid(alpha=0.25, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
        fig.subplots_adjust(top=0.9, left=0.06, right=0.99, bottom=0.05)
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            fig.savefig(Path(save_dir) / f"{meter}_anomaly{st['anomaly_id']}.png", dpi=150, bbox_inches="tight")
        plt.show() if show else plt.close(fig)
    return pl.DataFrame(stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="chunked_injected.parquet")
    p.add_argument("--out", default="dwt_out")
    p.add_argument("--keep", type=float, nargs="+", default=[DEFAULTS["keep"]],
                   help="values stored per sample (multiple = sweep)")
    p.add_argument("--method", default="split", choices=["split", "topk"])
    p.add_argument("--coarse-level", type=int, default=DEFAULTS["coarse_level"])
    p.add_argument("--coarse-frac", type=float, default=DEFAULTS["coarse_frac"])
    p.add_argument("--qstep", type=float, default=DEFAULTS["qstep"], help="0 = store float32")
    p.add_argument("--protect", type=int, default=0, help="topk only: coarsest detail levels always kept")
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--sample", type=int, default=None, help="random subset of meters")
    p.add_argument("--target-cr", type=float, default=None, help="print the keep that hits this disk CR and exit")
    p.add_argument("--inspect", action="store_true", help="print schema and exit")
    a = p.parse_args()
    if a.inspect:
        lf = pl.scan_parquet(a.input)
        print(lf.collect_schema())
        print(lf.head(10).collect())
        return
    kw = dict(method=a.method, coarse_level=a.coarse_level, coarse_frac=a.coarse_frac,
              qstep=a.qstep or None, protect=a.protect)
    if a.target_cr:
        print(f"keep = {calibrate_keep(a.input, a.target_cr, **kw):.4f} for {a.target_cr}x vs float32")
        return
    with pl.Config(tbl_width_chars=250, tbl_cols=-1):
        print(run(a.input, a.out, a.keep, a.batch_size, a.sample, **kw))


if __name__ == "__main__":
    main()
