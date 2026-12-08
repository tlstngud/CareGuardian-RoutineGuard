"""Icentia11k streaming converter: per-patient download -> 1-min HR features -> delete raw.

Resumable: skips patients whose npz already exists.
Usage: python icentia_stream_convert.py [start_pid] [end_pid]
Peak disk: ~one patient (~100MB) + accumulating npz (~700MB total for all 11k).
"""
import os, sys, glob, shutil, subprocess
import numpy as np
import wfdb

BASE = "https://physionet.org/files/icentia11k-continuous-ecg/1.0"
S3BASE = "s3://physionet-open/icentia11k-continuous-ecg/1.0"
AWS = "/home/sisa/.local/bin/aws"
WORK = "/external/sisa-data/new_datasets/icentia_work"
OUT  = "/external/sisa-data/new_datasets/icentia11k_npz"
FS = 250
ABN_SYMBOLS = ["S", "V", "a", "F", "E"]  # PAC/PVC/aberrant/fusion/ventricular-escape

os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)


def convert_segment(rec_path):
    """One WFDB segment -> (n_min, 5) HR features from beat annotations."""
    ann = wfdb.rdann(rec_path, "atr")
    beats = ann.sample
    symbols = np.array(ann.symbol)
    if len(beats) < 10:
        return None
    rr = np.diff(beats) / FS                 # seconds
    valid = rr > 1e-3                         # drop duplicate/zero-interval beats
    rr = rr[valid]
    hr = np.clip(60.0 / rr, 20, 220)
    t = (beats[1:] / FS)[valid]
    abn = np.isin(symbols[1:][valid], ABN_SYMBOLS).astype(float)
    if t.size == 0:
        return None
    dur_min = int(t[-1] // 60) + 1
    rows = []
    for m in range(dur_min):
        mask = (t >= m * 60) & (t < (m + 1) * 60)
        if mask.sum() < 5:
            continue
        hr_m = hr[mask]
        rr_m = rr[mask] * 1000.0             # ms
        abn_m = abn[mask]
        rmssd = float(np.sqrt(np.mean(np.diff(rr_m) ** 2))) if mask.sum() > 1 else 0.0
        rows.append([hr_m.mean(), hr_m.std(), rmssd, hr_m.max() - hr_m.min(), abn_m.mean()])
    return np.array(rows, dtype=np.float32) if rows else None


def process_patient(pid):
    folder = f"p{pid // 1000:02d}"
    pname = f"p{pid:05d}"
    out_npz = os.path.join(OUT, f"{pname}_hr.npz")
    if os.path.exists(out_npz):
        return "skip"
    pdir = os.path.join(WORK, pname)
    shutil.rmtree(pdir, ignore_errors=True)
    os.makedirs(pdir, exist_ok=True)
    # download all segments of this patient via S3 (~20x faster than wget)
    try:
        subprocess.run(
            [AWS, "s3", "sync", "--no-sign-request", "--quiet",
             f"{S3BASE}/{folder}/{pname}/", pdir],
            timeout=1800, check=False,
        )
    except subprocess.TimeoutExpired:
        shutil.rmtree(pdir, ignore_errors=True)
        return "timeout"
    atrs = sorted(glob.glob(os.path.join(pdir, "*.atr")))
    feats = []
    for atr in atrs:
        try:
            f = convert_segment(atr[:-4])
            if f is not None:
                feats.append(f)
        except Exception:
            pass
    if feats:
        allf = np.concatenate(feats, axis=0)
        np.savez_compressed(out_npz, hr_features=allf, n_segments=len(feats))
        result = f"ok({allf.shape[0]}min/{len(feats)}seg)"
    else:
        result = "empty"
    shutil.rmtree(pdir, ignore_errors=True)
    return result


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 11000
    print(f"[icentia] converting patients {start}..{end}", flush=True)
    for pid in range(start, end):
        r = process_patient(pid)
        if pid % 25 == 0 or r.startswith("timeout"):
            done = len(glob.glob(os.path.join(OUT, "*.npz")))
            sz = sum(os.path.getsize(f) for f in glob.glob(os.path.join(OUT, "*.npz"))) / 1e6
            print(f"[{pid}/{end}] last={r} total_npz={done} size={sz:.1f}MB", flush=True)
    done = len(glob.glob(os.path.join(OUT, "*.npz")))
    print(f"[icentia] DONE — {done} patient npz files", flush=True)


if __name__ == "__main__":
    main()
