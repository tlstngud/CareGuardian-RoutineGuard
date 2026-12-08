#!/usr/bin/env python3
"""체험용 가상 어르신의 원천 데이터를 만든다 (한 번만, 데이터셋이 있는 PC 에서).

공개 연구 데이터셋 Stanford COVID-19 Wearables (Fitbit, <ID>_hr.csv / <ID>_steps.csv)를
사람별 분 단위 배열로 줄여 <출력>/<ID>.npz 로 저장한다. 젯슨에는 이 .npz 만 옮기면 된다.
  days          : 날짜 문자열
  hr[일,1440]   : 그 분의 심박 중앙값 (기록 없으면 0 = 미착용)
  steps[일,1440]: 그 분의 걸음수
워치를 찬 시간이 12시간 이상인 날만 남기고, 그런 날이 45일 이상인 사람만 저장한다.

실행: python3 -m edge.demo_prepare <데이터셋 폴더> <출력 폴더> [ID ...]
      ID 를 주지 않으면 demo_elders.PEOPLE 에 적힌 15명만 만든다.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def prepare(src: Path, out: Path, sid: str) -> int:
    hr = defaultdict(lambda: defaultdict(list))
    with open(src / f"{sid}_hr.csv") as f:
        rd = csv.reader(f)
        next(rd, None)
        for row in rd:
            try:
                v = float(row[2])
            except (ValueError, IndexError):
                continue
            if 25 < v < 220:
                t = row[1]
                hr[t[:10]][int(t[11:13]) * 60 + int(t[14:16])].append(v)
    st = defaultdict(dict)
    with open(src / f"{sid}_steps.csv") as f:
        rd = csv.reader(f)
        next(rd, None)
        for row in rd:
            try:
                v = float(row[2])
            except (ValueError, IndexError):
                continue
            t = row[1]
            st[t[:10]][int(t[11:13]) * 60 + int(t[14:16])] = v
    days, H, P = [], [], []
    for d in sorted(set(hr) & set(st)):
        h = np.zeros(1440, np.float32)
        p = np.zeros(1440, np.float32)
        for m, vs in hr[d].items():
            if len(vs) >= 2:
                h[m] = np.median(vs)
        for m, v in st[d].items():
            p[m] = v
        if (h > 0).sum() >= 720:
            days.append(d)
            H.append(h)
            P.append(p)
    if len(days) >= 45:
        np.savez_compressed(out / f"{sid}.npz", days=np.array(days), hr=np.array(H), steps=np.array(P))
    return len(days)


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    ids = sys.argv[3:]
    if not ids:
        from edge.demo_elders import PEOPLE
        ids = [p[1] for p in PEOPLE]
    for sid in ids:
        n = prepare(src, out, sid)
        print(f"  {sid}: 쓸 수 있는 날 {n}일" + ("" if n >= 45 else " — 부족해서 저장 안 함"), flush=True)


if __name__ == "__main__":
    main()
