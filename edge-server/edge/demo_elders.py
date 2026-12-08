#!/usr/bin/env python3
"""체험용 가상 어르신 — 센터(A~E)마다 3명씩, 매시간 실제 판정 코드로 판정해 메인 서버에 올린다.

실측 참가자(워치)는 모든 센터에 공통으로 보이고, 이 가상 어르신은 자기 센터에서만 보인다.

- 원천: 공개 연구 데이터셋 Stanford COVID-19 Wearables (Fitbit) 의 실제 분 단위 심박·걸음 기록.
  이름·나이·동호수만 가상이다. 알림은 지어내지 않는다.
- 판정: 워치 참가자와 **같은 함수(judge.judge)** 를 쓴다. 걸음을 워치 특징 자리에 옮겨 넣는다
  (걸음 있음 = 움직임, 분당 60보 이상 = 보행, 심박 기록 있음 = 착용).
- 날짜: 데이터셋의 30일 구간을 '어제까지 29일 + 오늘'로 옮겨 붙인다. 구간은 날마다 하루씩 밀려서
  매일 다른 날의 기록이 '오늘'이 된다(알림도 날마다 달라진다).
- 오늘은 지금 시각까지만 쓴다 — 실제 워치처럼 하루 동안 기록이 쌓이며 판정이 바뀐다.
- 엣지 DB 는 쓰지 않고 메인 서버에 바로 올린다(실측 기록과 섞이지 않게).

준비: DEMO_DIR 에 사람별 <데이터셋ID>.npz (days, hr[일,1440], steps[일,1440])
실행: python3 -m edge.demo_elders            (DEMO_DIR 이 없으면 아무것도 하지 않는다)
      python3 -m edge.demo_elders --dry-run  (서버에 올리지 않고 판정만 출력)
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np

from edge.common import cfg, iso, now_kst
from edge.features import FEATURE_DIM
from edge.judge import ACT, WALK, daily_summary, hhmm, judge, last_seen

DEMO_DIR = Path(cfg("DEMO_DIR", "") or "")
SPAN = 30                                       # 기준선 29일 + 오늘

# (참가자 ID, 데이터셋 ID, 센터, 이름, 나이, 성별, 동, 호, 독거 연수)
PEOPLE = [
    # 센터마다 알림이 드문 분 · 보통 · 잦은 분을 한 명씩 (데이터셋 30일×3시각 모의 판정 기준)
    ("demo-a1", "AJ0DKQ3", "A", "박순자", 78, "여", "101동", "1204호", 6),
    ("demo-a2", "AUCGUF3", "A", "김영수", 81, "남", "101동", "0708호", 3),
    ("demo-a3", "A35BJNV", "A", "이말순", 75, "여", "102동", "0503호", 9),
    ("demo-b1", "AJWW3IY", "B", "최복동", 83, "남", "201동", "1101호", 4),
    ("demo-b2", "A6BUI4N", "B", "정귀남", 79, "여", "201동", "0902호", 11),
    ("demo-b3", "A91HEZV", "B", "강옥례", 84, "여", "202동", "0304호", 7),
    ("demo-c1", "A0822M0", "C", "윤덕수", 77, "남", "301동", "0605호", 2),
    ("demo-c2", "ARYB2QO", "C", "한순이", 82, "여", "301동", "1403호", 8),
    ("demo-c3", "AOGFRXL", "C", "조만복", 86, "남", "302동", "0201호", 12),
    ("demo-d1", "A6GEBIK", "D", "임정자", 74, "여", "401동", "0807호", 5),
    ("demo-d2", "AQ4TMLV", "D", "오춘식", 80, "남", "401동", "1002호", 3),
    ("demo-d3", "AEOBCFJ", "D", "서금순", 88, "여", "402동", "0406호", 15),
    ("demo-e1", "AOB9SON", "E", "신막례", 76, "여", "501동", "1301호", 6),
    ("demo-e2", "A1K5DRI", "E", "권태식", 79, "남", "501동", "0509호", 4),
    ("demo-e3", "A9ZG5GR", "E", "황분이", 85, "여", "502동", "0702호", 10),
]
NOTE = ("체험용 가상 어르신 — 공개 연구 데이터셋(Stanford COVID-19 Wearables) 참가자 {sid}의 "
        "실제 심박·걸음 기록을 실측 참가자와 같은 판정 기준으로 분석합니다. 이름·주소는 가상입니다.")


def window(n_days: int, today: dt.date, offset: int) -> slice:
    """오늘 쓸 데이터셋 구간. 날마다 하루씩 밀리고, 사람마다 시작점이 다르다."""
    s = (today.toordinal() + offset) % (n_days - SPAN + 1)
    return slice(s, s + SPAN)


def to_watch_arrays(hr: np.ndarray, steps: np.ndarray, now_min: int):
    """Fitbit 분 단위 기록 → judge 가 쓰는 워치 배열 (F 특징, M 착용, H 심박)."""
    n = hr.shape[0]
    F = np.zeros((n, 1440, FEATURE_DIM), np.float32)
    F[:, :, ACT] = np.where(steps > 0, 0.12 + np.minimum(steps, 150) / 150 * 0.5, 0.02)  # 움직임 > 0.10 > 정지
    F[:, :, WALK] = np.where(steps >= 60, 1.8, 0.0)                                    # 분당 60보 이상 = 보행
    M = (hr > 0).astype(np.float32)
    H = hr.astype(np.float32).copy()
    M[-1, now_min:] = 0                          # 오늘은 지금 시각까지만
    H[-1, now_min:] = 0
    F[-1, now_min:] = 0
    return F, M, H


def _f(v):
    return None if v is None or not np.isfinite(v) else float(v)


def build(person, offset: int, now: dt.datetime):
    pid, sid, *_ = person
    z = np.load(DEMO_DIR / f"{sid}.npz")
    today = now.date()
    w = window(len(z["days"]), today, offset)
    days = [(today - dt.timedelta(days=SPAN - 1 - i)).isoformat() for i in range(SPAN)]
    F, M, H = to_watch_arrays(z["hr"][w], z["steps"][w], now.hour * 60 + now.minute)

    alerts, avail, usual_wake, wake_sd = judge(pid, days, F, M, H)
    GA = np.zeros((SPAN, 1440, 4), np.float32)   # 보행 질은 Fitbit 에 없다
    summaries = [daily_summary(days, F, M, H, GA, i) for i in range(SPAN)]
    rhrs = [s["resting_hr"] for s in summaries[:-1] if s["resting_hr"] is not None]
    acts = [s["activity_mean"] for s in summaries[:-1] if s["activity_mean"] is not None]
    seen = last_seen(days, M)
    part = dict(
        participant_id=pid, last_seen=iso(seen) if seen else None,
        channels=[k for k, v in avail.items() if v],
        baseline=dict(avg_wake_minutes=usual_wake, wake_time_stddev_minutes=_f(wake_sd),
                      avg_resting_hr=_f(np.median(rhrs)) if rhrs else None,
                      avg_activity=_f(np.median(acts)) if acts else None, window_days=SPAN - 1),
        days=[dict(date=s["date"], wake_minutes=s["wake_minutes"], resting_hr=_f(s["resting_hr"]),
                   gait_quality_score=None, worn_minutes=s["worn_minutes"],
                   walking_minutes=s["walking_minutes"], activity_mean=_f(s["activity_mean"]))
              for s in summaries])
    edge_alerts = [dict(participant_id=a["participant_id"], alert_key=a["alert_key"], alert_type=a["alert_type"],
                        kind=a["kind"], severity=a["severity"], headline=a["message"], detail=a["detail"],
                        confidence=a["confidence"], detected_at=a["detected_at"]) for a in alerts]
    source_day = str(z["days"][w][-1])
    return part, edge_alerts, source_day, usual_wake


def profile(person) -> dict:
    pid, sid, center, name, age, gender, bldg, unit, alone = person
    return dict(participant_id=pid, center_id=center, name=name, age=age, gender=gender, building=bldg,
                unit=unit, years_alone=alone, notes=NOTE.format(sid=sid))


def main() -> None:
    if not DEMO_DIR.is_dir():
        return                                   # 체험용 데이터가 없는 기기에서는 조용히 넘어간다
    dry = "--dry-run" in sys.argv
    now = now_kst()
    people = [p for p in PEOPLE if (DEMO_DIR / f"{p[1]}.npz").exists()]
    parts, alerts, lines = [], [], []
    for i, p in enumerate(people):
        part, al, src, wake = build(p, offset=i * 7, now=now)
        parts.append(part)
        alerts += al
        tag = ", ".join(f"{a['severity']} {a['kind']}" for a in al) or "이상 없음"
        lines.append(f"  {p[2]} {p[3]}({p[0]}) ← {p[1]} {src} · 평소기상 {hhmm(wake) or '-'} · {tag}")
    if dry:
        print("\n".join(lines))
        return
    from edge.sync_to_server import EDGE_KEY, MAIN, post
    if not (MAIN and EDGE_KEY):
        print("[demo] 메인 서버 미설정 — 건너뜀")
        return
    post(f"{MAIN}/elders", EDGE_KEY, {"elders": [profile(p) for p in people]})
    if alerts:
        post(f"{MAIN}/alerts", EDGE_KEY, {"alerts": alerts})
    post(f"{MAIN}/daily-features", EDGE_KEY, {"participants": parts})
    print(f"[{now:%Y-%m-%d %H:%M:%S}] demo: 가상 어르신 {len(people)}명 · 알림 {len(alerts)}건", flush=True)


if __name__ == "__main__":
    main()
