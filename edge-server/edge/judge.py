#!/usr/bin/env python3
"""[4단계] 특징 추출 · 기준선 갱신 · 이상 판정 → 엣지 DB 기록.

받아 둔 배치로 참가자별 분 단위 특징(12차원 + 보행 질 4차원 + 분당 심박)을 만들고,
개인 기준선과 비교해 판정한 뒤 daily_features / baseline_patterns / pending_alerts 에 쓴다.
네트워크 전송은 하지 않는다(5단계 sync_to_server.py 가 한다).

판정 원칙
- 개인 기준: 모든 비교는 그 사람 자신의 과거 기록과 한다.
- 같은 시간대끼리: 오늘 기록이 있는 시간대만 과거의 같은 시간대와 비교한다.
  (밤 기록만 있는 오늘을 하루 평균과 비교하면 시간대 차이가 곧 '이상'으로 보인다)
- 지나간 시간만: 진행 중인 오늘의 미착용은 지금까지 지난 낮 시간만 센다.
- 끊긴 데이터는 끊겼다고: 24시간 넘게 수신이 없으면 옛 판정 대신 '수신 중단'을 알린다.
- 기록이 부족한 채널은 판정하지 않는다(콜드스타트에 가짜 판정을 내지 않는다).

실행: python3 -m edge.judge
"""
from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict

import numpy as np
from scipy.signal import lfilter

from edge.common import (BATCH_DIR, CACHE_DIR, KST, cfg, connect, date_of, iso, now_kst,
                         participant_of)
from edge.features import FeatureIdx, extract_minute_features, gait4

G = 9.80665
ACT = FeatureIdx.ACC_MAGNITUDE_STD
WALK = FeatureIdx.WALKING_FREQ_DOMINANT
DAYS_KEEP = int(cfg("DAYS_KEEP", "45"))          # 30일 기준선 + 여유
CACHE_VERSION = 2                                # 캐시 형식이 바뀌면 올린다
MORNING = slice(5 * 60, 10 * 60)                 # 기상 판정용 아침 시간대
Z_HR = 1.25                                      # 안정심박 편차 운영점 (민감도 우선)

TYPE = {"미기상 감지": "no_wake", "기상 지연": "wake_delay", "활동량 급감": "activity_drop",
        "안정심박 상승": "resting_hr_deviation", "장시간 미착용": "no_wear",
        "데이터 수신 중단": "data_gap"}


# ── 1. 특징 ──────────────────────────────────────────────────────────
def discover() -> dict[str, list]:
    """받아 둔 배치에서 참가자별 파일 목록(최근 DAYS_KEEP 일)을 모은다."""
    cutoff = (now_kst() - dt.timedelta(days=DAYS_KEEP + 1)).date()
    out = defaultdict(list)
    for p in BATCH_DIR.rglob("*.jsonl"):
        key = str(p.relative_to(BATCH_DIR))
        pid, day = participant_of(key), date_of(key)
        if pid and day and day >= cutoff:
            out[pid].append(p)
    return out


def build_features(pid: str, files: list):
    """참가자의 배치를 분 단위 특징으로. 새 파일이 없으면 캐시를 재사용한다."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz = CACHE_DIR / f"{pid}.npz"
    newest = max(p.stat().st_mtime for p in files)
    if npz.exists() and npz.stat().st_mtime >= newest:
        d = np.load(npz)
        if "version" in d.files and int(d["version"]) == CACHE_VERSION:
            return [str(x) for x in d["days"]], d["feats"], d["masks"], d["hr"], d["gait"]

    acc_day, hr_day = defaultdict(list), defaultdict(list)
    for fp in files:
        for ln in open(fp, encoding="utf-8"):
            try:
                r = json.loads(ln)
                t = r["timestamp_millis"]
            except (ValueError, KeyError):
                continue
            ts = dt.datetime.fromtimestamp(t / 1000, tz=KST)
            st = r.get("sensor_type")
            if st == "accelerometer":
                acc_day[ts.date().isoformat()].append((t, r["x"], r["y"], r["z"]))
            elif st == "heart_rate" and 20 < r.get("x", 0) < 220:
                hr_day[ts.date().isoformat()].append((ts.hour * 60 + ts.minute, r["x"]))

    days = sorted(acc_day)[-DAYS_KEEP:]
    F = np.zeros((len(days), 1440, 12), np.float32)
    M = np.zeros((len(days), 1440), np.float32)
    H = np.zeros((len(days), 1440), np.float32)
    GA = np.zeros((len(days), 1440, 4), np.float32)
    for i, day in enumerate(days):
        a = np.asarray(sorted(acc_day[day]), np.float64)
        ts, acc = a[:, 0], a[:, 1:4] / G
        lin = (acc - lfilter([1 - 0.98], [1, -0.98], acc, axis=0)).astype(np.float32)
        minute = ((ts / 1000 + 9 * 3600) // 60).astype(np.int64) % 1440
        for m in np.unique(minute):
            s = lin[minute == m]
            if len(s) < 100:
                continue
            F[i, m] = extract_minute_features(s)
            M[i, m] = 1.0
            if F[i, m, WALK] > 0:
                GA[i, m] = gait4(np.linalg.norm(s, axis=1), float(F[i, m, WALK]))
        per_min = defaultdict(list)
        for mm, v in hr_day[day]:
            per_min[mm].append(v)
        for mm, vs in per_min.items():
            if len(vs) >= 5:
                H[i, mm] = float(np.median(vs))
    np.savez(npz, version=CACHE_VERSION, days=np.array(days), feats=F, masks=M, hr=H, gait=GA)
    return days, F, M, H, GA


# ── 2. 일 단위 요약 ──────────────────────────────────────────────────
WAKE_FROM, WAKE_TO = 4 * 60, 12 * 60   # 기상으로 인정하는 시간대


def first_move(F, M, i, thr=0.05):
    """기상 시각: '쉬던 상태 → 움직이기 시작'한 전환이 워치에 찍힌 첫 시각 (04~12시).

    - 직전 30분 동안 워치를 차고(20분 이상) 거의 움직이지 않았어야 한다(5분 이하).
      일어나면서 워치를 풀었다가 저녁에 다시 찬 날의 '저녁 첫 움직임'이나,
      밤새 깨어 있던 사람의 새벽 활동을 기상으로 세지 않기 위해서다.
    - 이어서 10분 안에 3분 이상 움직여야 한다(새벽의 잠깐 움직임 제외).
    전환이 관측되지 않으면 None — 추정하지 않는다.
    """
    worn = M[i] > 0
    active = worn & (F[i, :, ACT] > thr)
    for m in np.where(active[WAKE_FROM:WAKE_TO])[0] + WAKE_FROM:
        before = slice(m - 30, m)
        if active[m:m + 10].sum() >= 3 and worn[before].sum() >= 20 and active[before].sum() <= 5:
            return int(m)
    return None


def daily_summary(days, F, M, H, GA, i) -> dict:
    worn = M[i] > 0
    walking = worn & (F[i, :, WALK] > 0)
    rest = worn & (H[i] > 20) & (F[i, :, ACT] < 0.10)
    wake = first_move(F, M, i) if M[i, MORNING].sum() >= 60 else None
    return dict(
        date=days[i],
        worn_minutes=int(worn.sum()),
        walking_minutes=int(walking.sum()),
        activity_mean=float(F[i, worn, ACT].mean()) if worn.any() else None,
        resting_hr=float(np.median(H[i, rest])) if rest.sum() >= 30 else None,
        gait_quality_score=float(np.median(GA[i, walking, 0])) if walking.sum() >= 5 else None,
        wake_minutes=wake,
    )


def hhmm(m):
    return None if m is None else f"{m // 60:02d}:{m % 60:02d}"


# ── 3. 판정 ──────────────────────────────────────────────────────────
def judge(pid, days, F, M, H):
    """오늘(마지막 기록일)을 개인 기준선과 비교한다. (alerts, 채널 가용 여부, 기상 기준선)"""
    today = len(days) - 1
    day0 = dt.datetime.fromisoformat(days[today]).replace(tzinfo=KST)
    stamp = days[today].replace("-", "")
    avail, alerts = {}, []

    def add(kind, sev, head, det, conf, minute):
        alerts.append(dict(alert_key=f"{pid}.{TYPE[kind]}.{stamp}", participant_id=pid,
                           alert_type=TYPE[kind], kind=kind, severity=sev, message=head, detail=det,
                           confidence=float(conf), detected_at=iso(day0 + dt.timedelta(minutes=int(minute)))))

    # 기상: 아침 착용 기록이 5일 이상 있어야 의미가 있다
    wakes = [first_move(F, M, i) for i in range(len(days))]
    hist_w = [wakes[i] for i in range(today) if M[i, MORNING].sum() >= 60 and wakes[i] is not None]
    avail["기상"] = len(hist_w) >= 5
    usual_wake, wake_sd = None, None
    if avail["기상"]:
        usual_wake = int(np.median(hist_w))
        wake_sd = float(np.std(hist_w))
        tol = max(30, int(np.percentile(np.abs(np.array(hist_w) - usual_wake), 75)))
        nowk = now_kst()
        # 진행 중인 오늘은 지금 시각까지만 본다 (평소 기상 시각이 지나기 전에 '미기상'이라 하지 않는다)
        now_min = nowk.hour * 60 + nowk.minute if day0.date() == nowk.date() else 1440
        if M[today, MORNING].sum() >= 30:
            w = wakes[today]
            if w is None and now_min >= usual_wake + tol:
                add("미기상 감지", "DANGER", "오늘 아직 움직임이 감지되지 않았어요",
                    f"평소 {hhmm(usual_wake)} 기상 · {hhmm(usual_wake + tol)}까지 움직임 없음", 90,
                    usual_wake + tol)
            elif w is not None:
                late = (w - usual_wake + 720) % 1440 - 720
                if late > tol:
                    add("기상 지연", "WARN" if late < 120 else "DANGER",
                        f"평소 기상 시각보다 {late}분 늦었어요",
                        f"평소 {hhmm(usual_wake)} · 오늘 {hhmm(w)} 첫 움직임", 85, w)

    # 비교 창: 오늘 기록이 있는 시간대만
    hours = [h for h in range(24) if M[today, h * 60:(h + 1) * 60].sum() >= 10]
    win = np.zeros(1440, bool)
    for h in hours:
        win[h * 60:(h + 1) * 60] = True
    win_txt = f"{hours[0]:02d}~{hours[-1] + 1:02d}시" if hours else "-"
    last_min = int(np.where(M[today] > 0)[0][-1]) if M[today].any() else 0

    # 활동량
    def act_w(i):
        m = (M[i] > 0) & win
        return float(F[i, m, ACT].mean()) if m.sum() >= 60 else None
    hist_a = [a for a in (act_w(i) for i in range(today)) if a is not None]
    avail["활동량"] = len(hist_a) >= 5
    cur_a = act_w(today)
    if avail["활동량"] and cur_a is not None:
        base = float(np.median(hist_a))
        r = cur_a / base if base > 0 else 1.0
        if r < 0.5:
            add("활동량 급감", "DANGER" if r < 0.3 else "WARN",
                f"평소 같은 시간대보다 활동량이 {r * 100:.0f}% 수준이에요",
                f"비교 시간대 {win_txt} · 과거 {len(hist_a)}일 기준", 82, last_min)

    # 안정심박
    def rhr(i):
        ok = (H[i] > 20) & (M[i] > 0) & (F[i, :, ACT] < 0.10) & win
        return float(np.median(H[i, ok])) if ok.sum() >= 30 else None
    hist_r = [r for r in (rhr(i) for i in range(today)) if r is not None]
    avail["안정심박"] = len(hist_r) >= 5
    cur = rhr(today) if avail["안정심박"] else None
    if cur is not None:
        base = float(np.median(hist_r[-28:]))
        dev = np.array(hist_r[-28:]) - base
        mad = float(np.median(np.abs(dev - np.median(dev)))) * 1.4826 + 1e-6
        z = (cur - base) / mad
        if z >= Z_HR:
            add("안정심박 상승", "DANGER" if z >= 2.5 else "WARN",
                f"안정 시 심박이 평소보다 {cur - base:+.0f}bpm 높아요",
                f"같은 시간대({win_txt}) 평소 {base:.0f}bpm · 오늘 {cur:.0f}bpm",
                min(95, int(60 + 12 * z)), last_min)

    # 미착용: 지나간 낮 시간만
    avail["미착용"] = True
    nowk = now_kst()
    end = min(1320, nowk.hour * 60 + nowk.minute) if day0.date() == nowk.date() else 1320
    if end - 420 >= 60:
        off = int((M[today, 420:end] <= 0.5).sum())
        if off >= 60:
            sev, act = ("WARN", "착용 안내") if off < 180 else (
                ("WARN", "보호자 확인") if off < 360 else ("DANGER", "직접 안부 확인"))
            add("장시간 미착용", sev, f"낮 시간 미착용이 {off // 60}시간 {off % 60}분이에요",
                f"07시~{hhmm(end)} 중 {off}분 미착용 · 권장 조치: {act}", 70, end)

    return alerts, avail, usual_wake, wake_sd


def last_seen(days, M):
    for i in range(len(days) - 1, -1, -1):
        idx = np.where(M[i] > 0)[0]
        if len(idx):
            return dt.datetime.fromisoformat(days[i]).replace(tzinfo=KST) + dt.timedelta(minutes=int(idx[-1]))
    return None


# ── 4. 기록 ──────────────────────────────────────────────────────────
UPSERT_ALERT = """
INSERT INTO pending_alerts (alert_key, participant_id, detected_at, alert_type, kind, severity,
                            confidence, message, detail, synced)
VALUES (:alert_key, :participant_id, :detected_at, :alert_type, :kind, :severity,
        :confidence, :message, :detail, 0)
ON CONFLICT(alert_key) DO UPDATE SET
    kind = excluded.kind, severity = excluded.severity, confidence = excluded.confidence,
    message = excluded.message, detail = excluded.detail,
    -- 내용이 바뀌었을 때만 다시 전송한다 (매시간 같은 알림을 반복 전송하지 않는다)
    synced = CASE WHEN pending_alerts.severity IS excluded.severity
                   AND pending_alerts.message IS excluded.message
                   AND pending_alerts.detail IS excluded.detail
                  THEN pending_alerts.synced ELSE 0 END
"""


def process(conn, pid, files):
    days, F, M, H, GA = build_features(pid, files)
    if len(days) < 2:
        return f"  {pid}: 기록 부족({len(days)}일), 건너뜀"
    now = now_kst()
    alerts, avail, usual_wake, wake_sd = judge(pid, days, F, M, H)
    seen = last_seen(days, M)
    gap_h = (now - seen).total_seconds() / 3600 if seen else 1e9
    if gap_h >= 24:
        # 마지막 수신일의 판정은 '지금'의 상태가 아니다. 그대로 두면 오래된 알림이 최신처럼 보인다.
        # 수신 중단은 끊긴 날 기준으로 한 건만 만들고, 이후 날짜 수만 갱신한다.
        gd = int(gap_h // 24)
        alerts = [dict(alert_key=f"{pid}.data_gap.{seen:%Y%m%d}", participant_id=pid, alert_type="data_gap",
                       kind="데이터 수신 중단", severity="DANGER" if gap_h >= 48 else "WARN",
                       message=f"워치 데이터가 {gd}일째 들어오지 않아요",
                       detail=f"마지막 수신 {seen:%m/%d %H:%M} · 착용·충전·폰 앱 연결 확인 필요",
                       confidence=95.0, detected_at=iso(seen + dt.timedelta(hours=24)))]
        avail = {k: False for k in avail}

    stamp = iso(now)
    summaries = [daily_summary(days, F, M, H, GA, i) for i in range(len(days))]
    conn.executemany(
        """INSERT INTO daily_features (participant_id, feature_date, step_count, gait_quality_score,
               resting_hr, wake_time, worn_minutes, walking_minutes, activity_mean, computed_at)
           VALUES (?,?,NULL,?,?,?,?,?,?,?)
           ON CONFLICT(participant_id, feature_date) DO UPDATE SET
             gait_quality_score=excluded.gait_quality_score, resting_hr=excluded.resting_hr,
             wake_time=excluded.wake_time, worn_minutes=excluded.worn_minutes,
             walking_minutes=excluded.walking_minutes, activity_mean=excluded.activity_mean,
             computed_at=excluded.computed_at""",
        [(pid, s["date"], s["gait_quality_score"], s["resting_hr"], hhmm(s["wake_minutes"]),
          s["worn_minutes"], s["walking_minutes"], s["activity_mean"], stamp) for s in summaries])

    recent = summaries[-31:-1]                       # 오늘 제외 최근 30일
    rhrs = [s["resting_hr"] for s in recent if s["resting_hr"] is not None]
    acts = [s["activity_mean"] for s in recent if s["activity_mean"] is not None]
    ok = [k for k, v in avail.items() if v]
    conn.execute(
        """INSERT INTO baseline_patterns (participant_id, avg_wake_time, wake_time_stddev_minutes,
               avg_daily_steps, avg_resting_hr, avg_activity, window_days, channels_available,
               last_seen, last_calculated)
           VALUES (?,?,?,NULL,?,?,30,?,?,?)
           ON CONFLICT(participant_id) DO UPDATE SET
             avg_wake_time=excluded.avg_wake_time, wake_time_stddev_minutes=excluded.wake_time_stddev_minutes,
             avg_resting_hr=excluded.avg_resting_hr, avg_activity=excluded.avg_activity,
             channels_available=excluded.channels_available, last_seen=excluded.last_seen,
             last_calculated=excluded.last_calculated""",
        (pid, hhmm(usual_wake), wake_sd, float(np.median(rhrs)) if rhrs else None,
         float(np.median(acts)) if acts else None, ",".join(ok), iso(seen) if seen else None, stamp))

    conn.executemany(UPSERT_ALERT, alerts)
    conn.execute("UPDATE ingestion_log SET processed=1, processed_at=? WHERE participant_id=? AND processed=0",
                 (stamp, pid))
    conn.commit()
    no = [k for k, v in avail.items() if not v]
    lines = [f"  {pid}: {len(days)}일({days[0]}~{days[-1]}) 착용 {int(M.sum() / 60)}h · 마지막 수신 "
             f"{seen:%m/%d %H:%M}({gap_h:.0f}h 전) · 판정가능 [{'/'.join(ok)}]"
             + (f" · 불가 [{'/'.join(no)}]" if no else "")]
    lines += [f"      [{a['severity']}] {a['kind']} — {a['message']}" for a in alerts]
    return "\n".join(lines)


def main() -> None:
    found = discover()
    print(f"[발견] 참가자 {len(found)}명: {', '.join(sorted(found))}")
    conn = connect()
    for pid in sorted(found):
        print(process(conn, pid, found[pid]), flush=True)
    conn.close()


if __name__ == "__main__":
    main()
