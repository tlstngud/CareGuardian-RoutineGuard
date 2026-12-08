#!/usr/bin/env python3
"""[5단계] 엣지 DB 의 판정 결과를 메인 서버로 보낸다 (outbox 패턴).

1) pending_alerts 중 synced=0 → POST {MAIN_SERVER_URL}/alerts → 성공한 것만 synced=1
   (전송 도중 내용이 다시 바뀐 알림은 표시하지 않아 다음 실행에서 새 내용으로 다시 보낸다)
2) 참가자별 일 단위 요약·기준선·채널 상태 → POST {MAIN_SERVER_URL}/daily-features
   알림이 없는 날에도 보내므로, 메인 서버는 이것으로 '판정이 얼마나 최신인지'를 안다.
3) (과도기, 선택) CF_FEED_URL 이 있으면 담당자 앱이 지금 쓰는 Cloudflare 중계 서버에도
   같은 판정을 앱 형식으로 올린다. 앱이 메인 서버로 옮겨 가면 이 설정을 지우면 된다.

네트워크가 끊기면 synced=0 으로 남아 다음 실행에서 자동으로 다시 보낸다.
실행: python3 -m edge.sync_to_server
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from edge.common import KST, cfg, connect, now_kst

MAIN = (cfg("MAIN_SERVER_URL") or "").rstrip("/")
EDGE_KEY = cfg("EDGE_KEY", "")
CF_FEED_URL = (cfg("CF_FEED_URL") or "").rstrip("/")
CF_KEY = cfg("CF_EDGE_KEY") or (Path(cfg("CF_EDGE_KEY_FILE", "")).read_text().strip()
                                 if cfg("CF_EDGE_KEY_FILE") else "")
BATCH = 100


def post(url: str, key: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode(),
                                 method="POST", headers={"Content-Type": "application/json",
                                                         "X-Edge-Key": key,
                                                         # 파이썬 기본 User-Agent 는 Cloudflare 가 봇으로 차단한다(1010)
                                                         "User-Agent": "routineguard-edge/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read() or b"{}")


def minutes(hhmm: str | None) -> int | None:
    if not hhmm:
        return None
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def sync_alerts(conn) -> str:
    rows = conn.execute(
        """SELECT id, participant_id, alert_key, alert_type, kind, severity, message, detail,
                  confidence, detected_at FROM pending_alerts WHERE synced = 0 ORDER BY id""").fetchall()
    sent = 0
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]
        post(f"{MAIN}/alerts", EDGE_KEY, {"alerts": [
            dict(participant_id=r[1], alert_key=r[2], alert_type=r[3], kind=r[4], severity=r[5],
                 headline=r[6], detail=r[7], confidence=r[8], detected_at=r[9]) for r in chunk]})
        stamp = now_kst().isoformat(timespec="seconds")
        for r in chunk:
            # 보낸 뒤 판정이 내용을 바꿨다면 표시하지 않는다 → 다음 실행에서 새 내용으로 전송
            conn.execute("""UPDATE pending_alerts SET synced=1, synced_at=?
                            WHERE id=? AND severity IS ? AND message IS ? AND detail IS ?""",
                         (stamp, r[0], r[5], r[6], r[7]))
        conn.commit()
        sent += len(chunk)
    return f"알림 {sent}건 전송"


def participants(conn) -> list[dict]:
    out = []
    for pid, wake, wake_sd, rhr, act, chans, seen in conn.execute(
            """SELECT participant_id, avg_wake_time, wake_time_stddev_minutes, avg_resting_hr,
                      avg_activity, channels_available, last_seen FROM baseline_patterns"""):
        days = conn.execute(
            """SELECT feature_date, wake_time, resting_hr, gait_quality_score, worn_minutes,
                      walking_minutes, activity_mean FROM daily_features
               WHERE participant_id=? ORDER BY feature_date DESC LIMIT 30""", (pid,)).fetchall()
        out.append(dict(
            participant_id=pid, last_seen=seen, channels=[c for c in (chans or "").split(",") if c],
            baseline=dict(avg_wake_minutes=minutes(wake), wake_time_stddev_minutes=wake_sd,
                          avg_resting_hr=rhr, avg_activity=act, window_days=30),
            days=[dict(date=d[0], wake_minutes=minutes(d[1]), resting_hr=d[2], gait_quality_score=d[3],
                       worn_minutes=d[4], walking_minutes=d[5], activity_mean=d[6]) for d in days]))
    return out


def sync_daily(conn, parts) -> str:
    post(f"{MAIN}/daily-features", EDGE_KEY, {"participants": parts})
    return f"요약 {len(parts)}명 전송"


def to_ms(iso_s: str) -> int:
    return int(dt.datetime.fromisoformat(iso_s).timestamp() * 1000)


def sync_cf_feed(conn, parts) -> str:
    """과도기: 담당자 앱이 아직 쓰는 Cloudflare 중계 서버에 앱 형식 피드를 올린다."""
    now = now_kst()
    today = now.date().isoformat()
    n = 0
    for p in parts:
        pid = p["participant_id"]
        seen = dt.datetime.fromisoformat(p["last_seen"]) if p["last_seen"] else None
        if seen and (now - seen).total_seconds() >= 24 * 3600:
            q = ("SELECT * FROM pending_alerts WHERE participant_id=? AND alert_key=?",
                 (pid, f"{pid}.data_gap.{seen:%Y%m%d}"))
        else:
            q = ("SELECT * FROM pending_alerts WHERE participant_id=? AND substr(detected_at,1,10)=?",
                 (pid, today))
        cur = conn.execute(*q)
        cols = [c[0] for c in cur.description]
        alerts = [dict(zip(cols, r)) for r in cur.fetchall()]
        wake = [dict(dayLabel="오늘" if d["date"] == today else d["date"][5:].replace("-", "/"),
                     wakeMinutes=d["wake_minutes"], isToday=d["date"] == today)
                for d in sorted(p["days"], key=lambda d: d["date"])[-7:]]
        feed = dict(
            feedId=f"{pid}-{today}", generatedAt=int(now.timestamp() * 1000),
            sync=dict(lastSyncAt=int(now.timestamp() * 1000), signal="STRONG", syncing=False),
            elders=[dict(id=pid, name=f"참가자 {pid[-4:].upper()}", age=0, gender="-", building="-",
                         unit="-", yearsAlone=0, phone="", guardianName=None, guardianRelation=None,
                         guardianPhone=None, usualWakeMinutes=p["baseline"]["avg_wake_minutes"] or 0,
                         wakeToleranceMinutes=60,
                         notes="실측 수집 데이터 기반 시험 계정. 판정 가능 채널: " + (", ".join(p["channels"]) or "없음"))],
            alerts=[dict(id=a["alert_key"], elderId=pid, severity=a["severity"], kind=a["kind"],
                         headline=a["message"], detail=a["detail"] or "", occurredAt=to_ms(a["detected_at"]),
                         confidence=int(a["confidence"] or 0), read=False) for a in alerts],
            logs={pid: []}, wake={pid: wake})
        post(f"{CF_FEED_URL}/alerts", CF_KEY, feed)
        n += 1
    return f"Cloudflare 피드 {n}명"


def main() -> None:
    conn = connect()
    parts = participants(conn)
    report, failed = [], False
    steps = []
    if MAIN and EDGE_KEY:
        steps += [("메인 서버 알림", lambda: sync_alerts(conn)), ("메인 서버 요약", lambda: sync_daily(conn, parts))]
    else:
        report.append("메인 서버 미설정(MAIN_SERVER_URL/EDGE_KEY) — 건너뜀")
    if CF_FEED_URL and CF_KEY:
        steps.append(("Cloudflare", lambda: sync_cf_feed(conn, parts)))
    for name, fn in steps:
        try:
            report.append(fn())
        except (urllib.error.URLError, OSError, ValueError) as e:
            failed = True
            detail = e.read().decode(errors="replace")[:200] if isinstance(e, urllib.error.HTTPError) else ""
            report.append(f"{name} 실패: {e} {detail}".strip())
    conn.close()
    print(f"[{now_kst():%Y-%m-%d %H:%M:%S}] sync: " + " · ".join(report), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
