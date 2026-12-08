"""돌봄지킴이 메인 서버 (FastAPI + PostgreSQL)

엣지(Jetson)가 판정 결과를 올리고, 담당자 앱이 조회·담당 지정·대응 결과를 기록한다.

    엣지 → POST /api/v1/alerts            판정 결과 업로드 (X-Edge-Key)
    엣지 → POST /api/v1/daily-features    일 단위 요약·기준선·채널 상태 (X-Edge-Key)
    엣지 → POST /api/v1/activity          (기존) 걸음·위치 로그 (X-Edge-Key)
    앱   → GET  /api/v1/alerts            어르신·알림·이력·기상 패턴 (X-App-Key)
    앱   → PATCH/DELETE /api/v1/alerts/{id}/claim     담당 지정 / 해제
    앱   → POST /api/v1/alerts/{id}/resolution        대응 결과 기록
    앱   → GET  /api/v1/centers       센터 목록 (회원가입 화면용, 인증 없음)
    앱   → POST /api/v1/auth/signup   구글 ID 토큰 + 센터 → 회원가입 후 세션 토큰
    앱   → POST /api/v1/auth/google   구글 ID 토큰 → 세션 토큰 (가입한 요양보호사만)
    관리 → POST /api/v1/elders        어르신 프로필·소속 센터 등록 (X-Edge-Key)
         → GET  /health

앱 요청은 세션(Authorization: Bearer) 또는 과도기용 공용 앱 키(X-App-Key)로 인증한다.
세션으로 들어온 요청은 담당자 신원을 서버가 세션에서 정한다(본문의 이름을 믿지 않는다).

센터: 담당자는 자기 센터의 어르신과, 센터가 정해지지 않은 공통 어르신(실측 참가자)만 본다.
센터가 없는 담당자(.env 의 CAREGIVERS 로 등록한 관리자)와 공용 앱 키는 전체를 본다.

GET /api/v1/alerts 의 응답은 안드로이드 앱(CareGuardian)의 데이터 모델과 필드가 1:1 로 같다.
"""
import hashlib
import hmac
import os
import secrets
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import psycopg2
import psycopg2.errors
import psycopg2.extras
import psycopg2.pool
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from pydantic import BaseModel

# 윈도우 메모장이 붙이는 BOM 이 있어도 첫 키 이름이 깨지지 않도록 utf-8-sig 로 읽는다.
load_dotenv(encoding="utf-8-sig")
DATABASE_URL = os.getenv("DATABASE_URL")
EDGE_KEY = os.getenv("EDGE_KEY", "")
APP_KEY = os.getenv("APP_KEY", "")
GOOGLE_WEB_CLIENT_ID = os.getenv("GOOGLE_WEB_CLIENT_ID", "")   # 구글 '웹 애플리케이션' 클라이언트 ID
SESSION_DAYS = int(os.getenv("SESSION_DAYS", "30"))
# 미리 등록할 담당자 — "이메일:이름[:센터]" 를 쉼표로. 센터를 비우면 전체를 보는 관리자.
CAREGIVERS = [x.strip() for x in os.getenv("CAREGIVERS", "").split(",") if x.strip()]
# 앱에서 누구나 회원가입할 수 있는지 (대회·시연 기간). 0 이면 CAREGIVERS 로 등록한 사람만 들어온다.
SIGNUP_OPEN = os.getenv("SIGNUP_OPEN", "1").strip().lower() not in ("0", "false", "no", "")

app = FastAPI(title="RoutineGuard API")

OUTCOMES = {
    "SAFE_CONFIRMED": "안전 확인",
    "PHONE_CONFIRMED": "전화로 확인",
    "NEIGHBOR_CONFIRMED": "이웃·가족 확인",
    "HOSPITAL": "병원 이송",
    "NO_CONTACT": "연락 두절",
    "FALSE_ALARM": "오탐",
}
SEVERITY_ALIAS = {"긴급": "DANGER", "주의": "WARN", "정상": "SAFE"}


# ---------- DB ----------
_pool: Optional[psycopg2.pool.ThreadedConnectionPool] = None


def _get_pool():
    global _pool
    if _pool is None:
        if not DATABASE_URL:
            raise HTTPException(503, "DATABASE_URL 이 설정되지 않았습니다")
        _pool = psycopg2.pool.ThreadedConnectionPool(1, 10, DATABASE_URL)
    return _pool


@contextmanager
def db():
    """성공하면 커밋, 예외면 롤백하고, 어떤 경우든 연결을 풀에 반납한다."""
    pool = _get_pool()
    conn = pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)


KST = timezone(timedelta(hours=9))


def ms(dt: Optional[datetime]) -> Optional[int]:
    return int(dt.timestamp() * 1000) if dt else None


def from_ms(v: Optional[int]) -> Optional[datetime]:
    return datetime.fromtimestamp(v / 1000, tz=timezone.utc) if v else None


# ---------- 인증 ----------
# 키가 설정되지 않았으면 전부 거부한다(설정 누락으로 서버가 열린 채 뜨는 것을 막는다).
def _check(given: Optional[str], expected: str):
    if not expected:
        raise HTTPException(503, "서버 인증 키가 설정되지 않았습니다")
    if not given or not hmac.compare_digest(given, expected):
        raise HTTPException(401, "인증 실패")


def require_edge(x_edge_key: Optional[str] = Header(None)):
    _check(x_edge_key, EDGE_KEY)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def require_user(authorization: Optional[str] = Header(None),
                 x_app_key: Optional[str] = Header(None)) -> Optional[dict]:
    """세션(Bearer)이면 로그인한 담당자를 돌려준다. 공용 앱 키면 None (과도기 호환)."""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(None, 1)[1].strip()
        with db() as conn:
            cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            cur.execute(
                """UPDATE sessions s SET last_used_at = now()
                   FROM caregivers c
                   WHERE s.token_hash = %s AND c.id = s.caregiver_id
                     AND s.expires_at > now() AND c.active
                   RETURNING c.id, c.worker_key, c.name, c.email, c.center_id""",
                (_hash(token),),
            )
            row = cur.fetchone()
        if row is None:
            raise HTTPException(401, "로그인이 만료되었거나 유효하지 않습니다")
        return dict(row)
    _check(x_app_key, APP_KEY)
    return None


def center_of(user: Optional[dict]) -> Optional[str]:
    """이 사용자가 볼 수 있는 센터. None 이면 전체(관리자·공용 앱 키)."""
    return user["center_id"] if user else None


# 어르신이 이 센터에 보이는가: 전체 보기이거나, 공통 어르신이거나, 같은 센터
VISIBLE = "(%(center)s::text IS NULL OR eu.center_id IS NULL OR eu.center_id = %(center)s)"


# ---------- 공통 ----------
def ensure_elder(cur, participant_id: str) -> int:
    """처음 보는 참가자는 미등록 상태로 자동 생성한다(프로필은 관리자가 채운다)."""
    cur.execute(
        """INSERT INTO elderly_users (participant_id, name) VALUES (%s, %s)
           ON CONFLICT (participant_id) DO NOTHING""",
        (participant_id, f"참가자 {participant_id[-4:].upper()}"),
    )
    cur.execute("SELECT id FROM elderly_users WHERE participant_id = %s", (participant_id,))
    return cur.fetchone()[0]


def add_event(cur, alert_id: int, event: str, actor: Optional[str] = None, note: Optional[str] = None):
    cur.execute(
        "INSERT INTO alert_events (alert_id, event, actor, note) VALUES (%s, %s, %s, %s)",
        (alert_id, event, actor, note),
    )


def sync_caregivers():
    """.env 의 CAREGIVERS 명단을 caregivers 테이블에 미리 등록한다(관리자 등).
    앱에서 직접 가입한 담당자는 건드리지 않는다. 막을 사람은 DB 에서 active=false 로 둔다."""
    if not CAREGIVERS:
        return
    with db() as conn:
        cur = conn.cursor()
        for item in CAREGIVERS:
            email, name, center = (item.split(":") + ["", ""])[:3]
            email = email.strip().lower()
            cur.execute(
                """INSERT INTO caregivers (worker_key, name, email, active, center_id)
                   VALUES (%s, %s, %s, TRUE, %s)
                   ON CONFLICT (worker_key) DO UPDATE SET
                     name = COALESCE(NULLIF(EXCLUDED.name, ''), caregivers.name),
                     email = EXCLUDED.email, active = TRUE, center_id = EXCLUDED.center_id""",
                (email, name.strip() or email.split("@")[0], email, center.strip().upper() or None),
            )


@app.on_event("startup")
def _startup():
    try:
        sync_caregivers()
    except Exception as e:                      # DB 준비 전이어도 서버는 뜨게 한다
        print(f"[startup] 담당자 명단 동기화 실패: {e}", flush=True)


class GoogleLogin(BaseModel):
    id_token: str


class GoogleSignup(BaseModel):
    id_token: str
    center_id: str
    name: str = ""                              # 비우면 구글 계정 이름


_google_request = google_requests.Request()


def verify_google(id_token: str) -> dict:
    """앱이 받은 구글 ID 토큰의 서명·만료·발급 대상(aud = 웹 클라이언트 ID)을 검증한다."""
    if not GOOGLE_WEB_CLIENT_ID:
        raise HTTPException(503, "GOOGLE_WEB_CLIENT_ID 가 설정되지 않았습니다")
    try:
        info = google_id_token.verify_oauth2_token(
            id_token, _google_request, GOOGLE_WEB_CLIENT_ID, clock_skew_in_seconds=10)
    except ValueError:
        raise HTTPException(401, "유효하지 않은 구글 로그인입니다")
    if info.get("iss") not in ("accounts.google.com", "https://accounts.google.com"):
        raise HTTPException(401, "유효하지 않은 발급자입니다")
    if not info.get("email_verified"):
        raise HTTPException(401, "이메일이 확인되지 않은 계정입니다")
    return info


def _caregiver_json(cur, cg: dict) -> dict:
    center = None
    if cg["center_id"]:
        cur.execute("SELECT id, name FROM centers WHERE id = %s", (cg["center_id"],))
        row = cur.fetchone()
        center = {"id": row["id"], "name": row["name"]} if row else None
    return {"id": cg["worker_key"], "name": cg["name"], "email": cg["email"], "center": center}


def _new_session(cur, cg: dict) -> dict:
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
    cur.execute("INSERT INTO sessions (token_hash, caregiver_id, expires_at) VALUES (%s, %s, %s)",
                (_hash(token), cg["id"], expires))
    return {"token": token, "expiresAt": ms(expires), "caregiver": _caregiver_json(cur, cg)}


CAREGIVER_COLS = "id, worker_key, name, email, google_sub, center_id, active"


@app.get("/api/v1/centers")
def list_centers():
    with db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SELECT id, name FROM centers ORDER BY sort, id")
        return {"centers": cur.fetchall(), "signupOpen": SIGNUP_OPEN}


@app.post("/api/v1/auth/signup")
def signup_google(payload: GoogleSignup):
    """구글 계정으로 회원가입한다. 센터를 고르고, 가입하면 바로 로그인된다."""
    if not SIGNUP_OPEN:
        raise HTTPException(403, "지금은 회원가입을 받지 않습니다. 관리자에게 등록을 요청하세요")
    info = verify_google(payload.id_token)
    email, sub = info["email"].lower(), info["sub"]
    center_id = payload.center_id.strip().upper()
    name = payload.name.strip()[:30] or info.get("name") or email.split("@")[0]

    with db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SELECT 1 FROM centers WHERE id = %s", (center_id,))
        if cur.fetchone() is None:
            raise HTTPException(422, "센터를 선택해 주세요")
        cur.execute(f"SELECT {CAREGIVER_COLS} FROM caregivers WHERE lower(email) = %s OR google_sub = %s",
                    (email, sub))
        if cur.fetchone() is not None:
            raise HTTPException(409, "이미 가입된 계정이에요. 로그인해 주세요")
        try:
            cur.execute(
                f"""INSERT INTO caregivers (worker_key, name, email, google_sub, center_id, active)
                    VALUES (%s, %s, %s, %s, %s, TRUE) RETURNING {CAREGIVER_COLS}""",
                (email, name, email, sub, center_id),
            )
        except psycopg2.errors.UniqueViolation:     # 같은 계정으로 가입 버튼을 두 번 눌렀을 때
            raise HTTPException(409, "이미 가입된 계정이에요. 로그인해 주세요")
        return _new_session(cur, cur.fetchone())


@app.post("/api/v1/auth/google")
def login_google(payload: GoogleLogin):
    """앱이 받은 구글 ID 토큰을 검증하고, 가입한 요양보호사면 세션 토큰을 준다."""
    info = verify_google(payload.id_token)
    email, sub = info["email"].lower(), info["sub"]

    with db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(f"SELECT {CAREGIVER_COLS} FROM caregivers WHERE lower(email) = %s", (email,))
        cg = cur.fetchone()
        if cg is None:
            raise HTTPException(404, "가입되지 않은 계정이에요. 회원가입을 먼저 해 주세요")
        if not cg["active"]:
            raise HTTPException(403, "사용이 중지된 계정입니다. 관리자에게 문의하세요")
        if cg["google_sub"] and cg["google_sub"] != sub:
            raise HTTPException(403, "이 이메일에 연결된 구글 계정과 다릅니다")
        cur.execute("UPDATE caregivers SET google_sub = %s, name = COALESCE(NULLIF(name, ''), %s) WHERE id = %s",
                    (sub, info.get("name") or cg["name"], cg["id"]))
        return _new_session(cur, cg)


@app.get("/api/v1/auth/me")
def whoami(user: Optional[dict] = Depends(require_user)):
    if user is None:
        raise HTTPException(401, "로그인이 필요합니다")
    with db() as conn:
        return _caregiver_json(conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor), user)


@app.post("/api/v1/auth/logout")
def logout(authorization: Optional[str] = Header(None)):
    if authorization and authorization.lower().startswith("bearer "):
        with db() as conn:
            conn.cursor().execute("DELETE FROM sessions WHERE token_hash = %s",
                                  (_hash(authorization.split(None, 1)[1].strip()),))
    return {"status": "ok"}


@app.get("/health")
def health():
    with db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT 1")
    return {"status": "ok"}


# ---------- 엣지 → 서버 ----------
class EdgeAlert(BaseModel):
    participant_id: str
    alert_key: str                      # '<참가자>.<유형>.<YYYYMMDD>'
    alert_type: str
    kind: Optional[str] = None
    severity: str
    headline: Optional[str] = None
    detail: Optional[str] = None
    confidence: Optional[float] = None
    detected_at: datetime


class EdgeAlertBatch(BaseModel):
    alerts: List[EdgeAlert]


@app.post("/api/v1/alerts", dependencies=[Depends(require_edge)])
def upload_alerts(payload: EdgeAlertBatch):
    """같은 alert_key 는 한 건으로 갱신한다. 매시간 판정이 돌아도 알림이 쌓이지 않는다."""
    created = updated = unchanged = 0
    with db() as conn:
        cur = conn.cursor()
        for a in payload.alerts:
            sev = SEVERITY_ALIAS.get(a.severity, a.severity)
            if sev not in ("DANGER", "WARN", "SAFE"):
                raise HTTPException(422, f"알 수 없는 severity: {a.severity}")
            user_id = ensure_elder(cur, a.participant_id)
            cur.execute("SELECT id, severity, headline, detail FROM alerts WHERE alert_key = %s FOR UPDATE",
                        (a.alert_key,))
            row = cur.fetchone()
            if row is None:
                cur.execute(
                    """INSERT INTO alerts (alert_key, user_id, alert_type, kind, severity, headline,
                                          detail, confidence, detected_at)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                    (a.alert_key, user_id, a.alert_type, a.kind, sev, a.headline, a.detail,
                     a.confidence, a.detected_at),
                )
                add_event(cur, cur.fetchone()[0], "detected", note=a.headline)
                created += 1
            elif (row[1], row[2], row[3]) != (sev, a.headline, a.detail):
                cur.execute(
                    """UPDATE alerts SET kind=%s, severity=%s, headline=%s, detail=%s, confidence=%s,
                                         updated_at=now() WHERE id=%s""",
                    (a.kind, sev, a.headline, a.detail, a.confidence, row[0]),
                )
                if row[1] != sev and sev == "DANGER":   # 심각도가 올라갈 때만 이력에 남긴다
                    add_event(cur, row[0], "escalated", note=a.headline)
                updated += 1
            else:
                unchanged += 1
            cur.execute("UPDATE elderly_users SET edge_synced_at = now() WHERE id = %s", (user_id,))
    return {"status": "ok", "created": created, "updated": updated, "unchanged": unchanged}


class EdgeDay(BaseModel):
    date: str                                   # YYYY-MM-DD
    wake_minutes: Optional[int] = None
    resting_hr: Optional[float] = None
    gait_quality_score: Optional[float] = None
    worn_minutes: Optional[int] = None
    walking_minutes: Optional[int] = None
    activity_mean: Optional[float] = None


class EdgeBaseline(BaseModel):
    avg_wake_minutes: Optional[int] = None
    wake_time_stddev_minutes: Optional[float] = None
    avg_resting_hr: Optional[float] = None
    avg_activity: Optional[float] = None
    window_days: int = 30


class EdgeParticipant(BaseModel):
    participant_id: str
    last_seen: Optional[datetime] = None
    channels: List[str] = []
    baseline: Optional[EdgeBaseline] = None
    days: List[EdgeDay] = []


class EdgeDailyBatch(BaseModel):
    participants: List[EdgeParticipant]


@app.post("/api/v1/daily-features", dependencies=[Depends(require_edge)])
def upload_daily_features(payload: EdgeDailyBatch):
    """알림이 없는 날에도 매시간 올라오므로, 엣지 동기화 시각(판정 신선도)도 여기서 갱신한다."""
    with db() as conn:
        cur = conn.cursor()
        for p in payload.participants:
            user_id = ensure_elder(cur, p.participant_id)
            b = p.baseline
            cur.execute(
                """UPDATE elderly_users SET channels=%s, last_seen=%s, edge_synced_at=now(),
                       usual_wake_minutes = COALESCE(%s, usual_wake_minutes),
                       wake_tolerance_minutes = COALESCE(%s, wake_tolerance_minutes)
                   WHERE id=%s""",
                (",".join(p.channels), p.last_seen,
                 b.avg_wake_minutes if b else None,
                 max(30, int(b.wake_time_stddev_minutes)) if b and b.wake_time_stddev_minutes else None,
                 user_id),
            )
            if b:
                cur.execute(
                    """INSERT INTO baseline_patterns (user_id, avg_wake_minutes, wake_time_stddev_minutes,
                                                      avg_resting_hr, avg_activity, window_days, last_calculated)
                       VALUES (%s,%s,%s,%s,%s,%s,now())
                       ON CONFLICT (user_id) DO UPDATE SET
                         avg_wake_minutes=EXCLUDED.avg_wake_minutes,
                         wake_time_stddev_minutes=EXCLUDED.wake_time_stddev_minutes,
                         avg_resting_hr=EXCLUDED.avg_resting_hr, avg_activity=EXCLUDED.avg_activity,
                         window_days=EXCLUDED.window_days, last_calculated=now()""",
                    (user_id, b.avg_wake_minutes, b.wake_time_stddev_minutes, b.avg_resting_hr,
                     b.avg_activity, b.window_days),
                )
            for d in p.days:
                cur.execute(
                    """INSERT INTO daily_summaries (user_id, summary_date, wake_minutes, resting_hr,
                           gait_quality_score, worn_minutes, walking_minutes, activity_mean)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (user_id, summary_date) DO UPDATE SET
                         wake_minutes=EXCLUDED.wake_minutes, resting_hr=EXCLUDED.resting_hr,
                         gait_quality_score=EXCLUDED.gait_quality_score, worn_minutes=EXCLUDED.worn_minutes,
                         walking_minutes=EXCLUDED.walking_minutes, activity_mean=EXCLUDED.activity_mean""",
                    (user_id, d.date, d.wake_minutes, d.resting_hr, d.gait_quality_score,
                     d.worn_minutes, d.walking_minutes, d.activity_mean),
                )
    return {"status": "ok", "participants": len(payload.participants)}


class ElderProfile(BaseModel):
    participant_id: str
    center_id: Optional[str] = None             # 비우면 모든 센터에 공통으로 보인다
    name: str
    age: Optional[int] = None
    gender: Optional[str] = None
    building: Optional[str] = None
    unit: Optional[str] = None
    years_alone: Optional[int] = None
    phone: Optional[str] = None
    guardian_name: Optional[str] = None
    guardian_relation: Optional[str] = None
    guardian_phone: Optional[str] = None
    notes: Optional[str] = None


class ElderBatch(BaseModel):
    elders: List[ElderProfile]


@app.post("/api/v1/elders", dependencies=[Depends(require_edge)])
def upsert_elders(payload: ElderBatch):
    """어르신 프로필과 소속 센터를 등록한다(관리자·시드 스크립트용). 등록하면 '미등록' 표시가 사라진다."""
    with db() as conn:
        cur = conn.cursor()
        for e in payload.elders:
            center = e.center_id.strip().upper() if e.center_id else None
            if center:
                cur.execute("SELECT 1 FROM centers WHERE id = %s", (center,))
                if cur.fetchone() is None:
                    raise HTTPException(422, f"없는 센터: {e.center_id}")
            cur.execute(
                """INSERT INTO elderly_users (participant_id, name, center_id, age, gender, building, unit,
                       years_alone, phone, guardian_name, guardian_relation, guardian_phone, notes, registered)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,TRUE)
                   ON CONFLICT (participant_id) DO UPDATE SET
                     name=EXCLUDED.name, center_id=EXCLUDED.center_id, age=EXCLUDED.age,
                     gender=EXCLUDED.gender, building=EXCLUDED.building, unit=EXCLUDED.unit,
                     years_alone=EXCLUDED.years_alone, phone=EXCLUDED.phone,
                     guardian_name=EXCLUDED.guardian_name, guardian_relation=EXCLUDED.guardian_relation,
                     guardian_phone=EXCLUDED.guardian_phone, notes=EXCLUDED.notes, registered=TRUE""",
                (e.participant_id, e.name, center, e.age, e.gender, e.building, e.unit, e.years_alone,
                 e.phone, e.guardian_name, e.guardian_relation, e.guardian_phone, e.notes),
            )
    return {"status": "ok", "elders": len(payload.elders)}


class ActivityRecord(BaseModel):
    timestamp: datetime
    step_count: int
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    activity_level: Optional[float] = None


class ActivityUpload(BaseModel):
    device_id: str
    records: List[ActivityRecord]


@app.post("/api/v1/activity", dependencies=[Depends(require_edge)])
def upload_activity(payload: ActivityUpload):
    with db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT id FROM elderly_users WHERE device_id = %s", (payload.device_id,))
        row = cur.fetchone()
        if row is None:
            raise HTTPException(404, "등록되지 않은 device_id입니다")
        user_id = row[0]
        inserted, latest_ts = 0, None
        for rec in payload.records:
            cur.execute(
                """INSERT INTO activity_logs (user_id, timestamp, step_count, latitude, longitude, activity_level)
                   VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (user_id, timestamp) DO NOTHING""",
                (user_id, rec.timestamp, rec.step_count, rec.latitude, rec.longitude, rec.activity_level),
            )
            inserted += cur.rowcount
            if latest_ts is None or rec.timestamp > latest_ts:
                latest_ts = rec.timestamp
    return {"status": "ok", "received": len(payload.records), "inserted": inserted, "synced_up_to": latest_ts}


# ---------- 서버 → 앱 ----------
def _elder_json(e):
    return {
        "id": e["participant_id"] or f"user-{e['id']}",
        "name": e["name"],
        "age": e["age"] or 0,
        "gender": e["gender"] or "-",
        "building": e["building"] or "-",
        "unit": e["unit"] or "-",
        "yearsAlone": e["years_alone"] or 0,
        "phone": e["phone"] or "",
        "guardianName": e["guardian_name"],
        "guardianRelation": e["guardian_relation"],
        "guardianPhone": e["guardian_phone"],
        "usualWakeMinutes": e["usual_wake_minutes"] or 0,
        "wakeToleranceMinutes": e["wake_tolerance_minutes"] or 60,
        "notes": e["notes"] or ("" if e["registered"] else "미등록 대상자 — 관리자가 프로필을 입력해야 합니다"),
    }


def _alert_json(a):
    out = {
        "id": a["alert_key"],
        "elderId": a["participant_id"] or f"user-{a['user_id']}",
        "severity": a["severity"],
        "kind": a["kind"] or a["alert_type"],
        "headline": a["headline"] or "",
        "detail": a["detail"] or "",
        "occurredAt": ms(a["detected_at"]),
        "confidence": int(a["confidence"] or 0),
        "read": False,                          # 읽음 여부는 기기별 상태라 서버가 관리하지 않는다
    }
    if a["claimed_by"]:
        out["claim"] = {"workerId": a["claimed_by"], "workerName": a["claimed_by_name"] or "",
                        "claimedAt": ms(a["claimed_at"])}
    if a["resolution_outcome"]:
        out["resolution"] = {"outcome": a["resolution_outcome"], "note": a["resolution_note"] or "",
                             "workerName": a["resolved_by_name"] or "", "resolvedAt": ms(a["resolved_at"])}
    return out


def _log_json(ev):
    kind, actor, note = ev["kind"] or ev["alert_type"], ev["actor"] or "", ev["note"] or ""
    title, subtitle = {
        "detected": (f"{kind} 감지", note),
        "escalated": (f"{kind} · 긴급으로 격상", note),
        "claimed": ("대응 담당 지정", f"{actor}님이 대응을 시작함"),
        "taken_over": ("대응 이어받음", f"{actor}님이 {note}님에게서 대응을 이어받음"),
        "released": ("대응 담당 해제", f"{actor}님이 처리 중 표시를 해제함"),
        "resolved": (f"대응 완료 · {OUTCOMES.get(ev['outcome'] or '', '')}", f"{note} · {actor}".strip(" ·")),
    }.get(ev["event"], (ev["event"], note))
    return {"id": f"e-{ev['id']}", "elderId": ev["participant_id"] or f"user-{ev['user_id']}",
            "at": ms(ev["at"]), "title": title, "subtitle": subtitle,
            "critical": ev["event"] in ("detected", "escalated") and ev["severity"] == "DANGER"}


@app.get("/api/v1/alerts")
def get_feed(since: int = 0, status: Optional[str] = None, user: Optional[dict] = Depends(require_user)):
    q = {"center": center_of(user), "st": status}
    with db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            f"""SELECT (SELECT max(edge_synced_at) FROM elderly_users eu WHERE {VISIBLE}) AS generated_at,
                       GREATEST((SELECT max(edge_synced_at) FROM elderly_users eu WHERE {VISIBLE}),
                                (SELECT max(a.updated_at) FROM alerts a
                                   JOIN elderly_users eu ON eu.id = a.user_id WHERE {VISIBLE}),
                                (SELECT max(ev.at) FROM alert_events ev JOIN alerts a ON a.id = ev.alert_id
                                   JOIN elderly_users eu ON eu.id = a.user_id WHERE {VISIBLE})) AS changed_at""",
            q,
        )
        r = cur.fetchone()
        changed = ms(r["changed_at"]) or 0
        if since and changed <= since:
            return {"updated": False, "since": since}
        generated = ms(r["generated_at"]) or 0

        # 우리 센터 어르신을 먼저, 공통(실측) 어르신은 뒤에
        cur.execute(f"SELECT * FROM elderly_users eu WHERE {VISIBLE} ORDER BY (eu.center_id IS NULL), eu.id", q)
        elders = [_elder_json(e) for e in cur.fetchall()]

        # 최근 7일 알림 + 그보다 오래됐어도 아직 끝나지 않은 알림
        cur.execute(
            """SELECT a.*, eu.participant_id FROM alerts a JOIN elderly_users eu ON eu.id = a.user_id
               WHERE (a.detected_at > now() - interval '7 days' OR a.status <> '완료')
                 AND (%(st)s::text IS NULL OR a.status = %(st)s) AND """ + VISIBLE + """
               ORDER BY a.detected_at DESC""",
            q,
        )
        alerts = [_alert_json(a) for a in cur.fetchall()]

        cur.execute(
            """SELECT ev.id, ev.at, ev.event, ev.actor, ev.note, a.kind, a.alert_type, a.severity,
                      a.resolution_outcome AS outcome, a.user_id, eu.participant_id
               FROM alert_events ev JOIN alerts a ON a.id = ev.alert_id
               JOIN elderly_users eu ON eu.id = a.user_id
               WHERE ev.at > now() - interval '7 days' AND """ + VISIBLE + """ ORDER BY ev.at DESC""",
            q,
        )
        logs = {}
        for ev in cur.fetchall():
            item = _log_json(ev)
            logs.setdefault(item["elderId"], []).append(item)

        cur.execute(
            """SELECT ds.summary_date, ds.wake_minutes, ds.user_id, eu.participant_id
               FROM daily_summaries ds JOIN elderly_users eu ON eu.id = ds.user_id
               WHERE ds.summary_date > (now() AT TIME ZONE 'Asia/Seoul')::date - 7 AND """ + VISIBLE + """
               ORDER BY ds.summary_date""",
            q,
        )
        today = datetime.now(KST).date()          # 컨테이너 시간대(UTC)가 아니라 한국 날짜 기준
        wake = {}
        for w in cur.fetchall():
            pid = w["participant_id"] or f"user-{w['user_id']}"
            is_today = w["summary_date"] == today
            wake.setdefault(pid, []).append({
                "dayLabel": "오늘" if is_today else w["summary_date"].strftime("%m/%d"),
                "wakeMinutes": w["wake_minutes"], "isToday": is_today})

    return {"updated": True, "generatedAt": generated,
            "sync": {"lastSyncAt": generated, "signal": "STRONG", "syncing": False},
            "elders": elders, "alerts": alerts, "logs": logs, "wake": wake}


class ClaimRequest(BaseModel):
    # 세션으로 호출하면 무시된다(서버가 세션에서 정함). 공용 앱 키일 때만 쓴다.
    caregiver_id: str = ""
    caregiver_name: str = ""


def _who(user: Optional[dict], given_id: str, given_name: str):
    if user is not None:
        return user["worker_key"], user["name"]
    if not given_id:
        raise HTTPException(422, "caregiver_id 가 필요합니다")
    return given_id, given_name


def _lock_alert(cur, alert_id: str, user: Optional[dict]):
    """다른 센터 어르신의 알림은 없는 것으로 취급한다(존재 여부도 알려주지 않는다)."""
    cur.execute(
        f"""SELECT a.id, a.status, a.claimed_by, a.claimed_by_name
            FROM alerts a JOIN elderly_users eu ON eu.id = a.user_id
            WHERE a.alert_key = %(key)s AND {VISIBLE} FOR UPDATE OF a""",
        {"key": alert_id, "center": center_of(user)},
    )
    row = cur.fetchone()
    if row is None:
        raise HTTPException(404, "해당 알림을 찾을 수 없습니다")
    return row


@app.patch("/api/v1/alerts/{alert_id}/claim")
@app.post("/api/v1/alerts/{alert_id}/claim")     # 안드로이드 HttpURLConnection 은 PATCH 를 보낼 수 없다
def claim_alert(alert_id: str, payload: ClaimRequest, user: Optional[dict] = Depends(require_user)):
    """담당 지정. 다른 담당자가 잡고 있으면 이어받되, 누구에게서 이어받았는지 이력에 남긴다."""
    cid, cname = _who(user, payload.caregiver_id, payload.caregiver_name)
    payload = ClaimRequest(caregiver_id=cid, caregiver_name=cname)
    with db() as conn:
        cur = conn.cursor()
        aid, status, prev_id, prev_name = _lock_alert(cur, alert_id, user)
        if status == "완료":
            raise HTTPException(409, "이미 대응이 완료된 알림입니다")
        if prev_id == payload.caregiver_id:
            return {"status": "ok", "alert_id": alert_id, "taken_over_from": None}
        cur.execute(
            """UPDATE alerts SET status='처리중', claimed_by=%s, claimed_by_name=%s,
                                 claimed_at=now(), updated_at=now() WHERE id=%s""",
            (payload.caregiver_id, payload.caregiver_name, aid),
        )
        if user is None:
            cur.execute(
                """INSERT INTO caregivers (worker_key, name) VALUES (%s, %s)
                   ON CONFLICT (worker_key) DO UPDATE SET name = EXCLUDED.name""",
                (payload.caregiver_id, payload.caregiver_name or payload.caregiver_id),
            )
        if prev_id:
            add_event(cur, aid, "taken_over", payload.caregiver_name, prev_name)
        else:
            add_event(cur, aid, "claimed", payload.caregiver_name)
    return {"status": "ok", "alert_id": alert_id, "taken_over_from": prev_name if prev_id else None}


@app.delete("/api/v1/alerts/{alert_id}/claim")
def release_claim(alert_id: str, caregiver_id: str = "", user: Optional[dict] = Depends(require_user)):
    caregiver_id, _ = _who(user, caregiver_id, "")
    with db() as conn:
        cur = conn.cursor()
        aid, status, prev_id, _ = _lock_alert(cur, alert_id, user)
        if prev_id != caregiver_id:
            raise HTTPException(409, "본인이 담당한 알림만 해제할 수 있습니다")
        cur.execute(
            """UPDATE alerts SET status='미처리', claimed_by=NULL, claimed_by_name=NULL, claimed_at=NULL,
                                 updated_at=now() WHERE id=%s""",
            (aid,),
        )
        cur.execute("SELECT name FROM caregivers WHERE worker_key=%s", (caregiver_id,))
        who = cur.fetchone()
        add_event(cur, aid, "released", who[0] if who else caregiver_id)
    return {"status": "ok", "alert_id": alert_id}


class ResolutionRequest(BaseModel):
    """앱(RelayClient.postResolution)이 보내는 형식 그대로 받는다."""
    outcome: str
    note: str = ""
    workerName: str = ""
    workerId: Optional[str] = None
    resolvedAt: Optional[int] = None            # epoch ms
    elderId: Optional[str] = None


@app.post("/api/v1/alerts/{alert_id}/resolution")
def resolve_alert(alert_id: str, payload: ResolutionRequest, user: Optional[dict] = Depends(require_user)):
    if user is not None:                        # 세션이면 처리한 사람은 서버가 정한다
        payload.workerId, payload.workerName = user["worker_key"], user["name"]
    if payload.outcome not in OUTCOMES:
        raise HTTPException(422, f"outcome 은 {', '.join(OUTCOMES)} 중 하나여야 합니다")
    with db() as conn:
        cur = conn.cursor()
        aid, _, prev_id, _ = _lock_alert(cur, alert_id, user)
        cur.execute(
            """UPDATE alerts SET status='완료', resolution_outcome=%s, resolution_note=%s,
                   resolved_by_name=%s, resolved_at=COALESCE(%s, now()), updated_at=now(),
                   claimed_by = COALESCE(claimed_by, %s),
                   claimed_by_name = COALESCE(claimed_by_name, %s),
                   claimed_at = COALESCE(claimed_at, now())
               WHERE id=%s""",
            (payload.outcome, payload.note, payload.workerName, from_ms(payload.resolvedAt),
             payload.workerId or payload.workerName or None, payload.workerName or None, aid),
        )
        add_event(cur, aid, "resolved", payload.workerName, payload.note)
    return {"ok": True, "status": "ok", "alert_id": alert_id}
