-- ============================================================
-- 메인 서버 DB 스키마 (PostgreSQL / TimescaleDB)
-- 돌봄지킴이 (RoutineGuard) · 팀 Artifex
-- ============================================================
-- docker-compose 로 DB 를 처음 띄울 때 /docker-entrypoint-initdb.d 에서
-- 자동 실행된다. 이미 만들어진 DB 에 다시 적용해도 안전하도록 IF NOT EXISTS 를 쓴다.
--
-- 흐름: 엣지(Jetson)가 판정 결과를 올리고(alerts, daily_summaries),
--       담당자 앱이 조회·담당 지정·대응 결과 기록을 한다.
-- ============================================================

-- 0. 센터 (요양보호사 소속). 담당자는 자기 센터의 어르신만 본다.
CREATE TABLE IF NOT EXISTS centers (
    id    TEXT PRIMARY KEY,                         -- 'A' ~ 'E'
    name  TEXT NOT NULL,
    sort  INTEGER NOT NULL DEFAULT 0
);
INSERT INTO centers (id, name, sort) VALUES
    ('A', 'A센터', 1), ('B', 'B센터', 2), ('C', 'C센터', 3), ('D', 'D센터', 4), ('E', 'E센터', 5)
ON CONFLICT (id) DO NOTHING;

-- 1. 어르신 (대상자)
--    엣지가 처음 보는 참가자의 판정을 올리면 registered=false 로 자동 생성된다.
--    이름·주소 등 프로필은 관리자가 채운 뒤 registered=true 로 바꾼다.
CREATE TABLE IF NOT EXISTS elderly_users (
    id                      SERIAL PRIMARY KEY,
    participant_id          TEXT UNIQUE,            -- 워치/중계 서버가 쓰는 참가자 ID
    device_id               TEXT UNIQUE,            -- (기존 /activity 업로드용 기기 ID)
    name                    TEXT NOT NULL,
    address                 TEXT,
    age                     INTEGER,
    gender                  TEXT,
    building                TEXT,
    unit                    TEXT,
    years_alone             INTEGER,
    phone                   TEXT,
    guardian_name           TEXT,
    guardian_relation       TEXT,
    guardian_phone          TEXT,
    usual_wake_minutes      INTEGER,                -- 평소 기상 시각(자정 기준 분). 엣지 기준선에서 갱신
    wake_tolerance_minutes  INTEGER DEFAULT 60,
    notes                   TEXT,
    registered              BOOLEAN NOT NULL DEFAULT FALSE,
    channels                TEXT,                   -- 판정 가능한 채널 (엣지 보고, 예: '활동량,안정심박,미착용')
    last_seen               TIMESTAMPTZ,            -- 워치 데이터가 마지막으로 들어온 시각
    edge_synced_at          TIMESTAMPTZ,            -- 엣지가 마지막으로 이 어르신 판정을 올린 시각
    center_id               TEXT REFERENCES centers(id),  -- NULL = 모든 센터에 공통으로 보임 (실측 참가자)
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_elderly_center ON elderly_users (center_id);

-- 2. 담당자 (요양보호사)
--    앱에서 구글 계정으로 회원가입하며 센터를 고른다. center_id 가 NULL 이면 전체 센터를 보는 관리자
--    (.env 의 CAREGIVERS 로 미리 등록). active=false 면 로그인할 수 없다.
CREATE TABLE IF NOT EXISTS caregivers (
    id          SERIAL PRIMARY KEY,
    worker_key  TEXT UNIQUE NOT NULL,               -- 앱의 Worker.id (구글 로그인 담당자는 이메일)
    name        TEXT NOT NULL,
    phone       TEXT,
    email       TEXT,
    google_sub  TEXT,                               -- 구글 계정 고유 ID (첫 로그인 때 연결)
    active      BOOLEAN NOT NULL DEFAULT TRUE,
    center_id   TEXT REFERENCES centers(id),        -- 소속 센터. NULL = 관리자(전체)
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_caregivers_email ON caregivers (lower(email));
CREATE UNIQUE INDEX IF NOT EXISTS idx_caregivers_google_sub ON caregivers (google_sub);

-- 2-1. 로그인 세션 (토큰 원문 대신 해시만 저장)
CREATE TABLE IF NOT EXISTS sessions (
    token_hash    TEXT PRIMARY KEY,
    caregiver_id  INTEGER NOT NULL REFERENCES caregivers(id) ON DELETE CASCADE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at    TIMESTAMPTZ NOT NULL,
    last_used_at  TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_sessions_caregiver ON sessions (caregiver_id);

-- 3. 걸음/활동 로그 (기존 POST /api/v1/activity 용)
--    주의: 위경도를 중앙 서버에 저장하면 "종단 행동 기록은 엣지에만 둔다"는
--    설계 원칙과 충돌한다. 엣지 판정 파이프라인은 이 테이블을 쓰지 않는다.
CREATE TABLE IF NOT EXISTS activity_logs (
    id              BIGSERIAL PRIMARY KEY,
    user_id         INTEGER NOT NULL REFERENCES elderly_users(id) ON DELETE CASCADE,
    timestamp       TIMESTAMPTZ NOT NULL,
    step_count      INTEGER,
    latitude        DOUBLE PRECISION,
    longitude       DOUBLE PRECISION,
    activity_level  REAL,
    UNIQUE (user_id, timestamp)
);

-- 4. 알림
--    alert_key 는 엣지가 만드는 안정 키 '<참가자>.<유형>.<YYYYMMDD>' — 같은 날 같은 유형은
--    한 건으로 갱신된다(매시간 판정이 돌아도 알림이 쌓이지 않는다). 앱은 이 키를 알림 id 로 쓴다.
CREATE TABLE IF NOT EXISTS alerts (
    id                  SERIAL PRIMARY KEY,
    alert_key           TEXT UNIQUE NOT NULL,
    user_id             INTEGER NOT NULL REFERENCES elderly_users(id) ON DELETE CASCADE,
    alert_type          TEXT NOT NULL,              -- wake_delay | no_wake | activity_drop | resting_hr_deviation | no_wear | data_gap
    kind                TEXT,                       -- 화면 표시용 유형명 (예: '안정심박 상승')
    severity            TEXT NOT NULL CHECK (severity IN ('DANGER', 'WARN', 'SAFE')),
    headline            TEXT,                       -- 행동 가능한 한 문장 (예: '평소보다 활동량이 24% 수준이에요')
    detail              TEXT,
    confidence          REAL,                       -- 0~100
    detected_at         TIMESTAMPTZ NOT NULL,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    status              TEXT NOT NULL DEFAULT '미처리' CHECK (status IN ('미처리', '처리중', '완료')),
    claimed_by          TEXT,                       -- caregivers.worker_key
    claimed_by_name     TEXT,
    claimed_at          TIMESTAMPTZ,
    resolution_outcome  TEXT CHECK (resolution_outcome IN (
                            'SAFE_CONFIRMED', 'PHONE_CONFIRMED', 'NEIGHBOR_CONFIRMED',
                            'HOSPITAL', 'NO_CONTACT', 'FALSE_ALARM')),
    resolution_note     TEXT,
    resolved_by_name    TEXT,
    resolved_at         TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_alerts_user_detected ON alerts (user_id, detected_at DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts (status);

-- 5. 알림 이력 (감지·담당 지정·해제·대응 완료) → 앱의 활동 로그로 보여준다
CREATE TABLE IF NOT EXISTS alert_events (
    id          BIGSERIAL PRIMARY KEY,
    alert_id    INTEGER NOT NULL REFERENCES alerts(id) ON DELETE CASCADE,
    at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    event       TEXT NOT NULL,                      -- detected | updated | claimed | taken_over | released | resolved
    actor       TEXT,
    note        TEXT
);
CREATE INDEX IF NOT EXISTS idx_alert_events_alert ON alert_events (alert_id, at DESC);

-- 6. 어르신별 일 단위 요약 (엣지가 올림) → 앱의 7일 기상 패턴 등에 쓴다
CREATE TABLE IF NOT EXISTS daily_summaries (
    user_id             INTEGER NOT NULL REFERENCES elderly_users(id) ON DELETE CASCADE,
    summary_date        DATE NOT NULL,
    wake_minutes        INTEGER,                    -- 아침 착용 기록이 있는 날만 (없으면 NULL)
    resting_hr          REAL,
    gait_quality_score  REAL,                       -- 걷는 동안의 걸음 규칙성(0~1)
    worn_minutes        INTEGER,
    walking_minutes     INTEGER,
    activity_mean       REAL,
    PRIMARY KEY (user_id, summary_date)
);

-- 7. 개인 기준선 요약 (엣지가 올림, 표시·점검용)
--    실제 판정은 엣지가 분 단위 기록으로 '같은 시간대'끼리 비교해 수행한다.
CREATE TABLE IF NOT EXISTS baseline_patterns (
    user_id                  INTEGER PRIMARY KEY REFERENCES elderly_users(id) ON DELETE CASCADE,
    avg_wake_minutes         INTEGER,
    wake_time_stddev_minutes REAL,
    avg_resting_hr           REAL,
    avg_activity             REAL,
    window_days              INTEGER DEFAULT 30,
    last_calculated          TIMESTAMPTZ NOT NULL DEFAULT now()
);
