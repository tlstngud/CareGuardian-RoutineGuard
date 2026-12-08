-- ============================================================
-- Jetson 엣지 로컬 DB 스키마 (SQLite)
-- 돌봄지킴이 (RoutineGuard) · 팀 Artifex
-- ============================================================
-- 역할: 중계 서버(Cloudflare Workers + R2)에서 받아온 원시 센서
-- 배치를 처리하기 위한 작업 공간. 메인 서버(PostgreSQL)와
-- 역할이 겹치지 않도록, 여기서는 "처리 진행 상태 · 캐시 · 전송
-- 대기열"만 다룬다.
--
-- 분 단위 특징(12차원 + 보행 질 4차원)은 양이 많아 참가자별 .npz 캐시로 두고,
-- 이 DB 에는 그 요약(일 단위)과 판정 결과만 둔다.
-- ============================================================

-- 1. 어떤 배치 파일까지 가져와 처리했는지 기록
--    → 같은 데이터를 중복 처리하지 않기 위함
CREATE TABLE IF NOT EXISTS ingestion_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id TEXT NOT NULL,       -- 중계 서버의 참가자 ID
    batch_key TEXT NOT NULL UNIQUE,     -- 중계 서버 객체 키 (예: incoming/2026/09/08/<참가자>/<기기>/<시각>-<uuid>.jsonl)
    fetched_at TEXT NOT NULL,           -- 다운로드 시각 (ISO 8601)
    processed INTEGER DEFAULT 0,        -- 0=미처리, 1=특징 추출에 반영됨
    processed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_ingestion_participant
    ON ingestion_log(participant_id, processed);

-- 2. 사용자별 일 단위 특징값 요약
CREATE TABLE IF NOT EXISTS daily_features (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id TEXT NOT NULL,
    feature_date TEXT NOT NULL,         -- YYYY-MM-DD
    step_count INTEGER,                 -- 워치가 걸음수를 보내지 않아 현재는 NULL (가속도·자이로·심박만 수신)
    gait_quality_score REAL,            -- 걷는 동안의 걸음 규칙성 중앙값 (0~1, 걷는 분이 5분 미만이면 NULL)
    resting_hr REAL,                    -- 안정심박수 (움직임이 거의 없는 분들의 심박 중앙값)
    wake_time TEXT,                     -- 첫 움직임 시각 HH:MM. 아침(05~10시) 착용 기록이 있는 날만 기록
    worn_minutes INTEGER,               -- 착용한 분 수
    walking_minutes INTEGER,            -- 보행이 감지된 분 수
    activity_mean REAL,                 -- 착용 중 평균 움직임 강도
    computed_at TEXT NOT NULL,
    UNIQUE(participant_id, feature_date)
);

CREATE INDEX IF NOT EXISTS idx_features_participant_date
    ON daily_features(participant_id, feature_date);

-- 3. 개인별 최근 30일 기준선 요약
--    → 메인 서버의 baseline_patterns 와 같은 개념. 표시·점검용이며,
--      실제 판정은 분 단위 캐시로 '오늘 기록이 있는 시간대'를 과거 같은 시간대와 비교한다
--      (하루 평균과 비교하면 밤 기록만 있는 오늘이 이상으로 보이는 편향이 생긴다).
CREATE TABLE IF NOT EXISTS baseline_patterns (
    participant_id TEXT PRIMARY KEY,
    avg_wake_time TEXT,
    wake_time_stddev_minutes REAL,
    avg_daily_steps REAL,               -- 걸음수 미수신으로 현재 NULL
    avg_resting_hr REAL,
    avg_activity REAL,
    window_days INTEGER DEFAULT 30,
    channels_available TEXT,            -- 판정 가능한 채널 (예: '활동량,안정심박,미착용')
    last_seen TEXT,                     -- 워치 데이터가 마지막으로 들어온 시각
    last_calculated TEXT NOT NULL
);

-- 4. 이상 탐지 결과를 메인 서버로 보내기 전 임시 저장 (outbox)
--    → 네트워크 단절 시에도 알림 유실 방지
--    alert_key = '<참가자>.<유형>.<YYYYMMDD>' : 같은 날 같은 유형은 한 건으로 갱신한다.
--    내용이 바뀌면 synced 를 0 으로 되돌려 다시 전송한다.
CREATE TABLE IF NOT EXISTS pending_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_key TEXT NOT NULL UNIQUE,
    participant_id TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    alert_type TEXT NOT NULL,           -- wake_delay | no_wake | activity_drop | resting_hr_deviation | no_wear | data_gap
    kind TEXT,                          -- 화면 표시용 유형명 (예: '안정심박 상승')
    severity TEXT,                      -- 'DANGER'(긴급) | 'WARN'(주의)
    confidence REAL,
    message TEXT,                       -- 행동 가능한 알림 문구 (예: "평소 같은 시간대보다 활동량이 24% 수준이에요")
    detail TEXT,
    synced INTEGER DEFAULT 0,           -- 0=메인 서버 미전송, 1=전송완료
    synced_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_alerts_synced
    ON pending_alerts(synced);
