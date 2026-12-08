-- 센터(A~E)와 회원가입
-- 이미 만들어진 DB 에 적용:
--   docker cp migrations/003_centers.sql routineguard-db:/tmp/ && docker exec routineguard-db psql -U routineguard -d routineguard_db -f /tmp/003_centers.sql
-- 새로 만드는 DB 는 schema.sql 에 같은 내용이 들어 있다.

CREATE TABLE IF NOT EXISTS centers (
    id    TEXT PRIMARY KEY,
    name  TEXT NOT NULL,
    sort  INTEGER NOT NULL DEFAULT 0
);
INSERT INTO centers (id, name, sort) VALUES
    ('A', 'A센터', 1), ('B', 'B센터', 2), ('C', 'C센터', 3), ('D', 'D센터', 4), ('E', 'E센터', 5)
ON CONFLICT (id) DO NOTHING;

-- 어르신: NULL = 모든 센터에 공통으로 보임 (실측 참가자)
ALTER TABLE elderly_users ADD COLUMN IF NOT EXISTS center_id TEXT REFERENCES centers(id);
CREATE INDEX IF NOT EXISTS idx_elderly_center ON elderly_users (center_id);

-- 담당자: 소속 센터. NULL = 전체를 보는 관리자
ALTER TABLE caregivers ADD COLUMN IF NOT EXISTS center_id TEXT REFERENCES centers(id);
