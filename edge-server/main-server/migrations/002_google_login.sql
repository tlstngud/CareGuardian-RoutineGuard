-- 구글 로그인 (요양보호사별 인증)
-- 이미 만들어진 DB 에 적용:  docker exec -i routineguard-db psql -U routineguard -d routineguard_db < migrations/002_google_login.sql
-- 새로 만드는 DB 는 schema.sql 에 같은 내용이 들어 있다.

ALTER TABLE caregivers ADD COLUMN IF NOT EXISTS email      TEXT;
ALTER TABLE caregivers ADD COLUMN IF NOT EXISTS google_sub TEXT;
ALTER TABLE caregivers ADD COLUMN IF NOT EXISTS active     BOOLEAN NOT NULL DEFAULT TRUE;
CREATE UNIQUE INDEX IF NOT EXISTS idx_caregivers_email ON caregivers (lower(email));
CREATE UNIQUE INDEX IF NOT EXISTS idx_caregivers_google_sub ON caregivers (google_sub);

-- 로그인 세션: 토큰 원문은 저장하지 않고 해시만 둔다 (DB 가 유출돼도 세션을 가로챌 수 없게)
CREATE TABLE IF NOT EXISTS sessions (
    token_hash    TEXT PRIMARY KEY,                 -- sha256(토큰)
    caregiver_id  INTEGER NOT NULL REFERENCES caregivers(id) ON DELETE CASCADE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at    TIMESTAMPTZ NOT NULL,
    last_used_at  TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_sessions_caregiver ON sessions (caregiver_id);
