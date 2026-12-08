-- 젯슨이 올린 판정 스냅샷 (feed_id 기준 덮어쓰기 = 멱등)
CREATE TABLE IF NOT EXISTS feeds (
  feed_id      TEXT PRIMARY KEY,
  elder_id     TEXT NOT NULL,
  generated_at INTEGER NOT NULL,
  received_at  INTEGER NOT NULL,
  payload      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feeds_recent ON feeds(generated_at DESC);

-- 앱이 회신한 대응 결과 (오탐률 집계용)
CREATE TABLE IF NOT EXISTS resolutions (
  alert_id    TEXT PRIMARY KEY,
  elder_id    TEXT,
  outcome     TEXT NOT NULL,
  note        TEXT,
  worker_name TEXT,
  resolved_at INTEGER NOT NULL
);

-- 젯슨 전달(/api/v1) 대비책: 젯슨이 꺼졌을 때만 쓰인다
-- 최근에 젯슨이 인정한 로그인 세션 (토큰 원문이 아니라 해시만)
CREATE TABLE IF NOT EXISTS api_tokens (
  token_hash TEXT PRIMARY KEY,
  expires_at INTEGER NOT NULL
);
-- 마지막으로 받은 판정 목록
CREATE TABLE IF NOT EXISTS api_cache (
  key       TEXT PRIMARY KEY,
  body      TEXT NOT NULL,
  body_hash TEXT NOT NULL,
  saved_at  INTEGER NOT NULL
);
