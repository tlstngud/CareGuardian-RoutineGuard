"""엣지 스크립트 공통 설정·DB 연결.

설정은 저장소 최상위 .env 에서 읽는다(외부 패키지 없이). .env.example 참고.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KST = _dt.timezone(_dt.timedelta(hours=9))


def load_env(path: Path = ROOT / ".env") -> None:
    """KEY=VALUE 줄을 읽어 환경변수로 넣는다. 이미 설정된 값은 덮어쓰지 않는다.
    윈도우 메모장이 붙이는 BOM 이 있어도 첫 키가 깨지지 않도록 utf-8-sig 로 읽는다."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if v[:1] in ('"', "'"):
            v = v[1:].split(v[0], 1)[0]            # 따옴표로 감싼 값은 그 안만
        else:
            v = re.split(r"\s+#", v, 1)[0].strip()  # 값 뒤의 '  # 설명' 은 주석
        os.environ.setdefault(k.strip(), v)


load_env()


def cfg(key: str, default: str | None = None) -> str | None:
    v = os.environ.get(key)
    return v if v not in (None, "") else default


def _csv(key: str) -> list[str]:
    return [x.strip() for x in (cfg(key, "") or "").split(",") if x.strip()]


DATA_DIR = Path(cfg("DATA_DIR", "/mnt/nvme/data/relay_data"))     # 중계 서버 배치를 받아 두는 곳
BATCH_DIR = DATA_DIR / "batches"
EDGE_DB = Path(cfg("EDGE_DB", str(ROOT / "jetson_edge.db")))
CACHE_DIR = Path(cfg("FEATURE_CACHE", str(ROOT / "cache")))        # 참가자별 분 단위 특징(.npz)

# 판정에서 제외할 참가자 (테스트 기기 등)
SKIP_PARTICIPANTS = set(_csv("SKIP_PARTICIPANTS"))
# 같은 사람이 기기를 바꿨을 때 하나로 합친다.  예) galaxy-watch-4=participant-0001
PARTICIPANT_ALIAS = dict(x.split("=", 1) for x in _csv("PARTICIPANT_ALIAS") if "=" in x)


def participant_of(batch_key: str) -> str | None:
    """중계 서버 객체 키 'incoming/YYYY/MM/DD/<참가자>/<기기>/<파일>' 에서 참가자를 꺼낸다."""
    parts = batch_key.split("incoming/", 1)[-1].split("/")
    if len(parts) < 5:
        return None
    pid = PARTICIPANT_ALIAS.get(parts[3], parts[3])
    return None if pid in SKIP_PARTICIPANTS else pid


def date_of(batch_key: str) -> _dt.date | None:
    parts = batch_key.split("incoming/", 1)[-1].split("/")
    try:
        return _dt.date(int(parts[0]), int(parts[1]), int(parts[2]))
    except (ValueError, IndexError):
        return None


def connect() -> sqlite3.Connection:
    """엣지 DB 연결. 테이블이 없으면 schema.sql 로 만든다(init_db.py 와 같은 스키마)."""
    EDGE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(EDGE_DB, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")      # 수거·판정·전송이 겹쳐도 읽기가 막히지 않게
    conn.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
    return conn


def now_kst() -> _dt.datetime:
    return _dt.datetime.now(KST)


def iso(dt: _dt.datetime) -> str:
    return dt.isoformat(timespec="seconds")
