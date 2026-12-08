#!/usr/bin/env python3
"""[3단계] 중계 서버에 쌓인 워치 배치를 엣지로 내려받고 ingestion_log 에 기록한다.

- 멱등: 이미 받은 파일(같은 크기)은 건너뛴다. 매시간 돌려도 중복이 생기지 않는다.
- 비파괴: 중계 서버에서 지우지 않는다. 중계 서버는 약 3일 뒤 스스로 비우므로,
  엣지가 3일 넘게 멈추면 그 구간은 영구 손실된다 → 수거 중단 자체를 감시해야 한다.
- curl 을 쓰는 이유: 중계 서버가 인증 헤더 이름을 대소문자까지 구분해 'X-Relay-Key' 로만 받는다.
  파이썬 urllib 은 헤더 이름을 'X-relay-key' 로 바꿔 보내 403 을 맞는다.

실행: python3 -m edge.pull_relay   (cron 은 edge/run_hourly.sh)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import datetime as _dt

from edge.common import BATCH_DIR, KST, cfg, connect, iso, now_kst, participant_of

BASE = (cfg("RELAY_BASE_URL") or "").rstrip("/")
KEY = cfg("RELAY_KEY") or (Path(cfg("RELAY_KEY_FILE", "")).read_text().strip()
                           if cfg("RELAY_KEY_FILE") else "")
LOG = Path(cfg("PULL_LOG", str(BATCH_DIR.parent / "pull.log")))
WORKERS, TIMEOUT = 8, 30


def log(msg: str) -> None:
    line = f"[{now_kst():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def _curl(url: str, out: Path | None = None) -> bytes:
    cmd = ["curl", "-fsS", "-m", str(TIMEOUT), "--retry", "3", "--retry-delay", "2",
           "-H", f"X-Relay-Key: {KEY}"]
    if out:
        cmd += ["-o", str(out)]
    r = subprocess.run(cmd + [url], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"curl rc={r.returncode}: {r.stderr.decode(errors='replace')[:120]}")
    return r.stdout


def list_all() -> list[dict]:
    objs, cursor = [], None
    while True:
        url = BASE + "/batches" + ("?cursor=" + urllib.parse.quote(cursor, safe="") if cursor else "")
        d = json.loads(_curl(url))
        objs += d.get("objects", [])
        if d.get("truncated") and d.get("cursor"):
            cursor = d["cursor"]
        else:
            return objs


def fetch(o: dict) -> tuple[str, int]:
    key, size = o["key"], o.get("size", -1)
    lp = BATCH_DIR / key
    if lp.exists() and (size < 0 or lp.stat().st_size == size):
        return "skip", 0
    lp.parent.mkdir(parents=True, exist_ok=True)
    tmp = lp.with_name(lp.name + ".part")
    _curl(BASE + "/batches/" + urllib.parse.quote(key, safe="/"), out=tmp)
    n = tmp.stat().st_size
    tmp.replace(lp)
    return "new", n


def record_ingestion() -> int:
    """받아 둔 파일 중 ingestion_log 에 없는 것을 기록한다(최초 실행 시 기존 파일도 채운다)."""
    conn = connect()
    known = {r[0] for r in conn.execute("SELECT batch_key FROM ingestion_log")}
    rows = []
    for p in BATCH_DIR.rglob("*.jsonl"):
        key = str(p.relative_to(BATCH_DIR))
        if key in known:
            continue
        pid = participant_of(key)
        if pid is None:
            continue
        ts = _dt.datetime.fromtimestamp(p.stat().st_mtime, tz=KST)
        rows.append((pid, key, iso(ts)))
    conn.executemany(
        "INSERT OR IGNORE INTO ingestion_log (participant_id, batch_key, fetched_at) VALUES (?,?,?)", rows)
    conn.commit()
    conn.close()
    return len(rows)


def main() -> None:
    if not BASE or not KEY:
        log("설정 누락: .env 에 RELAY_BASE_URL 과 RELAY_KEY(또는 RELAY_KEY_FILE)를 지정하세요")
        sys.exit(2)
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        objs = list_all()
    except Exception as e:
        log(f"LIST FAILED: {e}")
        sys.exit(1)
    new = skip = err = nbytes = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch, o): o for o in objs}
        for fut in as_completed(futs):
            try:
                kind, n = fut.result()
                if kind == "new":
                    new, nbytes = new + 1, nbytes + n
                else:
                    skip += 1
            except Exception as e:
                err += 1
                if err <= 5:
                    log(f"ERR {futs[fut]['key']}: {e}")
    logged = record_ingestion()
    log(f"pull done: relay={len(objs)} new={new} skip={skip} err={err} "
        f"+{nbytes/1024:.1f}KB in {time.time()-t0:.1f}s (ingestion_log +{logged})")


if __name__ == "__main__":
    main()
