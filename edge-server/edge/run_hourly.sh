#!/bin/bash
# 매시간: 수거(3단계) → 판정(4단계) → 전송(5단계)
# cron 예) 0 * * * * /usr/bin/flock -n /tmp/routineguard-edge.lock <저장소>/edge/run_hourly.sh >> <저장소>/logs/edge.log 2>&1
set -u
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
# 젯슨처럼 numpy/scipy 가 별도 경로에 설치돼 있으면 .env 의 EDGE_ENV_SCRIPT 로 불러온다
# (그 스크립트가 cron 의 빈 환경에 없는 변수를 참조할 수 있어, 불러오는 동안만 엄격 모드를 끈다)
if [ -n "${EDGE_ENV_SCRIPT:-}" ] && [ -f "$EDGE_ENV_SCRIPT" ]; then set +u; . "$EDGE_ENV_SCRIPT"; set -u; fi
PY=${PYTHON:-python3}
echo "── $(date '+%F %T') ──"
$PY -m edge.pull_relay || echo "수거 실패 — 이미 받아 둔 데이터로 계속 진행"
$PY -m edge.judge
$PY -m edge.sync_to_server
# 체험용 가상 어르신 (DEMO_DIR 이 설정된 기기에서만)
$PY -m edge.demo_elders || echo "체험용 가상 어르신 갱신 실패"
