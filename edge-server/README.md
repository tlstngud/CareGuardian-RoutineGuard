# 돌봄지킴이 (RoutineGuard) — 엣지 · 메인 서버

```
워치 → 중계 서버(Cloudflare) → [ Jetson 엣지 ] → [ 메인 서버(PostgreSQL) ] → 담당자 앱
                                  edge/              main-server/
```

| 구간 | 하는 일 | 상태 |
|---|---|---|
| **엣지** `edge/` | 중계 서버에서 워치 배치 수거 → 분 단위 특징 → 개인 기준선 대비 판정 → 메인 서버 전송 | Jetson 에서 매시간 동작 |
| **메인 서버** `main-server/` | 판정 수신 · 어르신/담당자 관리 · 담당 지정 · 대응 결과 기록 · 앱 조회 API | Jetson 에서 검증(로컬), 공개 배포 전 |

## 폴더 구성

```
.
├── schema.sql            # 엣지 로컬 DB (SQLite) 4개 테이블
├── init_db.py            # 엣지 DB 확인용 (스크립트들이 없으면 알아서 만든다)
├── requirements.txt      # 엣지: numpy, scipy  (curl 필요)
├── .env.example          # 엣지 설정
├── edge/
│   ├── pull_relay.py     # 3단계: 중계 서버 → 로컬, ingestion_log 기록
│   ├── judge.py          # 4단계: 특징·기준선·판정 → daily_features / baseline_patterns / pending_alerts
│   ├── sync_to_server.py # 5단계: pending_alerts → 메인 서버 (outbox)
│   ├── features.py       # 분 단위 특징 (모델 학습 특징과 동일 — 원본 sisa-routineguard 에서 가져옴)
│   ├── common.py         # 설정·DB 연결
│   └── run_hourly.sh     # 3→4→5 단계 순서 실행 (cron)
└── main-server/
    ├── schema.sql        # PostgreSQL 스키마 (DB 첫 기동 때 자동 적용)
    ├── main.py           # FastAPI
    ├── Dockerfile
    ├── docker-compose.yml
    └── .env.example
```

## 메인 서버 실행

```bash
cd main-server
cp .env.example .env          # 값 채우기: openssl rand -hex 16  (영문·숫자만 — 접속 주소에 그대로 들어감)
docker compose up -d --build  # DB + API. 스키마는 첫 기동 때 자동 생성
curl http://127.0.0.1:8000/health
```

DB(5432)와 API(8000)는 기본적으로 **그 기기 안에서만** 열린다.

### 앱(휴대폰)에서 접속 — Cloudflare Tunnel + Workers VPC

젯슨은 공유기 뒤에 있어 폰이 직접 닿지 못한다. 포트를 열거나 도메인을 사지 않고,
젯슨이 **바깥으로 연결을 걸어 두는** 터널을 쓴다.

```
앱 ─HTTPS─▶ Cloudflare Worker (/api/v1/*) ─Workers VPC─▶ 터널 ─▶ 젯슨 127.0.0.1:8000
```

```bash
# .env 에 TUNNEL_TOKEN (Cloudflare 대시보드/API 에서 터널 생성 시 받는 값) 을 넣은 뒤
docker compose --profile tunnel up -d
```

- 터널 컨테이너는 `network_mode: host` 라서 터널 안의 `127.0.0.1:8000` 이 곧 API 다. 재부팅해도 자동으로 다시 붙는다.
- Worker 는 전달만 한다. 인증은 전부 이 서버가 한다(구글 로그인 세션). Worker 는 `X-Edge-Key`·`X-App-Key` 를
  지우고 넘기므로 **공개 경로로는 공용 키가 통하지 않는다** — 엣지 업로드는 젯슨 안에서 127.0.0.1 로만 한다.
- 젯슨이 응답하지 않을 때 Worker 는 최근 3일 안에 로그인이 확인된 담당자에게만 마지막 판정 목록을 돌려준다
  (판정 시각이 그대로라 앱에는 '오래된 정보'로 표시된다). 담당 지정·대응 기록은 503 이고 앱이 나중에 다시 보낸다.
- `/docs` 등 `/api/v1` 밖의 경로는 공개되지 않는다.

### API

| 호출 | 누가 | 인증 헤더 | 설명 |
|---|---|---|---|
| `POST /api/v1/alerts` | 엣지 | `X-Edge-Key` | 판정 업로드. 같은 `alert_key` 는 한 건으로 갱신 |
| `POST /api/v1/daily-features` | 엣지 | `X-Edge-Key` | 일 단위 요약·기준선·판정 가능 채널 |
| `POST /api/v1/activity` | 엣지 | `X-Edge-Key` | (기존) 걸음·위치 로그 |
| `POST /api/v1/elders` | 관리 | `X-Edge-Key` | 어르신 프로필·소속 센터 등록 (등록하면 '미등록' 표시가 사라짐) |
| `GET /api/v1/centers` | 앱 | — | 센터 목록 (회원가입 화면) |
| `POST /api/v1/auth/signup` | 앱 | — | 구글 ID 토큰 + 센터 + 이름 → 가입 후 세션. 이미 가입했으면 409 |
| `POST /api/v1/auth/google` | 앱 | — | 구글 ID 토큰 → 세션. 가입하지 않은 계정이면 404 |
| `GET /api/v1/auth/me` · `POST /api/v1/auth/logout` | 앱 | 세션 | 내 정보(소속 센터 포함) · 로그아웃 |
| `GET /api/v1/alerts?since=` | 앱 | 세션 / `X-App-Key` | 어르신·알림·이력·7일 기상 패턴 (앱 `Models.kt` 와 필드 동일). **내 센터 + 공통 어르신만** |
| `PATCH` 또는 `POST /api/v1/alerts/{id}/claim` | 앱 | 세션 / `X-App-Key` | 담당 지정. 다른 사람이 잡고 있으면 이어받고 이력에 남김 (안드로이드는 PATCH 불가라 POST) |
| `DELETE /api/v1/alerts/{id}/claim?caregiver_id=` | 앱 | `X-App-Key` | 담당 해제 (본인만) |
| `POST /api/v1/alerts/{id}/resolution` | 앱 | `X-App-Key` | 대응 결과 6종 기록 (`FALSE_ALARM` = 오탐) |
| `GET /health` | — | — | DB 연결 확인 |

엣지 키와 앱 키는 분리되어 있다. 앱 키가 노출돼도 판정을 위조할 수 없다.
처음 보는 참가자의 판정이 올라오면 어르신이 **미등록 상태로 자동 생성**된다 — 이름·주소 등은 관리자가 채운다.

### 센터와 회원가입

- 센터는 A~E 다섯 곳(`centers` 테이블). 요양보호사는 앱에서 **구글 계정으로 회원가입**하며 센터를 고른다.
- 담당자는 **자기 센터의 어르신 + 센터가 정해지지 않은 공통 어르신**(워치 실측 참가자)만 본다.
  다른 센터 어르신의 알림은 담당 지정·대응 기록도 404 로 막힌다.
- `.env` 의 `CAREGIVERS` 로 미리 등록한 사람 중 센터를 비운 사람은 전체를 보는 관리자다.
- 가입을 닫으려면 `SIGNUP_OPEN=0`. 특정 사람을 막으려면 DB 에서 `caregivers.active = false`.

## 엣지(Jetson) 실행

```bash
cp .env.example .env                  # 중계 서버 키, 메인 서버 주소·EDGE_KEY 등
pip install -r requirements.txt       # 젯슨은 EDGE_ENV_SCRIPT 로 기존 환경을 불러와도 된다
edge/run_hourly.sh                    # 한 번 돌려 확인

# cron (매시 정각)
0 * * * * /usr/bin/flock -n /tmp/routineguard-edge.lock <저장소>/edge/run_hourly.sh >> <저장소>/logs/edge.log 2>&1
```

- 중계 서버는 약 3일 뒤 스스로 비운다. 엣지가 3일 넘게 멈추면 그 구간은 **영구 손실**된다.
- 수거기는 `curl` 을 쓴다. 중계 서버가 `X-Relay-Key` 헤더 이름을 대소문자까지 구분해서, 파이썬 `urllib` 으로 보내면 403 이 난다.

### 판정 규칙

| 채널 | 판단 | 필요한 기록 |
|---|---|---|
| 기상 | '쉬던 상태 → 움직임' 전환이 워치에 찍힌 시각(04~12시)을 평소와 비교 | 전환이 관측된 날 5일 이상 |
| 활동량 | 오늘 기록이 있는 시간대의 활동을 **과거 같은 시간대**와 비교 | 5일 이상 |
| 안정심박 | 거의 움직이지 않는 분들의 심박을 과거 같은 시간대와 비교 (강건 z ≥ 1.25) | 5일 이상 |
| 미착용 | 낮(07~22시) 중 **지금까지 지나간 시간**의 미착용 | 없음 |
| 수신 중단 | 24시간 넘게 데이터가 없으면 옛 판정 대신 수신 중단을 알림 | 없음 |

기록이 부족한 채널은 판정하지 않는다(가짜 판정 대신 비워 둔다). 알림 키는 `<참가자>.<유형>.<YYYYMMDD>` 로,
매시간 판정이 돌아도 같은 날 같은 유형은 한 건으로 갱신된다.
'미기상'은 오늘 평소 기상 시각 + 허용폭이 지난 뒤에만 알린다.

### 체험용 가상 어르신 (`edge/demo_elders.py`)

센터마다 3명(총 15명). 공개 연구 데이터셋 Stanford COVID-19 Wearables(Fitbit)의 **실제 분 단위 심박·걸음 기록**을
워치와 같은 배열로 바꿔 **실측 참가자와 같은 판정 함수**로 매시간 판정한다. 알림은 지어내지 않고 이름·주소만 가상이다.

- 데이터셋의 30일 구간을 '어제까지 29일 + 오늘'로 옮겨 붙이고, 구간이 날마다 하루씩 밀린다 → 매일 다른 날이 '오늘'이 되고,
  어제의 '오늘'이 오늘의 '어제'가 되어 기록이 이어진다. 오늘은 지금 시각까지만 쓴다.
- 준비(한 번, 데이터셋이 있는 PC): `python3 -m edge.demo_prepare <데이터셋 폴더> <출력 폴더>` → 사람별 `.npz`(15명 약 2MB)를
  젯슨에 복사하고 `.env` 에 `DEMO_DIR` 을 적는다. `run_hourly.sh` 가 매시간 갱신한다. `DEMO_DIR` 이 없으면 아무것도 하지 않는다.
- 사람 고르기: 데이터셋 79명을 30일×3시각 모의 판정해, 센터마다 알림이 드문 분·보통·잦은 분을 한 명씩 배치했다.

## 남은 일

- **앱 전환 마무리**: 회원가입 앱(CareGuardian `feat/centers-signup`)이 터널 경로로 이 서버를 본다.
  배포가 끝나면 엣지의 과도기 `CF_FEED_URL` 업로드를 끈다.
- **담당 어르신 배정**: 센터 단위까지만 나뉜다. 센터 안에서 담당자별 배정은 아직 없다.
- **위치 정보**: `/activity` 는 위경도를 중앙 서버에 저장한다. "종단 행동 기록은 엣지에만 둔다"는 설계와 충돌하므로 쓰기 전에 정해야 한다.
- **걸음수**: 워치가 걸음수를 보내지 않아 `step_count` 는 비어 있다.

## 담당

| 구간 | 담당자 |
|---|---|
| 중계 서버 (Cloudflare Workers) | 백승엽 |
| AI 이상탐지 모델 · Jetson 통합 | 신수형 |
| 메인 서버 (PostgreSQL/FastAPI) | 김미현 |
