# 돌봄지킴이 (CareGuardian / SISA-RoutineGuard)

**스마트워치와 엣지 컴퓨팅을 활용한 개인 맞춤형 독거노인 이상 징후 탐지 시스템 및 경량 단일 모델**

> **2026 한국정보기술학회(KIIT) 추계 종합학술대회 대학생 논문경진대회 우수논문상 금상 수상** (제26-419호)  
> 강원대학교 컴퓨터공학과 · 팀 **Artifex** (김미현 · 백승엽 · 신수형 / 지도교수 최상일)

---

## 1. 프로젝트 개요

방문요양 서비스에서는 요양보호사가 방문하지 않는 시간 동안 나타나는 완만한 건강 악화(활동량 저하, 보행 질 저하, 안정심박 상승)를 포착하기 어렵습니다. 기존의 낙상 감지나 응급 호출 서비스는 **사건 발생 이후의 사후 대응**에 초점이 맞춰져 있습니다.

**돌봄지킴이(CareGuardian / SISA-RoutineGuard)**는 스마트워치 센서 데이터를 **어르신 본인의 최근 30일 동일 시간대 기록**과 매시간 비교해 완만한 이상 징후를 조기에 탐지하고, 요양보호사 모바일 앱에 한 문장 행동 유도 알림으로 전달하는 **프라이버시 보존형 엣지 돌봄 모니터링 시스템**입니다.

![System Architecture](docs/assets/system_architecture.png)

---

## 2. 저장소 구성 (Repository Structure)

본 공개 저장소는 API 키·비밀번호·서명 키스토어·실제 엔드포인트 등 모든 인증정보를 제거하고, 실행에 필요한 설정을 `.example` 템플릿으로 분리하여 구성했습니다.

```text
CareGuardian-RoutineGuard/
├── model/                  # SISA-RoutineGuard AI 모델 (9.86M 순수 SISA 단일 모델 & 4계층 모델)
│   ├── src/models/         # CompactRoutineGuard, HourSISAEncoder, HistorySISAReader, baselines
│   ├── configs/            # 데이터·학습·추론 설정 YAML
│   ├── scripts/            # 학습, 젯슨 벤치마크, 집계 스크립트
│   ├── tests/              # 단위·통합 테스트
│   └── personal_finetune_multi.py  # 통합 단일 모델 학습 (조기 저하 + 절대적 악화 + 건강한 변화)
├── backbone-benchmarks/    # 장기 이력 확장성 검증 (4대 능력 축 + 3개월~5년 외삽 비교)
├── edge-server/            # Jetson Orin Nano 엣지 파이프라인 + Docker 메인 서버
│   ├── edge/               # 매시 정각 수거(pull_relay) → 특징(features) → 판정(judge) → 전송(sync)
│   └── main-server/        # FastAPI + PostgreSQL 16 (8테이블) + Cloudflare Tunnel Docker Compose
├── relay-worker/           # Cloudflare Workers + D1 + Workers VPC 중계 프록시
├── android-app/            # 요양보호사 대응용 Android 앱 (Kotlin · Jetpack Compose Material 3)
└── docs/assets/            # 시스템 구성도, 모델 개요도, 장기 외삽 그래프
```

- **SISA 어텐션 코어 및 Triton 커널**: 별도 공개 저장소 [`tlstngud/sisa`](https://github.com/tlstngud/sisa) 에서 제공합니다.

---

## 3. 핵심 아키텍처 및 연구 성과

### A. 9.86M 순수 SISA 단일 모델 (`SISA-RoutineGuard`)

![SISA-RoutineGuard Overview](docs/assets/sisa_routineguard_overview.png)

- **구조**: 분 어댑터(`0.13M`) + 시간대 인코더 SISA×4(`3.50M`, `L=61`) + 이력 판독기 SISA×7(`6.13M`, `L=94`: 최근 30일 90슬롯 + 오늘 3슬롯 + READ) + 출력 헤드(`0.10M`) = **총 `9,863,946` 파라미터 (`9.86M`)**
- **통합 학습**: 이력이 라벨과 조건부 독립이면 모델이 이력을 무시한다는 분석에 따라, **조기 저하**와 **절대적 악화**는 이상(`y=1`)으로, **건강한 변화**(일시 저하 후 회복 등)는 정상(`y=0`)으로 단일 이상 점수에서 통합 학습
- **배포 경로**: 이력 90슬롯 임베딩을 캐싱하고 매시간 오늘 3슬롯만 인코딩 → CUDA 그래프 캡처로 **1건 `1.00 ms`**, 64건 배치 **초당 `18,300`건** 처리

### B. 주요 정량 검증 결과

#### 1) 10M 통합 단일 모델 비교 (5시드 평균 ± 표준편차, 출력층 fp32)

| 평가 과제 | 지표 | Transformer (`9.89M`) | Mamba-2 (`10.01M`) | **SISA-RoutineGuard (`9.86M`)** |
|---|---|---:|---:|---:|
| **조기 저하 (합성)** | AUROC / 오탐률(↓) | `1.000` / `0.240 ± .088` | `1.000` / `0.206 ± .033` | **`1.000` / `0.189 ± .078`** |
| **조기 저하 (실제 워치)** | AUROC / 오탐률(↓) | `1.000` / `0.149 ± .073` | `1.000` / `0.160 ± .097` | **`1.000` / `0.086 ± .040`** |
| **절대적 악화 (합성)** | AUROC / 오탐률(↓) | `1.000` / `0.094 ± .038` | `1.000` / `0.238 ± .159` | **`1.000` / `0.091 ± .051`** |
| **배포 속도 (RTX 4090, CUDA Graph)** | 1건 지연 / 64건 처리량 | `1.10 ms` / `17.2k/s` | `1.12 ms` / `6.9k/s` | **`1.00 ms` / `18.3k/s`** |

- **개인 이력 사용 검증**: 조기 저하 평가에서 타인 이력 치환 시 AUROC `1.000 → 0.710` ($\Delta = +0.290$), 영벡터 치환 시 `0.473`(실제 워치 `0.431`)으로 하락하여 개인 이력 근거 판정을 확인

#### 2) 시스템 및 엣지 실증 결과 (KIIT 2026 추계 우수논문상 금상)
- **개인화 미세 이탈 식별**: 활동량 약 14% 감소(`s=0.2`) 시 AUROC **`0.573 → 0.905`** (`s=0.3`: `0.978`, `s≥0.5`: `1.000`)
- **보행 질 4종 특징(16-D) 절제**: 활동 총량 유지·보행 질 저하 시나리오에서 AUROC **`0.500 → 0.932`**
- **안정심박 외부 실감염 검증 (Mishra 공개 데이터)**: 강건 `z ≥ 1.25` 채택 시 감염 **26건 중 25건(96%)**을 증상 발현 **중앙값 7일 전** 조기 포착, 1인당 월평균 `4.6건` 알림 *(2일 연속 규칙은 민감도 `77% → 46%` 급감으로 배제)*
- **Jetson Orin Nano 단일 기기**: 1시간 증분 갱신 **`174 ms`** (하루 재계산 `4.1초` 대비 23.5배), 1시간 연속 부하(813회) 최고 온도 `66.5℃`·`17W`·메모리 `1.8GB` 무스로틀 완주 (추론 연산 기준 매시간 1만 명+ 처리 가능)

#### 3) 장기 이력(최대 5년) 백본 확장성 검증 (3시드)

![Backbone Extrapolation](docs/assets/backbone_extrapolation.png)

- 4대 능력 축 외삽 최저 축: **SISA `0.978`** vs Transformer `0.509` (복합형 붕괴), Mamba-2 `0.580` (회상형 붕괴)
- 5년(1,825일) 카운트 외삽: **SISA `0.814`** vs Mamba-2 `0.661`, Transformer `0.517`

---

## 4. 빠른 시작 (Quick Start)

> **보안 안내**: 모든 비밀 키와 환경 설정은 `.env.example`, `local.properties.example`, `wrangler.toml.example` 템플릿으로 제공됩니다. 실제 키는 로컬 환경 파일에만 작성하며 Git에 커밋하지 않습니다.

### 1) AI 모델 (`model/`)
```bash
# SISA 어텐션 코어 설치 (https://github.com/tlstngud/sisa)
git clone https://github.com/tlstngud/sisa.git
pip install -e ./sisa

# RoutineGuard 패키지 및 테스트
cd model
pip install -e ".[dev]"
pytest tests/
```

### 2) 엣지 파이프라인 & 메인 서버 (`edge-server/`)
```bash
# 메인 서버 (PostgreSQL 16 + FastAPI)
cd edge-server/main-server
cp .env.example .env    # POSTGRES_PASSWORD, EDGE_KEY, APP_KEY 등 입력
docker compose up -d --build
curl http://127.0.0.1:8000/health

# 엣지 매시간 수거·판정 파이프라인
cd ..
cp .env.example .env    # RELAY_BASE_URL, RELAY_KEY, EDGE_KEY 등 입력
pip install -r requirements.txt
bash edge/run_hourly.sh
```

### 3) Cloudflare 중계 Worker (`relay-worker/`)
```bash
cd relay-worker
cp wrangler.toml.example wrangler.toml   # D1 database_id, VPC service_id 기입
npx wrangler d1 execute careguardian --remote --file=./schema.sql
npx wrangler secret put EDGE_KEY
npx wrangler secret put APP_KEY
npx wrangler deploy
```

### 4) 요양보호사 Android 앱 (`android-app/`)
```bash
cd android-app
cp local.properties.example local.properties
# local.properties 에 CAREGUARDIAN_API_BASE_URL 및 CAREGUARDIAN_GOOGLE_WEB_CLIENT_ID 입력
./gradlew :app:assembleDebug
```

---

## 5. 관련 논문 및 팀 정보

1. **시스템 논문 (우수논문상 금상)**: 신수형, 김미현, 백승엽, 최상일, *"돌봄지킴이: 스마트워치와 엣지 컴퓨팅을 활용한 개인 맞춤형 노인 이상 징후 탐지 시스템"*, 2026 한국정보기술학회 추계 종합학술대회 논문집, 2026.11.
2. **모델 논문 (저널 투고본)**: 신수형, 최상일, *"SISA-RoutineGuard: 개인 활동 이력 비교를 통한 독거노인 일상생활 이상 탐지 경량 단일 모델"*, 2026.
3. **기반 백본 논문**: S. Shin and Y. Yang, *"Forget Attention: Importance-Aware Attention Is All You Need"*, arXiv:2606.02332v3, 2026 ([`tlstngud/sisa`](https://github.com/tlstngud/sisa)).

| 이름 | 역할 |
|---|---|
| **김미현** (팀장) | 프로젝트 통합 관리, 메인 서버 DB/API 설계, UI/UX 디자인 |
| **백승엽** | Wear OS 스마트워치 센서 수집 앱, Cloudflare 수집 중계 서버 구현 |
| **신수형** | SISA-RoutineGuard AI 모델 설계·10M 경량화·검증, Jetson 엣지 통합, CareGuardian 앱 연동 |
| **최상일 교수** | 지도교수 및 교신저자 (강원대학교 컴퓨터공학과) |
