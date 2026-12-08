# CareGuardian Relay Worker (Cloudflare Workers + D1 + VPC Tunnel)

가정/기관 공유기(NAT) 뒤에 위치한 Jetson Orin Nano 메인 서버와 외부 CareGuardian 모바일 앱을 포트 개방 없이 연결하는 Cloudflare Worker 프록시입니다.

## 주요 역할
- `/api/v1/*` 요청을 **Workers VPC + Cloudflare Tunnel**을 통해 Jetson 로컬 FastAPI(`127.0.0.1:8000`)로 전달
- 공개 경로 요청에서 `X-Edge-Key`, `X-App-Key`, `Cookie` 헤더를 강제 제거해 세션 기반 인증만 허용
- Jetson 장애 시 최근 3일 이내 로그인 세션이 확인된 담당자에 한해 **사용자별 키(`feed:<token_hash>`)**로 캐시된 마지막 피드를 D1에서 반환

## 배포 방법

```bash
cp wrangler.toml.example wrangler.toml
# wrangler.toml 에 본인의 D1 database_id 및 VPC service_id 입력

npx wrangler d1 create careguardian
npx wrangler d1 execute careguardian --remote --file=./schema.sql

# 비밀 키는 wrangler secret 으로만 등록 (코드·toml 에 절대 기입 금지)
npx wrangler secret put EDGE_KEY
npx wrangler secret put APP_KEY

npx wrangler deploy
```
