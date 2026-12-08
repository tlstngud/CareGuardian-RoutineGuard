# 돌봄지킴이 (CareGuardian) — Android 앱

독거 어르신 돌봄 알림을 담당 요양보호사가 현장에서 확인하고 대응하는 Kotlin · Jetpack Compose(Material 3) 안드로이드 앱입니다.

## 주요 기능 및 현장 UX 설계

| # | 현장 피드백 | 구현 내용 |
|---|---|---|
| 1 | 119 오작동 방지 | 원터치 신고 제거. 전체화면 확인 + **끝까지 밀어서 신고(`SlideToConfirm`)** |
| 2 | 가독성 | 본문 12.5~15sp 기준, 설정에서 글자 크기 배율 조절 지원 |
| 3 | 전화 오발신 방지 | 성함·호실을 다시 확인하는 바텀시트를 거친 뒤 다이얼러 연결 |
| 4 | 중복 대응 방지 | 미처리 / 처리 중(담당자명) 표시 및 타인 담당 알림 인계 확인 대화상자 |
| 5 | 행동 유도형 요약 | 추상적 이상 점수 대신 한 문장 요약 최상단 노출, 7일 기상 패턴 기본 접힘 |
| 6 | 오프라인·신선도 | 상단에 마지막 동기화 시각 및 판정 신선도(`정상 / 약함 / 오프라인`) 상시 노출 |

## 환경 설정 및 빌드

공개 저장소에는 실제 서버 주소, OAuth 클라이언트 ID, 서명 키스토어가 포함되어 있지 않습니다.

1. 템플릿을 복사해 `local.properties`를 생성합니다:
   ```bash
   cp local.properties.example local.properties
   ```
2. `local.properties`에 아래 항목을 채웁니다:
   ```properties
   CAREGUARDIAN_API_BASE_URL=https://your-relay.example.workers.dev/api/v1
   CAREGUARDIAN_GOOGLE_WEB_CLIENT_ID=your-web-client-id.apps.googleusercontent.com
   ```
3. Google Cloud Console에 개발 환경 디버그 키스토어의 SHA-1을 Android OAuth 클라이언트로 등록합니다.
4. 빌드합니다 (`minSdk 24` / `targetSdk 36`, JDK 11+ / Android Studio JBR 21):
   ```bash
   ./gradlew :app:assembleDebug
   ```

> **참고**: `data/SeedData.kt`에 포함된 어르신 이름·주소·전화번호(`010-0000-XXXX`)는 모두 시연용 가상 데이터입니다.
