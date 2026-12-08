package com.example.careguardian.ui

import android.app.Application
import android.content.Context
import androidx.credentials.CredentialManager
import androidx.credentials.CustomCredential
import androidx.credentials.GetCredentialRequest
import androidx.credentials.exceptions.GetCredentialCancellationException
import androidx.credentials.exceptions.GetCredentialException
import androidx.credentials.exceptions.NoCredentialException
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.careguardian.data.AppSettings
import com.example.careguardian.data.AuthExpiredException
import com.example.careguardian.data.AuthStore
import com.example.careguardian.data.AutoSyncInterval
import com.example.careguardian.data.CareRepository
import com.example.careguardian.data.Center
import com.example.careguardian.data.RelayClient
import com.example.careguardian.data.RelayConfig
import com.example.careguardian.data.ServerException
import com.example.careguardian.data.Session
import com.example.careguardian.data.EmergencyConfirmMode
import com.example.careguardian.data.SettingsStore
import com.example.careguardian.data.VisitOutcome
import com.example.careguardian.ui.theme.TextScale
import com.google.android.libraries.identity.googleid.GetSignInWithGoogleOption
import com.google.android.libraries.identity.googleid.GoogleIdTokenCredential
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

/** 로그인 전 화면: 로그인 / 회원가입. */
enum class AuthMode { LOGIN, SIGNUP }

/** 로그인 화면 상태. */
sealed interface AuthState {
    data object Checking : AuthState                    // 저장된 세션 확인 중
    data class SignedOut(
        val error: String? = null,
        val busy: Boolean = false,
        val mode: AuthMode = AuthMode.LOGIN,
    ) : AuthState
    data class SignedIn(val session: Session) : AuthState
}

/** 서버에서 센터 목록을 못 받았을 때 쓰는 기본값 (가입 요청은 서버가 다시 검증한다). */
private val DEFAULT_CENTERS = listOf("A", "B", "C", "D", "E").map { Center(it, "${it}센터") }

class CareViewModel(app: Application) : AndroidViewModel(app) {

    private val settingsStore = SettingsStore(app)
    private val authStore = AuthStore(app)

    private val _auth = MutableStateFlow<AuthState>(AuthState.Checking)
    val auth: StateFlow<AuthState> = _auth.asStateFlow()

    private val _centers = MutableStateFlow(DEFAULT_CENTERS)
    val centers: StateFlow<List<Center>> = _centers.asStateFlow()

    val data: StateFlow<com.example.careguardian.data.CareData> = CareRepository.data

    val settings: StateFlow<AppSettings> = settingsStore.settings
        .stateIn(viewModelScope, SharingStarted.Eagerly, AppSettings())

    /**
     * "7분 전" 같은 상대 시각이 화면에 머무는 동안에도 갱신되도록 하는 시계.
     * 20초마다 현재 시각을 흘려보낸다.
     */
    val now: StateFlow<Long> = flow {
        while (true) {
            emit(System.currentTimeMillis())
            delay(20_000L)
        }
    }.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), System.currentTimeMillis())

    init {
        viewModelScope.launch {
            // 저장된 세션이 있으면 그대로 들어가고, 없으면 로그인 화면을 띄운다.
            val saved = authStore.session.first()
            if (saved != null) signIn(saved) else _auth.value = AuthState.SignedOut()
        }
        viewModelScope.launch {
            // autoSync 만 구독한다. AppSettings 전체를 구독하면 글꼴 크기 같은
            // 무관한 설정을 바꿔도 collectLatest 가 블록을 취소해 타이머가 초기화된다.
            settings
                .map { it.autoSync }
                .distinctUntilChanged()
                .collectLatest { interval ->
                    if (interval == AutoSyncInterval.MANUAL) return@collectLatest
                    while (true) {
                        delay(interval.millis)
                        sync()
                    }
                }
        }
    }

    // ── 동기화 ────────────────────────────────────────────────────────

    /** 진행 중인 동기화. 중복 요청이 서로의 상태를 덮어쓰는 것을 막는다. */
    private var syncJob: Job? = null

    fun sync() {
        if (_auth.value !is AuthState.SignedIn) return
        if (syncJob?.isActive == true) return
        syncJob = viewModelScope.launch {
            CareRepository.refreshFromRelay().onFailure(::handleAuthFailure)
        }
    }

    // ── 로그인 · 회원가입 ────────────────────────────────────────────

    fun showSignup() {
        _auth.value = AuthState.SignedOut(mode = AuthMode.SIGNUP)
        viewModelScope.launch {
            RelayClient.fetchCenters().onSuccess { if (it.isNotEmpty()) _centers.value = it }
        }
    }

    fun showLogin() {
        _auth.value = AuthState.SignedOut(mode = AuthMode.LOGIN)
    }

    /** 가입한 구글 계정으로 로그인한다. 가입하지 않은 계정이면 회원가입 화면으로 보낸다. */
    fun loginWithGoogle(context: Context) = withGoogle(context, AuthMode.LOGIN) { idToken ->
        RelayClient.loginWithGoogle(idToken).onFailure { e ->
            if (e is ServerException && e.code == 404) {
                showSignup()
                _auth.value = AuthState.SignedOut(
                    "가입되지 않은 계정이에요. 소속 센터를 골라 회원가입해 주세요", mode = AuthMode.SIGNUP)
            }
        }
    }

    /** 센터를 골라 구글 계정으로 가입한다. 가입하면 바로 로그인된다. */
    fun signupWithGoogle(context: Context, centerId: String, name: String) =
        withGoogle(context, AuthMode.SIGNUP) { idToken ->
            RelayClient.signupWithGoogle(idToken, centerId, name.trim()).onFailure { e ->
                if (e is ServerException && e.code == 409) {
                    _auth.value = AuthState.SignedOut("이미 가입된 계정이에요. 로그인해 주세요", mode = AuthMode.LOGIN)
                }
            }
        }

    /**
     * 구글 계정 선택 창을 띄우고, 받은 ID 토큰으로 [request](로그인 또는 가입)를 서버에 보낸다.
     * 성공하면 세션을 저장하고 들어간다. context 는 Activity 여야 한다(창을 그 위에 띄운다).
     * request 가 실패하면서 화면을 이미 바꿨으면(가입 화면으로 보내기 등) 그 상태를 유지한다.
     */
    private fun withGoogle(context: Context, mode: AuthMode, request: suspend (String) -> Result<Session>) {
        if ((_auth.value as? AuthState.SignedOut)?.busy == true) return
        _auth.value = AuthState.SignedOut(busy = true, mode = mode)
        fun fail(message: String?) {
            _auth.value = AuthState.SignedOut(message, mode = mode)
        }
        viewModelScope.launch {
            val googleRequest = GetCredentialRequest.Builder()
                .addCredentialOption(GetSignInWithGoogleOption.Builder(RelayConfig.GOOGLE_WEB_CLIENT_ID).build())
                .build()
            val idToken = try {
                val cred = CredentialManager.create(context).getCredential(context, googleRequest).credential
                if (cred is CustomCredential && cred.type == GoogleIdTokenCredential.TYPE_GOOGLE_ID_TOKEN_CREDENTIAL) {
                    GoogleIdTokenCredential.createFrom(cred.data).idToken
                } else {
                    fail("구글 계정 정보를 받지 못했어요"); return@launch
                }
            } catch (e: GetCredentialCancellationException) {
                fail(null); return@launch                      // 사용자가 창을 닫음 — 오류 아님
            } catch (e: NoCredentialException) {
                fail("이 기기에 구글 계정이 없어요. 설정에서 계정을 추가해 주세요"); return@launch
            } catch (e: GetCredentialException) {
                fail("구글 로그인에 실패했어요: ${e.message ?: e.type}"); return@launch
            }
            request(idToken)
                .onSuccess { session ->
                    authStore.save(session)
                    signIn(session)
                }
                .onFailure { e ->
                    // 위 request 가 화면을 바꾸지 않았으면 서버가 준 이유를 그대로 보여준다
                    val now = _auth.value
                    if (now is AuthState.SignedOut && now.busy) fail(e.message ?: "서버에 연결할 수 없어요")
                }
        }
    }

    fun logout() {
        val current = (_auth.value as? AuthState.SignedIn)?.session
        viewModelScope.launch {
            current?.let { RelayClient.logout(it.token) }       // 실패해도 이 기기에서는 로그아웃한다
            authStore.clear()
            CareRepository.setSession(null)
            _auth.value = AuthState.SignedOut()
        }
    }

    private fun signIn(session: Session) {
        CareRepository.setSession(session)
        _auth.value = AuthState.SignedIn(session)
        sync()
    }

    /** 서버가 세션을 거절하면(만료·명단 제외) 로그인 화면으로 돌아간다. */
    private fun handleAuthFailure(e: Throwable) {
        if (e !is AuthExpiredException) return
        viewModelScope.launch {
            authStore.clear()
            CareRepository.setSession(null)
            _auth.value = AuthState.SignedOut("다시 로그인해 주세요 (${e.message})")
        }
    }

    // ── 대응 ─────────────────────────────────────────────────────────

    /** 담당 지정·해제는 화면에 먼저 반영하고 서버로 보낸다(다른 담당자 폰에도 보이게). */
    fun claim(alertId: String) {
        CareRepository.claim(alertId)
        viewModelScope.launch { CareRepository.syncClaim(alertId, claim = true).onFailure(::handleAuthFailure) }
    }

    fun releaseClaim(alertId: String) {
        CareRepository.releaseClaim(alertId)
        viewModelScope.launch { CareRepository.syncClaim(alertId, claim = false).onFailure(::handleAuthFailure) }
    }

    fun resolve(alertId: String, outcome: VisitOutcome, note: String) {
        CareRepository.resolve(alertId, outcome, note)
        viewModelScope.launch { CareRepository.syncResolution(alertId, outcome, note) }
    }

    fun recordVisit(elderId: String, outcome: VisitOutcome, note: String) =
        CareRepository.recordVisit(elderId, outcome, note)

    fun recordCall(elderId: String) = CareRepository.recordCall(elderId)
    fun recordGuardianCall(elderId: String, guardianName: String) =
        CareRepository.recordGuardianCall(elderId, guardianName)

    /** 119 신고는 알림을 자동으로 내가 맡은 것으로 표시하므로, 그 담당 지정도 서버로 보낸다. */
    fun recordEmergencyReport(elderId: String) {
        val alertId = CareRepository.data.value.openAlertFor(elderId)?.id
        CareRepository.recordEmergencyReport(elderId)
        if (alertId != null) {
            viewModelScope.launch { CareRepository.syncClaim(alertId, claim = true).onFailure(::handleAuthFailure) }
        }
    }

    fun markRead(alertId: String) = CareRepository.markRead(alertId)
    fun markAllRead() = CareRepository.markAllRead()

    // ── 설정 ─────────────────────────────────────────────────────────

    fun setTextScale(value: TextScale) = viewModelScope.launch { settingsStore.setTextScale(value) }
    fun setEmergencyMode(value: EmergencyConfirmMode) =
        viewModelScope.launch { settingsStore.setEmergencyMode(value) }
    fun setConfirmBeforeCall(value: Boolean) =
        viewModelScope.launch { settingsStore.setConfirmBeforeCall(value) }
    fun setNotifyDanger(value: Boolean) =
        viewModelScope.launch { settingsStore.setNotifyDanger(value) }
    fun setNotifyWarn(value: Boolean) = viewModelScope.launch { settingsStore.setNotifyWarn(value) }
    fun setQuietEnabled(value: Boolean) =
        viewModelScope.launch { settingsStore.setQuietEnabled(value) }
    fun setQuietHours(start: Int, end: Int) =
        viewModelScope.launch { settingsStore.setQuietHours(start, end) }
    fun setAutoSync(value: AutoSyncInterval) =
        viewModelScope.launch { settingsStore.setAutoSync(value) }
}
