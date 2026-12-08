package com.example.careguardian.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import com.example.careguardian.R
import com.example.careguardian.data.Alert
import com.example.careguardian.data.AppSettings
import com.example.careguardian.data.CareData
import com.example.careguardian.data.CareTime
import com.example.careguardian.data.Elder
import com.example.careguardian.data.SeedData
import com.example.careguardian.data.Severity
import com.example.careguardian.data.VisitOutcome
import com.example.careguardian.ui.Dialer
import com.example.careguardian.ui.components.AlertHeadlineBox
import com.example.careguardian.ui.components.Avatar
import com.example.careguardian.ui.components.CareButton
import com.example.careguardian.ui.components.CareIcon
import com.example.careguardian.ui.components.CarePanel
import com.example.careguardian.ui.components.LogTimeline
import com.example.careguardian.ui.components.RhythmChart
import com.example.careguardian.ui.components.SeverityBadge
import com.example.careguardian.ui.components.careClickable
import com.example.careguardian.ui.components.dashedBorder
import com.example.careguardian.ui.components.paletteFor
import com.example.careguardian.ui.theme.CareTheme
import kotlinx.coroutines.launch

/**
 * 2 · 어르신 상세 · 대응
 *
 * 화면 순서가 곧 우선순위다 (피드백 5번):
 *   프로필 → 내가 처리 중 표시 → 무슨 일이 일어났는지 한 문장 → (접힌) 그래프 → 로그
 * 하단 액션바는 스크롤과 무관하게 항상 고정된다.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DetailScreen(
    data: CareData,
    elderId: String,
    now: Long,
    settings: AppSettings,
    onBack: () -> Unit,
    onEmergency: (String) -> Unit,
    onClaim: (String) -> Unit,
    onReleaseClaim: (String) -> Unit,
    onResolve: (String, VisitOutcome, String) -> Unit,
    onRecordVisit: (String, VisitOutcome, String) -> Unit,
    onRecordCall: (String) -> Unit,
    onRecordGuardianCall: (String, String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val elder = data.elder(elderId) ?: return
    val alert = data.openAlertFor(elderId)
    val logs = data.logs[elderId].orEmpty()
    val severity = alert?.severity ?: Severity.SAFE
    val palette = colors.paletteFor(severity)

    val callSheetState = rememberModalBottomSheetState()
    val visitSheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var callTarget by remember { mutableStateOf<CallTarget?>(null) }
    var showVisitSheet by remember { mutableStateOf(false) }
    var showTakeOver by remember { mutableStateOf(false) }

    fun placeCall(target: CallTarget) {
        Dialer.dial(context, target.phone)
        if (target.relation == null) onRecordCall(elderId)
        else onRecordGuardianCall(elderId, target.name)
    }

    fun requestCall(target: CallTarget) {
        if (settings.confirmBeforeCall) callTarget = target else placeCall(target)
    }

    Column(
        modifier
            .fillMaxSize()
            .background(colors.surface)
    ) {
        // ── 상단바 ────────────────────────────────────────────
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 16.dp, end = 16.dp, top = 6.dp, bottom = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(34.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .background(colors.paper)
                    .careClickable(onClick = onBack),
                contentAlignment = Alignment.Center,
            ) {
                CareIcon(
                    R.drawable.ic_chevron_left, colors.ink, Modifier.size(17.dp),
                    contentDescription = "뒤로",
                )
            }
            Text("어르신 상세", style = CareTheme.type.cardName, color = colors.ink)
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            // ── 프로필 ────────────────────────────────────────
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Avatar(
                    initials = elder.initials,
                    size = 50.dp,
                    background = palette.tint,
                    contentColor = palette.dark,
                    corner = 14.dp,
                    textStyle = CareTheme.type.cardName,
                )
                Column {
                    Text(
                        buildAnnotatedString {
                            append(elder.name)
                            withStyle(
                                SpanStyle(
                                    fontWeight = FontWeight.Normal,
                                    color = colors.inkFaint,
                                    fontSize = CareTheme.type.body.fontSize,
                                )
                            ) { append("  ${elder.profileLine}") }
                        },
                        style = CareTheme.type.sectionTitle,
                        color = colors.ink,
                    )
                    Text(
                        "${elder.address} · 독거 ${elder.yearsAlone}년차",
                        style = CareTheme.type.meta,
                        color = colors.inkSoft,
                        modifier = Modifier.padding(top = 3.dp, bottom = 7.dp),
                    )
                    SeverityBadge(
                        severity = severity,
                        text = alert?.let { "${it.severity.label} · ${it.kind}" } ?: "정상 · 평소 패턴 유지",
                    )
                }
            }

            // ── 처리 중 표시 (피드백 4번) ──────────────────────
            if (alert != null && !alert.isResolved) {
                ClaimButton(
                    alert = alert,
                    currentWorkerId = data.worker.id,
                    currentWorkerName = data.worker.name,
                    onClaim = {
                        if (alert.claim != null && alert.claim.workerId != data.worker.id) {
                            showTakeOver = true
                        } else {
                            onClaim(alert.id)
                        }
                    },
                    onRelease = { onReleaseClaim(alert.id) },
                )

                // ── 무슨 일이 일어났는지 한 문장 (피드백 5번) ──
                AlertHeadlineBox(
                    headline = alert.headline,
                    detail = alert.detail,
                    severity = alert.severity,
                )
            } else if (alert?.isResolved == true) {
                ResolvedBox(alert)
            } else {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .background(colors.safeTint)
                        .padding(14.dp),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    CareIcon(R.drawable.ic_check, colors.safe, Modifier.size(20.dp))
                    Column {
                        Text(
                            "평소와 같은 하루를 보내고 계세요",
                            style = CareTheme.type.alertHeadline,
                            color = colors.safe,
                        )
                        Text(
                            "평소 ${elder.usualWakeText} 기상 · 최근 이상 신호 없음",
                            style = CareTheme.type.label,
                            color = colors.safe.copy(alpha = 0.85f),
                            modifier = Modifier.padding(top = 3.dp),
                        )
                    }
                }
            }

            // ── 기상 패턴 (기본 접힘) ──────────────────────────
            CarePanel(
                title = "최근 7일 기상 패턴",
                hint = "평소 ${elder.usualWakeText}±${elder.wakeToleranceMinutes}분",
                collapsible = true,
                initiallyExpanded = false,
            ) {
                // 중계 서버에서 내려온 실측 기상 패턴. 아직 없으면 예시로 대체한다.
                val samples = data.wake[elder.id]?.takeIf { it.isNotEmpty() }
                    ?: SeedData.wakeSamples(
                        elder = elder,
                        now = now,
                        todayDetected = alert?.kind != "미기상 감지",
                    )
                RhythmChart(
                    samples = samples,
                    usualWakeMinutes = elder.usualWakeMinutes,
                )
            }

            // ── 활동 로그 ────────────────────────────────────
            CarePanel(
                title = "실시간 활동 로그",
                collapsible = false,
            ) {
                LogTimeline(entries = logs)
            }

            // ── 연락처 ───────────────────────────────────────
            CarePanel(
                title = "연락처 · 특이사항",
                collapsible = true,
                initiallyExpanded = false,
            ) {
                ContactRow(
                    label = "어르신 본인",
                    name = elder.name,
                    phone = elder.phone,
                    onCall = { requestCall(CallTarget(elder.name, null, elder.phone)) },
                )
                if (elder.guardianName != null && elder.guardianPhone != null) {
                    ContactRow(
                        label = "보호자 · ${elder.guardianRelation.orEmpty()}",
                        name = elder.guardianName,
                        phone = elder.guardianPhone,
                        onCall = {
                            requestCall(
                                CallTarget(
                                    elder.guardianName,
                                    elder.guardianRelation ?: "보호자",
                                    elder.guardianPhone,
                                )
                            )
                        },
                    )
                }
                Text(
                    elder.notes,
                    style = CareTheme.type.body,
                    color = colors.inkSoft,
                    modifier = Modifier.padding(top = 10.dp),
                )
            }

            Box(Modifier.height(4.dp))
        }

        // ── 하단 고정 액션바 ─────────────────────────────────
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(colors.surface)
                .padding(top = 0.dp)
        ) {
            Box(
                Modifier
                    .fillMaxWidth()
                    .height(1.dp)
                    .background(colors.line)
            )
            Column(
                modifier = Modifier
                    .padding(start = 20.dp, end = 20.dp, top = 12.dp, bottom = 16.dp)
                    .navigationBarsPadding(),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                CareButton(
                    text = "119 신고",
                    onClick = { onEmergency(elderId) },
                    modifier = Modifier.fillMaxWidth(),
                    iconRes = R.drawable.ic_warning,
                    container = colors.danger,
                    contentColor = Color.White,
                    borderColor = colors.danger,
                    textStyle = CareTheme.type.buttonLarge,
                    contentPadding = androidx.compose.foundation.layout.PaddingValues(
                        horizontal = 8.dp, vertical = 14.dp,
                    ),
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    CareButton(
                        text = "전화",
                        onClick = { requestCall(CallTarget(elder.name, null, elder.phone)) },
                        modifier = Modifier.weight(1f),
                        iconRes = R.drawable.ic_phone,
                    )
                    CareButton(
                        text = "방문 등록",
                        onClick = { showVisitSheet = true },
                        modifier = Modifier.weight(1f),
                        iconRes = R.drawable.ic_note,
                    )
                }
            }
        }
    }

    // ── 오버레이 ─────────────────────────────────────────────
    callTarget?.let { target ->
        CallConfirmSheet(
            elder = elder,
            targetName = target.name,
            targetRelation = target.relation,
            phone = target.phone,
            sheetState = callSheetState,
            onDismiss = { scope.launch { callSheetState.hide() }.invokeOnCompletion { callTarget = null } },
            onCall = {
                scope.launch { callSheetState.hide() }.invokeOnCompletion {
                    callTarget = null
                    placeCall(target)
                }
            },
        )
    }

    if (showVisitSheet) {
        VisitLogSheet(
            elder = elder,
            hasOpenAlert = alert != null && !alert.isResolved,
            sheetState = visitSheetState,
            onDismiss = {
                scope.launch { visitSheetState.hide() }.invokeOnCompletion { showVisitSheet = false }
            },
            onSubmit = { outcome, note, closeAlert ->
                scope.launch { visitSheetState.hide() }.invokeOnCompletion {
                    showVisitSheet = false
                    if (closeAlert && alert != null && !alert.isResolved) {
                        onResolve(alert.id, outcome, note)
                    } else {
                        onRecordVisit(elderId, outcome, note)
                    }
                }
            },
        )
    }

    if (showTakeOver && alert?.claim != null) {
        TakeOverDialog(
            holderName = alert.claim.workerName,
            onConfirm = {
                showTakeOver = false
                onClaim(alert.id)
            },
            onDismiss = { showTakeOver = false },
        )
    }
}

data class CallTarget(val name: String, val relation: String?, val phone: String)

/** .claim-btn — 눌러서 "내가 처리 중"을 켜고 끈다. */
@Composable
private fun ClaimButton(
    alert: Alert,
    currentWorkerId: String,
    currentWorkerName: String,
    onClaim: () -> Unit,
    onRelease: () -> Unit,
) {
    val colors = CareTheme.colors
    val claim = alert.claim
    val mine = claim?.workerId == currentWorkerId

    val (container, content, border, label, icon) = when {
        mine -> ClaimVisual(
            colors.brandTint, colors.brandDark, colors.brand,
            "${currentWorkerName} 사회복지사님이 처리 중입니다", R.drawable.ic_check,
        )
        claim != null -> ClaimVisual(
            colors.warnTint, colors.warnDark, colors.warn,
            "${claim.workerName}님이 처리 중 · 눌러서 이어받기", R.drawable.ic_person,
        )
        else -> ClaimVisual(
            colors.surface, colors.inkSoft, null,
            "내가 처리 중으로 표시", R.drawable.ic_hand,
        )
    }

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(container)
            .then(
                if (border != null) Modifier.border(1.5.dp, border, RoundedCornerShape(12.dp))
                else Modifier.dashedBorder(colors.lineStrong, 1.5.dp, 12.dp)
            )
            .careClickable { if (mine) onRelease() else onClaim() }
            .padding(vertical = 12.dp, horizontal = 12.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        CareIcon(icon, content, Modifier.size(16.dp))
        Text(label, style = CareTheme.type.button, color = content)
    }
}

private data class ClaimVisual(
    val container: Color,
    val content: Color,
    val border: Color?,
    val label: String,
    val icon: Int,
)

@Composable
private fun ResolvedBox(alert: Alert) {
    val colors = CareTheme.colors
    val resolution = alert.resolution ?: return
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(colors.safeTint)
            .padding(14.dp),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        CareIcon(R.drawable.ic_check, colors.safe, Modifier.size(20.dp))
        Column {
            Text(
                "대응 완료 · ${resolution.outcome.label}",
                style = CareTheme.type.alertHeadline,
                color = colors.safe,
            )
            Text(
                "${resolution.workerName} · ${CareTime.full(resolution.resolvedAt)}",
                style = CareTheme.type.label,
                color = colors.safe.copy(alpha = 0.85f),
                modifier = Modifier.padding(top = 3.dp),
            )
            if (resolution.note.isNotBlank()) {
                Text(
                    resolution.note,
                    style = CareTheme.type.body,
                    color = colors.inkSoft,
                    modifier = Modifier.padding(top = 6.dp),
                )
            }
        }
    }
}

@Composable
private fun ContactRow(
    label: String,
    name: String,
    phone: String,
    onCall: () -> Unit,
) {
    val colors = CareTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f)) {
            Text(
                label,
                style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
                color = colors.inkFaint,
            )
            Text("$name · $phone", style = CareTheme.type.bodyStrong, color = colors.ink)
        }
        CareButton(
            text = "전화",
            onClick = onCall,
            iconRes = R.drawable.ic_phone,
            contentPadding = androidx.compose.foundation.layout.PaddingValues(
                horizontal = 12.dp, vertical = 8.dp,
            ),
        )
    }
}
