package com.example.careguardian.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.careguardian.R
import com.example.careguardian.data.Alert
import com.example.careguardian.data.CareTime
import com.example.careguardian.data.Elder
import com.example.careguardian.data.Severity
import com.example.careguardian.data.Signal
import com.example.careguardian.data.SyncState
import com.example.careguardian.ui.theme.CareTheme

/**
 * 피드백 6번 — 마지막 동기화 시각과 신호 상태를 항상 보이게.
 * 오프라인일 때는 색과 문구가 함께 바뀌어 "지금 화면이 최신이 아닐 수 있다"를 알린다.
 */
@Composable
fun SyncRow(
    sync: SyncState,
    now: Long,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    val (textColor, dotColor) = when (sync.signal) {
        Signal.STRONG -> colors.inkSoft to colors.safe
        Signal.WEAK -> colors.warnDark to colors.warn
        Signal.OFFLINE -> colors.dangerDark to colors.danger
    }
    val label = when {
        sync.syncing -> "동기화 중…"
        sync.signal == Signal.OFFLINE ->
            "오프라인 · 마지막 동기화 ${CareTime.relative(sync.lastSyncAt, now)}"
        else ->
            "마지막 동기화 ${CareTime.relative(sync.lastSyncAt, now)} · ${sync.signal.label}"
    }

    Row(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .careClickable(onClick = onClick)
            .padding(vertical = 2.dp, horizontal = 2.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        CareIcon(R.drawable.ic_wifi, textColor, Modifier.size(14.dp))
        Box(
            Modifier
                .size(6.dp)
                .clip(CircleShape)
                .background(dotColor)
        )
        Text(
            text = label,
            style = CareTheme.type.label,
            color = textColor,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

/** .summary-row — 긴급/주의/정상 개수. 탭하면 목록 필터로 동작한다. */
@Composable
fun SummaryChips(
    dangerCount: Int,
    warnCount: Int,
    safeCount: Int,
    selected: Severity?,
    onSelect: (Severity?) -> Unit,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        SummaryChip(Severity.DANGER, dangerCount, selected, onSelect)
        SummaryChip(Severity.WARN, warnCount, selected, onSelect)
        SummaryChip(Severity.SAFE, safeCount, selected, onSelect)
    }
}

@Composable
private fun RowScope.SummaryChip(
    severity: Severity,
    count: Int,
    selected: Severity?,
    onSelect: (Severity?) -> Unit,
) {
    val palette = CareTheme.colors.paletteFor(severity)
    val isSelected = selected == severity
    Column(
        modifier = Modifier
            .weight(1f)
            .clip(RoundedCornerShape(12.dp))
            .background(palette.tint)
            .border(
                width = if (isSelected) 2.dp else 0.dp,
                color = if (isSelected) palette.strong else Color.Transparent,
                shape = RoundedCornerShape(12.dp),
            )
            .careClickable { onSelect(if (isSelected) null else severity) }
            .padding(horizontal = 6.dp, vertical = 10.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(count.toString(), style = CareTheme.type.chipNumber, color = palette.dark)
        Text(
            severity.label,
            style = CareTheme.type.chipCaption,
            color = palette.dark,
            modifier = Modifier.padding(top = 2.dp),
        )
    }
}

/**
 * 피드백 4번의 핵심 — 누가 이 건을 맡고 있는지 한눈에.
 * 미처리 / 내가 처리중 / 다른 담당자 처리중 / 완료 네 가지를 색으로 구분한다.
 */
@Composable
fun ClaimChip(
    alert: Alert,
    currentWorkerId: String,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    val resolution = alert.resolution
    val claim = alert.claim
    when {
        resolution != null -> PillChip(
            text = "완료 · ${resolution.outcome.label}",
            background = colors.safeTint,
            contentColor = colors.safe,
            iconRes = R.drawable.ic_check,
            modifier = modifier,
        )
        claim == null -> PillChip(
            text = "미처리",
            background = colors.paper,
            contentColor = colors.inkFaint,
            borderColor = colors.lineStrong,
            iconRes = R.drawable.ic_circle,
            modifier = modifier,
        )
        claim.workerId == currentWorkerId -> PillChip(
            text = "내가 처리중",
            background = colors.brand,
            contentColor = Color.White,
            iconRes = R.drawable.ic_person,
            modifier = modifier,
        )
        else -> PillChip(
            text = "${claim.workerName}님 처리중",
            background = colors.warnTint,
            contentColor = colors.warnDark,
            iconRes = R.drawable.ic_person,
            modifier = modifier,
        )
    }
}

/**
 * 시각 표기. "07:44" 같은 숫자만 고정폭(mono)으로 쓰고,
 * "7분 전" 처럼 한글이 섞이면 본문 서체로 되돌린다.
 * (목업의 JetBrains Mono 에는 한글 글리프가 없어 Pretendard 로 폴백되던 모습과 같다)
 */
@Composable
fun TimeStamp(text: String, color: Color, modifier: Modifier = Modifier) {
    Text(
        text = text,
        style = if (text.contains(':')) CareTheme.type.mono else CareTheme.type.label,
        color = color,
        maxLines = 1,
        modifier = modifier,
    )
}

/** .mcard — 홈 목록의 어르신 카드 */
@Composable
fun AlertCard(
    elder: Elder,
    alert: Alert?,
    currentWorkerId: String,
    now: Long,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    val severity = alert?.severity ?: Severity.SAFE
    val isUrgent = severity == Severity.DANGER && alert?.isResolved == false
    val palette = colors.paletteFor(severity)

    Row(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(if (isUrgent) palette.tint else colors.surface)
            .border(
                width = 1.dp,
                color = if (isUrgent) palette.strong else colors.line,
                shape = RoundedCornerShape(14.dp),
            )
            .careClickable(onClick = onClick)
            .padding(horizontal = 14.dp, vertical = 13.dp),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Avatar(
            initials = elder.initials,
            size = 42.dp,
            background = if (isUrgent) palette.strong else colors.paper,
            contentColor = if (isUrgent) Color.White else colors.inkSoft,
        )
        Column(Modifier.weight(1f)) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Row(
                    modifier = Modifier.weight(1f, fill = false),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    if (isUrgent && alert?.claim == null) {
                        PulseDot(colors.danger)
                    }
                    Text(
                        text = "${elder.name} (${elder.age})",
                        style = CareTheme.type.cardName,
                        color = colors.ink,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Box(Modifier.weight(1f))
                TimeStamp(
                    text = CareTime.listStamp(alert?.occurredAt ?: now, now),
                    color = if (isUrgent) palette.dark else colors.inkFaint,
                )
            }
            Text(
                text = alert?.let { "${it.severity.label} · ${it.kind}" } ?: "정상 · 평소 패턴 유지",
                style = if (isUrgent) CareTheme.type.bodyStrong else CareTheme.type.body,
                color = if (isUrgent) palette.dark else colors.inkSoft,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.padding(top = 3.dp),
            )
            if (alert != null) {
                ClaimChip(
                    alert = alert,
                    currentWorkerId = currentWorkerId,
                    modifier = Modifier.padding(top = 7.dp),
                )
            }
        }
    }
}

/**
 * .mpanel — 접히는 카드 패널.
 * 피드백 5번: 그래프처럼 "참고용" 정보는 기본으로 접어 두고,
 * 판단에 바로 필요한 문장이 위로 오게 한다.
 */
@Composable
fun CarePanel(
    title: String,
    modifier: Modifier = Modifier,
    hint: String? = null,
    collapsible: Boolean = true,
    initiallyExpanded: Boolean = false,
    expandedState: Boolean? = null,
    onToggle: ((Boolean) -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    val colors = CareTheme.colors
    var internalExpanded by androidx.compose.runtime.remember {
        androidx.compose.runtime.mutableStateOf(initiallyExpanded || !collapsible)
    }
    val expanded = expandedState ?: internalExpanded
    val chevronRotation by animateFloatAsState(
        targetValue = if (expanded) 180f else 0f,
        animationSpec = tween(200),
        label = "chevron",
    )

    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(colors.surface)
            .border(1.dp, colors.line, RoundedCornerShape(14.dp))
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .then(
                    if (collapsible) Modifier.careClickable {
                        if (onToggle != null) onToggle(!expanded) else internalExpanded = !expanded
                    } else Modifier
                )
                .padding(horizontal = 16.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
                Text(title, style = CareTheme.type.panelTitle, color = colors.ink)
                if (hint != null) {
                    Text(
                        hint,
                        style = CareTheme.type.label.copy(fontWeight = androidx.compose.ui.text.font.FontWeight.Normal),
                        color = colors.inkFaint,
                        modifier = Modifier.padding(top = 2.dp),
                    )
                }
            }
            if (collapsible) {
                CareIcon(
                    R.drawable.ic_chevron_down,
                    colors.inkFaint,
                    Modifier
                        .size(16.dp)
                        .rotate(chevronRotation),
                )
            }
        }
        AnimatedVisibility(
            visible = expanded,
            enter = expandVertically(tween(220)),
            exit = shrinkVertically(tween(180)),
        ) {
            Column(
                Modifier.padding(start = 16.dp, end = 16.dp, bottom = 16.dp),
                content = content,
            )
        }
    }
}

/** .alert-box — 판단에 필요한 한 문장을 가장 크게 (피드백 5번) */
@Composable
fun AlertHeadlineBox(
    headline: String,
    detail: String,
    severity: Severity,
    modifier: Modifier = Modifier,
) {
    val palette = CareTheme.colors.paletteFor(severity)
    Row(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(palette.tint)
            .padding(14.dp),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        CareIcon(
            R.drawable.ic_warning,
            palette.strong,
            Modifier
                .padding(top = 1.dp)
                .size(20.dp),
        )
        Column {
            Text(headline, style = CareTheme.type.alertHeadline, color = palette.dark)
            Text(
                detail,
                style = CareTheme.type.label,
                color = palette.dark.copy(alpha = 0.85f),
                modifier = Modifier.padding(top = 3.dp),
            )
        }
    }
}
