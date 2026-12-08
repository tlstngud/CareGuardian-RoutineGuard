package com.example.careguardian.ui.screens

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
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
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import com.example.careguardian.R
import com.example.careguardian.data.CareData
import com.example.careguardian.data.CareTime
import com.example.careguardian.data.EmergencyConfirmMode
import com.example.careguardian.ui.Dialer
import com.example.careguardian.ui.components.CareButton
import com.example.careguardian.ui.components.CareIcon
import com.example.careguardian.ui.components.SlideToConfirm
import com.example.careguardian.ui.components.careClickable
import com.example.careguardian.ui.theme.CareTheme
import kotlinx.coroutines.delay

private enum class ReportPhase { CONFIRM, SUBMITTING, DONE }

/**
 * 4 · 119 신고 확인 (피드백 1번)
 *
 * 원터치 신고를 없애고 전체화면 확인 단계를 둔다. 이동 중 화면을 스치는 정도로는
 * 접수되지 않고, 손잡이를 끝까지 밀어야만(또는 설정에 따라 두 번 확인해야만) 넘어간다.
 * 접수 후에도 실제 통화 버튼은 사람이 직접 누른다.
 */
@Composable
fun EmergencyScreen(
    data: CareData,
    elderId: String,
    confirmMode: EmergencyConfirmMode,
    onCancel: () -> Unit,
    onReported: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    val context = LocalContext.current
    val elder = data.elder(elderId) ?: return
    val alert = data.openAlertFor(elderId)

    var phase by remember { mutableStateOf(ReportPhase.CONFIRM) }
    var reportedAt by remember { mutableLongStateOf(0L) }

    LaunchedEffect(phase) {
        if (phase == ReportPhase.SUBMITTING) {
            delay(900)
            reportedAt = System.currentTimeMillis()
            onReported(elderId)
            phase = ReportPhase.DONE
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(colors.dangerDark)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 28.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        Box(
            modifier = Modifier
                .size(64.dp)
                .clip(CircleShape)
                .background(Color.White.copy(alpha = 0.15f)),
            contentAlignment = Alignment.Center,
        ) {
            CareIcon(
                if (phase == ReportPhase.DONE) R.drawable.ic_check else R.drawable.ic_warning,
                Color.White,
                Modifier.size(30.dp),
            )
        }

        Text(
            text = when (phase) {
                ReportPhase.CONFIRM -> "${elder.name}님 (${elder.age}) · 119 신고"
                ReportPhase.SUBMITTING -> "신고 접수 중…"
                ReportPhase.DONE -> "신고가 접수되었습니다"
            },
            style = CareTheme.type.sectionTitle.copy(fontWeight = FontWeight.Bold),
            color = Color.White,
            textAlign = TextAlign.Center,
            modifier = Modifier.padding(top = 18.dp),
        )

        Text(
            text = when (phase) {
                ReportPhase.CONFIRM -> "${elder.address}\n" + when (confirmMode) {
                    EmergencyConfirmMode.SLIDE -> "끝까지 밀면 119 신고가 접수됩니다"
                    EmergencyConfirmMode.DOUBLE_TAP -> "확인 버튼을 두 번 눌러야 접수됩니다"
                }
                ReportPhase.SUBMITTING -> "잠시만 기다려 주세요"
                ReportPhase.DONE -> "접수 시각 ${CareTime.clock(reportedAt)} · 아래 버튼으로 119에 직접 통화를 연결하세요"
            },
            style = CareTheme.type.button.copy(fontWeight = FontWeight.Normal),
            color = Color.White.copy(alpha = 0.85f),
            textAlign = TextAlign.Center,
            modifier = Modifier.padding(top = 8.dp, bottom = 26.dp),
        )

        // 구조대에 전달할 정보 요약 — 통화 중에 그대로 읽을 수 있게
        DispatchCard(
            lines = buildList {
                add("이름 · 나이" to "${elder.name} (${elder.gender}, ${elder.age}세)")
                add("주소" to elder.address)
                if (alert != null) add("상황" to "${alert.kind} · ${alert.headline}")
                add("특이사항" to elder.notes)
                if (elder.guardianName != null) {
                    add("보호자" to "${elder.guardianName} (${elder.guardianRelation}) ${elder.guardianPhone}")
                }
            },
        )

        Box(Modifier.height(26.dp))

        when (phase) {
            ReportPhase.CONFIRM -> when (confirmMode) {
                EmergencyConfirmMode.SLIDE -> SlideToConfirm(
                    hint = "밀어서 신고 접수",
                    onConfirm = { phase = ReportPhase.SUBMITTING },
                    thumbIconColor = colors.dangerDark,
                )
                EmergencyConfirmMode.DOUBLE_TAP -> DoubleTapConfirm(
                    onConfirm = { phase = ReportPhase.SUBMITTING },
                )
            }

            ReportPhase.SUBMITTING -> Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(56.dp)
                    .clip(RoundedCornerShape(28.dp))
                    .background(Color.White.copy(alpha = 0.15f)),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    "신고 접수 중…",
                    style = CareTheme.type.button,
                    color = Color.White.copy(alpha = 0.9f),
                )
            }

            ReportPhase.DONE -> Column(
                Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                CareButton(
                    text = "119 통화 연결",
                    onClick = { Dialer.dial(context, Dialer.EMERGENCY_NUMBER) },
                    modifier = Modifier.fillMaxWidth(),
                    iconRes = R.drawable.ic_phone,
                    container = Color.White,
                    contentColor = colors.dangerDark,
                    borderColor = Color.White,
                    textStyle = CareTheme.type.buttonLarge,
                    contentPadding = androidx.compose.foundation.layout.PaddingValues(
                        horizontal = 8.dp, vertical = 15.dp,
                    ),
                )
                CareButton(
                    text = "상세 화면으로 돌아가기",
                    onClick = onCancel,
                    modifier = Modifier.fillMaxWidth(),
                    container = Color.White.copy(alpha = 0.15f),
                    contentColor = Color.White,
                    borderColor = null,
                )
            }
        }

        if (phase == ReportPhase.CONFIRM) {
            Text(
                text = "취소하고 돌아가기",
                style = CareTheme.type.button,
                color = Color.White.copy(alpha = 0.8f),
                textDecoration = TextDecoration.Underline,
                modifier = Modifier
                    .padding(top = 20.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .careClickable(onClick = onCancel)
                    .padding(horizontal = 12.dp, vertical = 6.dp),
            )
        }
    }
}

@Composable
private fun DispatchCard(lines: List<Pair<String, String>>) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(Color.White.copy(alpha = 0.12f))
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(9.dp),
    ) {
        Text(
            "구조대에 전달할 정보",
            style = CareTheme.type.chipCaption,
            color = Color.White.copy(alpha = 0.7f),
        )
        lines.forEach { (label, value) ->
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Text(
                    label,
                    style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
                    color = Color.White.copy(alpha = 0.6f),
                    modifier = Modifier.width(64.dp),
                )
                Text(
                    value,
                    style = CareTheme.type.body.copy(fontWeight = FontWeight.SemiBold),
                    color = Color.White,
                    modifier = Modifier.weight(1f),
                )
            }
        }
    }
}

/** 설정에서 "두 번 확인"을 고른 경우 — 3초 안에 두 번 눌러야 접수된다. */
@Composable
private fun DoubleTapConfirm(onConfirm: () -> Unit) {
    var armed by remember { mutableStateOf(false) }
    val progress by animateFloatAsState(
        targetValue = if (armed) 1f else 0f,
        animationSpec = tween(200),
        label = "armed",
    )

    LaunchedEffect(armed) {
        if (armed) {
            delay(3000)
            armed = false
        }
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(56.dp)
            .clip(RoundedCornerShape(28.dp))
            .background(Color.White.copy(alpha = 0.15f + 0.25f * progress))
            .careClickable {
                if (armed) onConfirm() else armed = true
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = if (armed) "한 번 더 누르면 접수됩니다" else "119 신고 접수",
            style = CareTheme.type.buttonLarge,
            color = Color.White,
        )
    }
}
