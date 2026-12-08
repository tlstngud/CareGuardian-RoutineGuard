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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.careguardian.R
import com.example.careguardian.data.AppSettings
import com.example.careguardian.data.AutoSyncInterval
import com.example.careguardian.data.CareData
import com.example.careguardian.data.CareTime
import com.example.careguardian.data.EmergencyConfirmMode
import com.example.careguardian.ui.components.Avatar
import com.example.careguardian.ui.components.CareButton
import com.example.careguardian.ui.components.CareIcon
import com.example.careguardian.ui.components.careClickable
import com.example.careguardian.ui.theme.CareTheme
import com.example.careguardian.ui.theme.TextScale

/**
 * 설정 탭 — 목업이 요구한 안전장치들을 사용자가 직접 조정할 수 있게 한다.
 * 기본값은 모두 "가장 안전한 쪽"으로 두고, 끌 수는 있지만 끄는 순간의 의미를 설명한다.
 */
@Composable
fun SettingsScreen(
    data: CareData,
    settings: AppSettings,
    now: Long,
    onTextScale: (TextScale) -> Unit,
    onEmergencyMode: (EmergencyConfirmMode) -> Unit,
    onConfirmBeforeCall: (Boolean) -> Unit,
    onNotifyDanger: (Boolean) -> Unit,
    onNotifyWarn: (Boolean) -> Unit,
    onQuietEnabled: (Boolean) -> Unit,
    onAutoSync: (AutoSyncInterval) -> Unit,
    onSyncNow: () -> Unit,
    onLogout: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors

    Column(
        modifier
            .fillMaxSize()
            .background(colors.surface)
            .verticalScroll(rememberScrollState())
    ) {
        Text(
            "설정",
            style = CareTheme.type.screenTitle,
            color = colors.ink,
            modifier = Modifier.padding(start = 20.dp, end = 20.dp, top = 6.dp, bottom = 14.dp),
        )

        // ── 계정 ─────────────────────────────────────────────
        Row(
            modifier = Modifier
                .padding(horizontal = 20.dp)
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(colors.brandTint)
                .padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Avatar(
                initials = data.worker.initials,
                size = 44.dp,
                background = colors.brand,
                contentColor = Color.White,
                textStyle = CareTheme.type.cardName,
            )
            Column(Modifier.weight(1f)) {
                Text(
                    "${data.worker.name} ${data.worker.role}",
                    style = CareTheme.type.cardName,
                    color = colors.brandDark,
                )
                Text(
                    "${data.worker.org} · 담당 ${data.elders.size}명",
                    style = CareTheme.type.body,
                    color = colors.brandDark.copy(alpha = 0.8f),
                    modifier = Modifier.padding(top = 2.dp),
                )
            }
        }

        CareButton(
            text = "로그아웃",
            onClick = onLogout,
            modifier = Modifier
                .padding(start = 20.dp, end = 20.dp, top = 10.dp)
                .fillMaxWidth(),
        )

        // ── 글자 크기 (피드백 2번) ─────────────────────────────
        SettingSection("글자 크기", "현장에서 읽기 편한 크기로 맞춰 주세요") {
            SegmentedChoice(
                options = TextScale.entries.map { it to it.label },
                selected = settings.textScale,
                onSelect = onTextScale,
            )
            Text(
                settings.textScale.hint,
                style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
                color = colors.inkFaint,
                modifier = Modifier.padding(top = 8.dp),
            )
            // 실제 목록 카드와 같은 서체로 즉시 미리보기
            Column(
                modifier = Modifier
                    .padding(top = 12.dp)
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(colors.dangerTint)
                    .padding(12.dp)
            ) {
                Text("박옥순 (82)", style = CareTheme.type.cardName, color = colors.ink)
                Text(
                    "긴급 · 미기상 감지",
                    style = CareTheme.type.bodyStrong,
                    color = colors.dangerDark,
                    modifier = Modifier.padding(top = 2.dp),
                )
            }
        }

        // ── 안전장치 (피드백 1·3번) ────────────────────────────
        SettingSection("잘못 눌림 방지", "119와 전화는 한 번 더 확인하고 실행됩니다") {
            Text(
                "119 신고 확인 방식",
                style = CareTheme.type.bodyStrong,
                color = colors.ink,
                modifier = Modifier.padding(bottom = 8.dp),
            )
            SegmentedChoice(
                options = EmergencyConfirmMode.entries.map { it to it.label },
                selected = settings.emergencyConfirmMode,
                onSelect = onEmergencyMode,
            )
            Text(
                settings.emergencyConfirmMode.description,
                style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
                color = colors.inkFaint,
                modifier = Modifier.padding(top = 8.dp, bottom = 4.dp),
            )
            ToggleRow(
                title = "전화 걸기 전 확인",
                subtitle = if (settings.confirmBeforeCall) {
                    "이름과 호실을 다시 보여준 뒤 발신합니다"
                } else {
                    "끔 · 전화 버튼을 누르면 바로 다이얼러가 열립니다"
                },
                checked = settings.confirmBeforeCall,
                onCheckedChange = onConfirmBeforeCall,
            )
        }

        // ── 알림 ─────────────────────────────────────────────
        SettingSection("알림", null) {
            ToggleRow(
                title = "긴급 알림",
                subtitle = "미기상·활동량 급감 등 즉시 대응이 필요한 알림",
                checked = settings.notifyDanger,
                onCheckedChange = onNotifyDanger,
                warnWhenOff = true,
            )
            ToggleRow(
                title = "주의 알림",
                subtitle = "걸음수 저하, 외출 없음 등 관찰이 필요한 알림",
                checked = settings.notifyWarn,
                onCheckedChange = onNotifyWarn,
            )
            ToggleRow(
                title = "방해 금지 시간",
                subtitle = "${settings.quietStartHour}시 ~ ${settings.quietEndHour}시 · 긴급 알림은 항상 울립니다",
                checked = settings.quietHoursEnabled,
                onCheckedChange = onQuietEnabled,
            )
        }

        // ── 동기화 (피드백 6번) ────────────────────────────────
        SettingSection(
            "동기화",
            "마지막 동기화 ${CareTime.relative(data.sync.lastSyncAt, now)} · ${data.sync.signal.label}",
        ) {
            SegmentedChoice(
                options = AutoSyncInterval.entries.map { it to it.label },
                selected = settings.autoSync,
                onSelect = onAutoSync,
            )
            CareButton(
                text = if (data.sync.syncing) "동기화 중…" else "지금 동기화",
                onClick = onSyncNow,
                modifier = Modifier
                    .padding(top = 12.dp)
                    .fillMaxWidth(),
                iconRes = R.drawable.ic_refresh,
                enabled = !data.sync.syncing,
            )
        }

        // ── 앱 정보 ──────────────────────────────────────────
        SettingSection("앱 정보", null) {
            InfoRow("버전", "1.0 (데모 데이터)")
            InfoRow("소속 센터", data.worker.org)
            Text(
                "이 앱의 전화·119 기능은 다이얼러를 열어줄 뿐, 앱이 스스로 전화를 걸지 않습니다.",
                style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
                color = colors.inkFaint,
                modifier = Modifier.padding(top = 10.dp),
            )
        }

        Box(Modifier.height(24.dp))
    }
}

@Composable
private fun SettingSection(
    title: String,
    subtitle: String?,
    content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit,
) {
    val colors = CareTheme.colors
    Column(Modifier.padding(start = 20.dp, end = 20.dp, top = 22.dp)) {
        Text(title, style = CareTheme.type.panelTitle, color = colors.ink)
        if (subtitle != null) {
            Text(
                subtitle,
                style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
                color = colors.inkFaint,
                modifier = Modifier.padding(top = 3.dp),
            )
        }
        Column(
            modifier = Modifier
                .padding(top = 10.dp)
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(colors.surface)
                .border(1.dp, colors.line, RoundedCornerShape(14.dp))
                .padding(16.dp),
            content = content,
        )
    }
}

@Composable
private fun <T> SegmentedChoice(
    options: List<Pair<T, String>>,
    selected: T,
    onSelect: (T) -> Unit,
) {
    val colors = CareTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(colors.paper)
            .padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        options.forEach { (value, label) ->
            val isSelected = value == selected
            Box(
                modifier = Modifier
                    .weight(1f)
                    .clip(RoundedCornerShape(9.dp))
                    .background(if (isSelected) colors.brand else Color.Transparent)
                    .careClickable { onSelect(value) }
                    .padding(vertical = 10.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    label,
                    style = CareTheme.type.chipLabel,
                    color = if (isSelected) Color.White else colors.inkSoft,
                    maxLines = 1,
                )
            }
        }
    }
}

@Composable
private fun ToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    warnWhenOff: Boolean = false,
) {
    val colors = CareTheme.colors
    val showWarning = warnWhenOff && !checked
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Column(Modifier.weight(1f)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (showWarning) {
                    CareIcon(
                        R.drawable.ic_warning,
                        colors.danger,
                        Modifier
                            .padding(end = 5.dp)
                            .size(14.dp),
                    )
                }
                Text(
                    title,
                    style = CareTheme.type.bodyStrong,
                    color = if (showWarning) colors.dangerDark else colors.ink,
                )
            }
            Text(
                subtitle,
                style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
                color = if (showWarning) colors.dangerDark.copy(alpha = 0.85f) else colors.inkFaint,
                modifier = Modifier.padding(top = 2.dp),
            )
        }
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = Color.White,
                checkedTrackColor = colors.brand,
                uncheckedThumbColor = colors.surface,
                uncheckedTrackColor = colors.lineStrong,
                uncheckedBorderColor = colors.lineStrong,
            ),
        )
    }
}

@Composable
private fun InfoRow(label: String, value: String) {
    val colors = CareTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 6.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(label, style = CareTheme.type.body, color = colors.inkFaint)
        Text(value, style = CareTheme.type.bodyStrong, color = colors.ink)
    }
}
