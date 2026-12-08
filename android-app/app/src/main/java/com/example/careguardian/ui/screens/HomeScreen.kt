package com.example.careguardian.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.careguardian.R
import com.example.careguardian.data.CareData
import com.example.careguardian.data.ElderStatus
import com.example.careguardian.data.Severity
import com.example.careguardian.data.Signal
import com.example.careguardian.ui.components.AlertCard
import com.example.careguardian.ui.components.CareIcon
import com.example.careguardian.ui.components.SummaryChips
import com.example.careguardian.ui.components.SyncRow
import com.example.careguardian.ui.components.careClickable
import com.example.careguardian.ui.theme.CareTheme

/**
 * 1 · 알림 목록 (홈)
 *
 * 위험도 순 → 최신순으로 정렬된다. 요약 칩을 누르면 그 등급만 걸러 보여준다.
 */
@Composable
fun HomeScreen(
    data: CareData,
    now: Long,
    onOpenElder: (String) -> Unit,
    onSync: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    var filter by rememberSaveable { mutableStateOf<Severity?>(null) }

    val statuses = data.statuses()
    val visible = statuses.filter { filter == null || it.severity == filter }

    Column(
        modifier
            .fillMaxSize()
            .background(colors.surface)
    ) {
        // ── 헤더 ──────────────────────────────────────────────
        Column(Modifier.padding(start = 20.dp, end = 20.dp, top = 6.dp, bottom = 12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = data.worker.honorific,
                    style = CareTheme.type.screenTitle,
                    color = colors.ink,
                    modifier = Modifier.weight(1f),
                )
                Box(
                    modifier = Modifier
                        .size(34.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(colors.paper)
                        .careClickable(onClick = onSync),
                    contentAlignment = Alignment.Center,
                ) {
                    CareIcon(
                        R.drawable.ic_refresh,
                        colors.inkSoft,
                        Modifier
                            .size(17.dp)
                            .rotate(if (data.sync.syncing) 45f else 0f),
                        contentDescription = "지금 동기화",
                    )
                }
            }
            SyncRow(
                sync = data.sync,
                now = now,
                onClick = onSync,
                modifier = Modifier.padding(top = 4.dp),
            )
        }

        // ── 요약 칩 (필터) ────────────────────────────────────
        SummaryChips(
            dangerCount = data.count(Severity.DANGER),
            warnCount = data.count(Severity.WARN),
            safeCount = data.count(Severity.SAFE),
            selected = filter,
            onSelect = { filter = it },
            modifier = Modifier.padding(start = 20.dp, end = 20.dp, bottom = 14.dp),
        )

        if (data.sync.signal == Signal.OFFLINE) {
            OfflineBanner(Modifier.padding(horizontal = 16.dp, vertical = 0.dp))
        }

        // ── 목록 ─────────────────────────────────────────────
        if (visible.isEmpty()) {
            EmptyState(
                title = "${filter?.label ?: ""} 상태인 어르신이 없어요",
                subtitle = "다른 등급을 눌러 전체 목록을 확인해 보세요",
                modifier = Modifier.fillMaxSize(),
            )
        } else {
            LazyColumn(
                contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 2.dp, bottom = 16.dp),
                verticalArrangement = Arrangement.spacedBy(9.dp),
            ) {
                items(visible, key = { it.elder.id }) { status: ElderStatus ->
                    AlertCard(
                        elder = status.elder,
                        alert = status.alert,
                        currentWorkerId = data.worker.id,
                        now = now,
                        onClick = { onOpenElder(status.elder.id) },
                    )
                }
            }
        }
    }
}

@Composable
fun OfflineBanner(modifier: Modifier = Modifier) {
    val colors = CareTheme.colors
    Row(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(colors.dangerTint)
            .padding(horizontal = 14.dp, vertical = 11.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        CareIcon(R.drawable.ic_wifi, colors.danger, Modifier.size(18.dp))
        Column {
            Text(
                "지금은 오프라인이에요",
                style = CareTheme.type.bodyStrong,
                color = colors.dangerDark,
            )
            Text(
                "화면의 정보가 최신이 아닐 수 있어요 · 전화와 119 신고는 그대로 사용할 수 있어요",
                style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
                color = colors.dangerDark.copy(alpha = 0.85f),
            )
        }
    }
}

@Composable
fun EmptyState(
    title: String,
    subtitle: String,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    Column(
        modifier = modifier.padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        CareIcon(R.drawable.ic_shield, colors.lineStrong, Modifier.size(40.dp))
        Text(
            title,
            style = CareTheme.type.cardName,
            color = colors.inkSoft,
            modifier = Modifier.padding(top = 14.dp),
        )
        Text(
            subtitle,
            style = CareTheme.type.body,
            color = colors.inkFaint,
            modifier = Modifier.padding(top = 6.dp),
        )
    }
}
