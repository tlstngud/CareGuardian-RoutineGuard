package com.example.careguardian.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.careguardian.R
import com.example.careguardian.data.CareData
import com.example.careguardian.data.CareTime
import com.example.careguardian.data.Severity
import com.example.careguardian.ui.components.Avatar
import com.example.careguardian.ui.components.CareIcon
import com.example.careguardian.ui.components.SeverityBadge
import com.example.careguardian.ui.components.careClickable
import com.example.careguardian.ui.components.paletteFor
import com.example.careguardian.ui.theme.CareTheme

/**
 * 어르신 탭 — 담당 어르신 전체 명부.
 * 알림이 없는 분도 여기서 찾아 바로 전화·방문 기록으로 갈 수 있다.
 */
@Composable
fun RosterScreen(
    data: CareData,
    now: Long,
    onOpenElder: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    var query by rememberSaveable { mutableStateOf("") }
    var filter by rememberSaveable { mutableStateOf<Severity?>(null) }

    val statuses = data.statuses().filter { status ->
        val matchesQuery = query.isBlank() ||
            status.elder.name.contains(query) ||
            status.elder.address.contains(query)
        val matchesFilter = filter == null || status.severity == filter
        matchesQuery && matchesFilter
    }

    Column(
        modifier
            .fillMaxSize()
            .background(colors.surface)
    ) {
        Column(Modifier.padding(start = 20.dp, end = 20.dp, top = 6.dp, bottom = 12.dp)) {
            Text("담당 어르신", style = CareTheme.type.screenTitle, color = colors.ink)
            Text(
                "${data.elders.size}명 · ${data.worker.org}",
                style = CareTheme.type.label,
                color = colors.inkSoft,
                modifier = Modifier.padding(top = 4.dp),
            )
        }

        // ── 검색 ─────────────────────────────────────────────
        Row(
            modifier = Modifier
                .padding(horizontal = 20.dp)
                .fillMaxWidth()
                .clip(RoundedCornerShape(12.dp))
                .background(colors.paper)
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            CareIcon(R.drawable.ic_search, colors.inkFaint, Modifier.size(16.dp))
            Box(Modifier.weight(1f)) {
                if (query.isEmpty()) {
                    Text(
                        "이름 또는 주소로 찾기",
                        style = CareTheme.type.body,
                        color = colors.inkFaint,
                    )
                }
                BasicTextField(
                    value = query,
                    onValueChange = { query = it },
                    singleLine = true,
                    textStyle = CareTheme.type.body.copy(color = colors.ink),
                    cursorBrush = SolidColor(colors.brand),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
            if (query.isNotEmpty()) {
                CareIcon(
                    R.drawable.ic_close,
                    colors.inkFaint,
                    Modifier
                        .size(16.dp)
                        .careClickable(bounded = false) { query = "" },
                )
            }
        }

        // ── 등급 필터 ─────────────────────────────────────────
        Row(
            modifier = Modifier.padding(start = 20.dp, end = 20.dp, top = 12.dp, bottom = 10.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            FilterPill("전체", filter == null) { filter = null }
            Severity.entries.forEach { severity ->
                FilterPill(severity.label, filter == severity) {
                    filter = if (filter == severity) null else severity
                }
            }
        }

        if (statuses.isEmpty()) {
            EmptyState(
                title = "찾는 어르신이 없어요",
                subtitle = "이름이나 주소 일부만 입력해도 찾을 수 있어요",
                modifier = Modifier.fillMaxSize(),
            )
        } else {
            LazyColumn(
                contentPadding = PaddingValues(start = 16.dp, end = 16.dp, bottom = 16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(statuses, key = { it.elder.id }) { status ->
                    val palette = colors.paletteFor(status.severity)
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .background(colors.surface)
                            .border(1.dp, colors.line, RoundedCornerShape(14.dp))
                            .careClickable { onOpenElder(status.elder.id) }
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        Avatar(
                            initials = status.elder.initials,
                            size = 42.dp,
                            background = palette.tint,
                            contentColor = palette.dark,
                        )
                        Column(Modifier.weight(1f)) {
                            Text(
                                "${status.elder.name} (${status.elder.age})",
                                style = CareTheme.type.cardName,
                                color = colors.ink,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Text(
                                status.elder.address,
                                style = CareTheme.type.body,
                                color = colors.inkFaint,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.padding(top = 2.dp),
                            )
                            SeverityBadge(
                                severity = status.severity,
                                text = status.alert?.let { "${it.severity.label} · ${it.kind}" }
                                    ?: "정상 · ${CareTime.listStamp(now, now)} 확인",
                                modifier = Modifier.padding(top = 6.dp),
                            )
                        }
                        CareIcon(R.drawable.ic_chevron_right, colors.lineStrong, Modifier.size(16.dp))
                    }
                }
            }
        }
    }
}

@Composable
fun FilterPill(label: String, selected: Boolean, onClick: () -> Unit) {
    val colors = CareTheme.colors
    Text(
        text = label,
        style = CareTheme.type.chipLabel,
        color = if (selected) Color.White else colors.inkSoft,
        modifier = Modifier
            .clip(CircleShape)
            .background(if (selected) colors.brand else colors.paper)
            .careClickable(onClick = onClick)
            .padding(horizontal = 14.dp, vertical = 8.dp),
    )
}
