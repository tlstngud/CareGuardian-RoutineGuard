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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.careguardian.data.CareData
import com.example.careguardian.data.CareTime
import com.example.careguardian.ui.components.Avatar
import com.example.careguardian.ui.components.ClaimChip
import com.example.careguardian.ui.components.TimeStamp
import com.example.careguardian.ui.components.careClickable
import com.example.careguardian.ui.components.paletteFor
import com.example.careguardian.ui.theme.CareTheme

/**
 * 알림 탭 — 발생한 알림을 시간순으로 모아 본다.
 * 홈이 "지금 대응할 것"이라면, 여기는 "무슨 일이 있었는지"의 기록이다.
 */
@Composable
fun NotificationsScreen(
    data: CareData,
    now: Long,
    onOpenElder: (String) -> Unit,
    onMarkAllRead: () -> Unit,
    onMarkRead: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    val alerts = data.alerts.sortedByDescending { it.occurredAt }
    val grouped = alerts.groupBy { CareTime.dayBucket(it.occurredAt, now) }

    Column(
        modifier
            .fillMaxSize()
            .background(colors.surface)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 20.dp, end = 20.dp, top = 6.dp, bottom = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
                Text("알림", style = CareTheme.type.screenTitle, color = colors.ink)
                Text(
                    if (data.unreadCount > 0) "확인하지 않은 알림 ${data.unreadCount}건"
                    else "모든 알림을 확인했어요",
                    style = CareTheme.type.label,
                    color = colors.inkSoft,
                    modifier = Modifier.padding(top = 4.dp),
                )
            }
            if (data.unreadCount > 0) {
                Text(
                    "모두 읽음",
                    style = CareTheme.type.chipLabel,
                    color = colors.brand,
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(colors.brandTint)
                        .careClickable(onClick = onMarkAllRead)
                        .padding(horizontal = 12.dp, vertical = 7.dp),
                )
            }
        }

        if (alerts.isEmpty()) {
            EmptyState(
                title = "받은 알림이 없어요",
                subtitle = "이상 신호가 감지되면 여기에 쌓입니다",
                modifier = Modifier.fillMaxSize(),
            )
            return@Column
        }

        LazyColumn(
            contentPadding = PaddingValues(start = 16.dp, end = 16.dp, bottom = 16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            grouped.forEach { (bucket, bucketAlerts) ->
                item(key = "header-$bucket") {
                    Text(
                        bucket,
                        style = CareTheme.type.chipLabel,
                        color = colors.inkFaint,
                        modifier = Modifier.padding(start = 4.dp, top = 8.dp, bottom = 2.dp),
                    )
                }
                items(bucketAlerts.size, key = { bucketAlerts[it].id }) { index ->
                    val alert = bucketAlerts[index]
                    val elder = data.elder(alert.elderId) ?: return@items
                    val palette = colors.paletteFor(alert.severity)
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .background(if (alert.read) colors.surface else palette.tint)
                            .border(1.dp, colors.line, RoundedCornerShape(14.dp))
                            .careClickable {
                                onMarkRead(alert.id)
                                onOpenElder(alert.elderId)
                            }
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        Avatar(
                            initials = elder.initials,
                            size = 40.dp,
                            background = if (alert.read) colors.paper else palette.strong,
                            contentColor = if (alert.read) colors.inkSoft
                            else androidx.compose.ui.graphics.Color.White,
                        )
                        Column(Modifier.weight(1f)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                if (!alert.read) {
                                    Box(
                                        Modifier
                                            .padding(end = 6.dp)
                                            .size(6.dp)
                                            .clip(CircleShape)
                                            .background(palette.strong)
                                    )
                                }
                                Text(
                                    "${elder.name} (${elder.age})",
                                    style = CareTheme.type.cardName,
                                    color = colors.ink,
                                    modifier = Modifier.weight(1f),
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                TimeStamp(
                                    text = CareTime.listStamp(alert.occurredAt, now),
                                    color = colors.inkFaint,
                                )
                            }
                            Text(
                                alert.headline,
                                style = CareTheme.type.body.copy(
                                    fontWeight = if (alert.read) FontWeight.Normal else FontWeight.SemiBold,
                                ),
                                color = if (alert.read) colors.inkSoft else palette.dark,
                                modifier = Modifier.padding(top = 3.dp),
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis,
                            )
                            ClaimChip(
                                alert = alert,
                                currentWorkerId = data.worker.id,
                                modifier = Modifier.padding(top = 7.dp),
                            )
                        }
                    }
                }
            }
        }
    }
}
