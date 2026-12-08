package com.example.careguardian.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.careguardian.data.CareTime
import com.example.careguardian.data.LogEntry
import com.example.careguardian.ui.theme.CareTheme

/** .log-list — 실시간 활동 로그 타임라인 */
@Composable
fun LogTimeline(
    entries: List<LogEntry>,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    Column(modifier.fillMaxWidth()) {
        entries.forEachIndexed { index, entry ->
            val isLast = index == entries.lastIndex
            Row(Modifier.fillMaxWidth()) {
                Text(
                    text = CareTime.clock(entry.at),
                    style = CareTheme.type.monoSmall,
                    color = colors.inkFaint,
                    modifier = Modifier
                        .width(46.dp)
                        .padding(top = 8.dp),
                )
                Column(
                    modifier = Modifier.width(16.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Box(
                        Modifier
                            .padding(top = 10.dp)
                            .size(7.dp)
                            .clip(CircleShape)
                            .background(if (entry.critical) colors.danger else colors.lineStrong)
                    )
                    if (!isLast) {
                        Box(
                            Modifier
                                .padding(top = 2.dp)
                                .width(1.dp)
                                .height(34.dp)
                                .background(colors.line)
                        )
                    }
                }
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .padding(start = 2.dp, top = 7.dp, bottom = if (isLast) 0.dp else 7.dp),
                    verticalArrangement = Arrangement.spacedBy(1.dp),
                ) {
                    Text(
                        text = entry.title,
                        style = CareTheme.type.body.copy(
                            fontWeight = if (entry.critical) FontWeight.SemiBold else FontWeight.Normal,
                        ),
                        color = if (entry.critical) colors.dangerDark else colors.ink,
                    )
                    Text(
                        text = entry.subtitle,
                        style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
                        color = colors.inkFaint,
                    )
                }
            }
        }
    }
}
