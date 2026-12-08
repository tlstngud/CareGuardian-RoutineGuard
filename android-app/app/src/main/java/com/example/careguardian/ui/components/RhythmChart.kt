package com.example.careguardian.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.example.careguardian.data.WakeSample
import com.example.careguardian.data.formatMinutes
import com.example.careguardian.ui.theme.CareTheme
import kotlin.math.roundToInt

/**
 * .rhythm — 최근 7일 기상 패턴.
 *
 * 막대가 높을수록 이른 기상. 오늘 칸이 미감지면 목업처럼 빨간 트랙 + "미감지" 로 바뀐다.
 * 이 패널은 기본 접힘 상태로 두어(피드백 5번) 판단 문장이 먼저 읽히게 한다.
 */
@Composable
fun RhythmChart(
    samples: List<WakeSample>,
    usualWakeMinutes: Int,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    // 평소 기상 ±45분을 막대 눈금의 위/아래 끝으로 삼는다.
    // (범위를 넓게 잡으면 며칠치 막대가 모두 같은 높이로 보여 패턴을 읽을 수 없다)
    val windowStart = usualWakeMinutes - 45
    val windowEnd = usualWakeMinutes + 45

    Column(modifier.fillMaxWidth()) {
        Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
            samples.forEach { sample ->
                Column(
                    modifier = Modifier.weight(1f),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    val missing = sample.wakeMinutes == null
                    val highlightMissing = missing && sample.isToday
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(60.dp)
                            .clip(RoundedCornerShape(6.dp))
                            .background(if (highlightMissing) colors.dangerTint else colors.paper),
                        contentAlignment = Alignment.Center,
                    ) {
                        if (highlightMissing) {
                            Text(
                                text = "미감지",
                                style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.ExtraBold),
                                color = colors.danger,
                                textAlign = TextAlign.Center,
                            )
                        } else if (!missing) {
                            val ratio = ((windowEnd - sample.wakeMinutes!!).toFloat() /
                                (windowEnd - windowStart)).coerceIn(0.12f, 1f)
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .drawBehind {
                                        val fillHeight = size.height * ratio
                                        val top = size.height - fillHeight
                                        drawRect(
                                            color = colors.brandTint,
                                            topLeft = Offset(0f, top),
                                            size = androidx.compose.ui.geometry.Size(size.width, fillHeight),
                                        )
                                        drawRect(
                                            color = colors.brand,
                                            topLeft = Offset(0f, top),
                                            size = androidx.compose.ui.geometry.Size(size.width, 2.dp.toPx()),
                                        )
                                    }
                            )
                        }
                    }
                    Text(
                        text = sample.dayLabel,
                        style = CareTheme.type.chipCaption.copy(
                            fontWeight = if (sample.isToday) FontWeight.Bold else FontWeight.SemiBold,
                        ),
                        color = when {
                            highlightMissing -> colors.dangerDark
                            sample.isToday -> colors.ink
                            else -> colors.inkFaint
                        },
                        maxLines = 1,
                    )
                }
            }
        }

        val detected = samples.mapNotNull { it.wakeMinutes }
        val average = if (detected.isEmpty()) usualWakeMinutes else detected.average().roundToInt()
        Text(
            text = "막대가 높을수록 이른 기상 · 최근 평균 ${formatMinutes(average)}",
            style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
            color = colors.inkFaint,
            modifier = Modifier.padding(top = 10.dp),
        )
    }
}
