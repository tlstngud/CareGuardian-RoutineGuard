package com.example.careguardian.ui.components

import androidx.annotation.DrawableRes
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.ripple
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.example.careguardian.data.Severity
import com.example.careguardian.ui.theme.CareColors
import com.example.careguardian.ui.theme.CareTheme

/** 위험도별 색 3종 세트 — 카드/배지/칩이 모두 같은 규칙을 쓴다. */
data class SeverityPalette(val strong: Color, val dark: Color, val tint: Color)

fun CareColors.paletteFor(severity: Severity): SeverityPalette = when (severity) {
    Severity.DANGER -> SeverityPalette(danger, dangerDark, dangerTint)
    Severity.WARN -> SeverityPalette(warn, warnDark, warnTint)
    Severity.SAFE -> SeverityPalette(safe, safe, safeTint)
}

@Composable
fun CareIcon(
    @DrawableRes id: Int,
    tint: Color,
    modifier: Modifier = Modifier,
    contentDescription: String? = null,
) {
    Icon(
        painter = painterResource(id),
        contentDescription = contentDescription,
        tint = tint,
        modifier = modifier,
    )
}

/** 이름 두 글자를 담는 사각 아바타 (.mcard .av / .d-profile .av) */
@Composable
fun Avatar(
    initials: String,
    size: Dp,
    background: Color,
    contentColor: Color,
    modifier: Modifier = Modifier,
    corner: Dp = 12.dp,
    textStyle: TextStyle = CareTheme.type.label,
) {
    Box(
        modifier = modifier
            .size(size)
            .clip(RoundedCornerShape(corner))
            .background(background),
        contentAlignment = Alignment.Center,
    ) {
        Text(text = initials, style = textStyle, color = contentColor, maxLines = 1)
    }
}

/**
 * 목업의 `.pulse` — 미처리 긴급 카드에서만 쓴다.
 * 화면에 빨간 점이 여러 개 뛰면 오히려 우선순위가 무너지므로 남용하지 않는다.
 */
@Composable
fun PulseDot(color: Color, modifier: Modifier = Modifier, dotSize: Dp = 6.dp) {
    val transition = rememberInfiniteTransition(label = "pulse")
    val progress by transition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(1400, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "pulse-progress",
    )
    Canvas(modifier = modifier.size(dotSize)) {
        val radius = dotSize.toPx() / 2f
        val ringProgress = (progress / 0.7f).coerceAtMost(1f)
        drawCircle(
            color = color.copy(alpha = 0.5f * (1f - ringProgress)),
            radius = radius + 6.dp.toPx() * ringProgress,
            center = center,
        )
        drawCircle(color = color, radius = radius, center = center)
    }
}

/** 점선 테두리 (.claim-btn 의 비활성 상태) */
fun Modifier.dashedBorder(
    color: Color,
    width: Dp,
    cornerRadius: Dp,
    dash: Dp = 6.dp,
    gap: Dp = 5.dp,
): Modifier = drawBehind {
    val strokeWidth = width.toPx()
    drawRoundRect(
        color = color,
        topLeft = Offset(strokeWidth / 2f, strokeWidth / 2f),
        size = Size(size.width - strokeWidth, size.height - strokeWidth),
        cornerRadius = CornerRadius(cornerRadius.toPx()),
        style = Stroke(
            width = strokeWidth,
            pathEffect = PathEffect.dashPathEffect(floatArrayOf(dash.toPx(), gap.toPx()), 0f),
        ),
    )
}

/** 리플만 있는 클릭 (배경 사각형이 생기지 않게) */
@Composable
fun Modifier.careClickable(
    enabled: Boolean = true,
    bounded: Boolean = true,
    onClick: () -> Unit,
): Modifier {
    val interaction = androidx.compose.runtime.remember { MutableInteractionSource() }
    val brand = CareTheme.colors.brand
    val indication = androidx.compose.runtime.remember(brand, bounded) {
        ripple(bounded = bounded, color = brand)
    }
    return this.clickable(
        interactionSource = interaction,
        indication = indication,
        enabled = enabled,
        onClick = onClick,
    )
}

/** .badge / .wbadge — "긴급 · 미기상 감지" */
@Composable
fun SeverityBadge(
    severity: Severity,
    text: String,
    modifier: Modifier = Modifier,
) {
    val palette = CareTheme.colors.paletteFor(severity)
    val filled = severity == Severity.DANGER
    Text(
        text = text,
        style = CareTheme.type.label,
        color = if (filled) Color.White else palette.dark,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
        modifier = modifier
            .clip(CircleShape)
            .background(if (filled) palette.strong else palette.tint)
            .padding(horizontal = 10.dp, vertical = 5.dp),
    )
}

/** 작은 알약형 칩 (아이콘 + 라벨) */
@Composable
fun PillChip(
    text: String,
    background: Color,
    contentColor: Color,
    modifier: Modifier = Modifier,
    borderColor: Color? = null,
    @DrawableRes iconRes: Int? = null,
    style: TextStyle = CareTheme.type.chipLabel,
) {
    Row(
        modifier = modifier
            .clip(CircleShape)
            .background(background)
            .then(
                if (borderColor != null) Modifier.border(1.dp, borderColor, CircleShape)
                else Modifier
            )
            .padding(horizontal = 9.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        if (iconRes != null) {
            CareIcon(iconRes, contentColor, Modifier.size(11.dp))
        }
        Text(text = text, style = style, color = contentColor, maxLines = 1)
    }
}

/**
 * 목업의 .act-btn / .dbtn 계열 버튼.
 * Material 기본 버튼 대신 직접 그려서 라운드·굵기·색을 목업과 정확히 맞춘다.
 */
@Composable
fun CareButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    @DrawableRes iconRes: Int? = null,
    container: Color = CareTheme.colors.paper,
    contentColor: Color = CareTheme.colors.ink,
    borderColor: Color? = CareTheme.colors.line,
    textStyle: TextStyle = CareTheme.type.button,
    corner: Dp = 12.dp,
    contentPadding: PaddingValues = PaddingValues(horizontal = 8.dp, vertical = 13.dp),
    enabled: Boolean = true,
    iconSize: Dp = 16.dp,
) {
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(corner))
            .background(if (enabled) container else container.copy(alpha = 0.5f))
            .then(
                if (borderColor != null) {
                    Modifier.border(1.dp, borderColor, RoundedCornerShape(corner))
                } else Modifier
            )
            .careClickable(enabled = enabled, onClick = onClick)
            .padding(contentPadding)
            .defaultMinSize(minHeight = 20.dp),
        horizontalArrangement = Arrangement.spacedBy(7.dp, Alignment.CenterHorizontally),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (iconRes != null) {
            CareIcon(iconRes, if (enabled) contentColor else contentColor.copy(alpha = 0.5f), Modifier.size(iconSize))
        }
        Text(
            text = text,
            style = textStyle,
            color = if (enabled) contentColor else contentColor.copy(alpha = 0.5f),
            maxLines = 1,
        )
    }
}

@Composable
fun RowScope.CareButtonCell(
    text: String,
    onClick: () -> Unit,
    @DrawableRes iconRes: Int? = null,
    container: Color = CareTheme.colors.paper,
    contentColor: Color = CareTheme.colors.ink,
    borderColor: Color? = CareTheme.colors.line,
    enabled: Boolean = true,
) = CareButton(
    text = text,
    onClick = onClick,
    modifier = Modifier.weight(1f),
    iconRes = iconRes,
    container = container,
    contentColor = contentColor,
    borderColor = borderColor,
    enabled = enabled,
)
