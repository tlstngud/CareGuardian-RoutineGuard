package com.example.careguardian.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.remember
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

/**
 * 목업은 라이트 팔레트 하나만 정의한다. 다크 팔레트를 임의로 만들어내면
 * 위험도(빨강)·주의(주황)·정상(초록)의 대비 관계가 흔들리므로, 시스템 다크모드와
 * 무관하게 라이트 팔레트를 고정해 색 신호의 일관성을 지킨다.
 */
private fun materialSchemeFrom(c: CareColors) = lightColorScheme(
    primary = c.brand,
    onPrimary = Color.White,
    primaryContainer = c.brandTint,
    onPrimaryContainer = c.brandDark,
    secondary = c.safe,
    onSecondary = Color.White,
    secondaryContainer = c.safeTint,
    onSecondaryContainer = c.safe,
    tertiary = c.warn,
    onTertiary = Color.White,
    tertiaryContainer = c.warnTint,
    onTertiaryContainer = c.warnDark,
    error = c.danger,
    onError = Color.White,
    errorContainer = c.dangerTint,
    onErrorContainer = c.dangerDark,
    background = c.surface,
    onBackground = c.ink,
    surface = c.surface,
    onSurface = c.ink,
    surfaceVariant = c.paper,
    onSurfaceVariant = c.inkSoft,
    surfaceContainerLow = c.surface,
    surfaceContainer = c.surface,
    surfaceContainerHigh = c.surface,
    surfaceContainerHighest = c.paper,
    outline = c.lineStrong,
    outlineVariant = c.line,
    scrim = Color(0xFF0E1613),
)

private val CareShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp),
    small = RoundedCornerShape(10.dp),
    medium = RoundedCornerShape(12.dp),
    large = RoundedCornerShape(14.dp),
    extraLarge = RoundedCornerShape(20.dp),
)

@Composable
fun CareGuardianTheme(
    textScale: TextScale = TextScale.LARGE,
    content: @Composable () -> Unit,
) {
    val colors = remember { CareColors() }
    val typography = remember(textScale) { careTypography(textScale.factor) }

    CompositionLocalProvider(
        LocalCareColors provides colors,
        LocalCareTypography provides typography,
    ) {
        MaterialTheme(
            colorScheme = materialSchemeFrom(colors),
            shapes = CareShapes,
        ) {
            CompositionLocalProvider(
                LocalTextStyle provides typography.body.copy(color = colors.ink),
                content = content,
            )
        }
    }
}

/** 짧게 쓰기 위한 접근자 — `CareTheme.colors.danger` */
object CareTheme {
    val colors: CareColors
        @Composable @ReadOnlyComposable get() = LocalCareColors.current
    val type: CareTypography
        @Composable @ReadOnlyComposable get() = LocalCareTypography.current
}
