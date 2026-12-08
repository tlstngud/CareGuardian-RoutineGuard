package com.example.careguardian.ui.theme

import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.LineHeightStyle
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp

/**
 * 사용자가 설정에서 고르는 글자 크기 단계.
 * 피드백 2번("글자가 작다")이 설계 기조라, 기본값부터 이미 키운 상태이고
 * 여기서 한 단계 더 키울 수 있다.
 */
enum class TextScale(val label: String, val factor: Float, val hint: String) {
    NORMAL("보통", 1.0f, "기본 크기"),
    LARGE("크게", 1.15f, "권장 · 현장에서 보기 편함"),
    XLARGE("아주 크게", 1.32f, "글자가 가장 큼");

    companion object {
        fun fromKey(key: String?): TextScale = entries.firstOrNull { it.name == key } ?: LARGE
    }
}

/**
 * 목업의 px 값을 그대로 sp 로 옮긴 타이포 스케일.
 * (목업 폰 프레임이 375px = 375dp 기준이라 1:1 로 대응된다)
 */
@Immutable
data class CareTypography(
    val screenTitle: TextStyle,     // .app-head .title  20px/700
    val sectionTitle: TextStyle,    // .d-profile h2     17px/700
    val cardName: TextStyle,        // .mcard .nm        15px/700
    val alertHeadline: TextStyle,   // .alert-box .big   15px/800
    val body: TextStyle,            // 13px
    val bodyStrong: TextStyle,      // 13px/600
    val meta: TextStyle,            // .meta             13px
    val label: TextStyle,           // 12.5px/600~700
    val chipLabel: TextStyle,       // .claim-chip       11.5px/700
    val chipNumber: TextStyle,      // .sum-chip .n      18px/800
    val chipCaption: TextStyle,     // .sum-chip .l      11.5px/700
    val tabLabel: TextStyle,        // .tab              11px/600
    val mono: TextStyle,            // --mono            12.5px
    val monoSmall: TextStyle,       // .log-item .lt     12px
    val panelTitle: TextStyle,      // .mpanel-title h3  13.5px/700
    val button: TextStyle,          // .act-btn          13.5px/700
    val buttonLarge: TextStyle,     // .act-btn.emergency 14.5px/700
)

private fun sp(value: Float, scale: Float): TextUnit = (value * scale).sp

private val Sans = FontFamily.Default
private val Mono = FontFamily.Monospace

/** 줄 간격이 한글에서 위로 쏠리지 않게 균등 배분 */
private val EvenLineHeight = LineHeightStyle(
    alignment = LineHeightStyle.Alignment.Center,
    trim = LineHeightStyle.Trim.None,
)

fun careTypography(scale: Float = 1f): CareTypography {
    fun style(
        size: Float,
        weight: FontWeight,
        family: FontFamily = Sans,
        lineHeightEm: Float = 1.45f,
    ) = TextStyle(
        fontFamily = family,
        fontWeight = weight,
        fontSize = sp(size, scale),
        lineHeight = sp(size * lineHeightEm, scale),
        lineHeightStyle = EvenLineHeight,
        letterSpacing = (-0.01).em,
    )

    return CareTypography(
        screenTitle = style(20f, FontWeight.Bold, lineHeightEm = 1.3f),
        sectionTitle = style(17f, FontWeight.Bold, lineHeightEm = 1.3f),
        cardName = style(15f, FontWeight.Bold, lineHeightEm = 1.3f),
        alertHeadline = style(15f, FontWeight.ExtraBold, lineHeightEm = 1.4f),
        body = style(13f, FontWeight.Normal),
        bodyStrong = style(13f, FontWeight.SemiBold),
        meta = style(13f, FontWeight.Normal),
        label = style(12.5f, FontWeight.SemiBold),
        chipLabel = style(11.5f, FontWeight.Bold, lineHeightEm = 1.3f),
        chipNumber = style(18f, FontWeight.ExtraBold, lineHeightEm = 1.2f),
        chipCaption = style(11.5f, FontWeight.Bold, lineHeightEm = 1.2f),
        tabLabel = style(11f, FontWeight.SemiBold, lineHeightEm = 1.2f),
        mono = style(12.5f, FontWeight.Bold, family = Mono, lineHeightEm = 1.3f),
        monoSmall = style(12f, FontWeight.Normal, family = Mono, lineHeightEm = 1.3f),
        panelTitle = style(13.5f, FontWeight.Bold, lineHeightEm = 1.3f),
        button = style(13.5f, FontWeight.Bold, lineHeightEm = 1.25f),
        buttonLarge = style(14.5f, FontWeight.Bold, lineHeightEm = 1.25f),
    )
}

val LocalCareTypography = staticCompositionLocalOf { careTypography() }
