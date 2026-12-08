package com.example.careguardian.ui.theme

import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color

/**
 * 목업 v2 의 CSS 커스텀 프로퍼티(:root)를 그대로 옮긴 팔레트.
 * 값 하나하나가 목업과 1:1 로 대응하므로 임의로 바꾸지 않는다.
 */
@Immutable
data class CareColors(
    val ink: Color = Color(0xFF16241F),
    val inkSoft: Color = Color(0xFF4B5A54),
    val inkFaint: Color = Color(0xFF7C887F),

    val paper: Color = Color(0xFFF1F5F2),
    val surface: Color = Color(0xFFFFFFFF),
    val line: Color = Color(0xFFDCE4DF),
    val lineStrong: Color = Color(0xFFC3CFC8),

    val brand: Color = Color(0xFF1F6F5C),
    val brandDark: Color = Color(0xFF134539),
    val brandTint: Color = Color(0xFFE1EFE9),

    val danger: Color = Color(0xFFC63F3F),
    val dangerDark: Color = Color(0xFF7A2323),
    val dangerTint: Color = Color(0xFFFBE7E7),

    val warn: Color = Color(0xFFC97A1F),
    val warnDark: Color = Color(0xFF7A4A0F),
    val warnTint: Color = Color(0xFFFBEFDD),

    val safe: Color = Color(0xFF4C7A5B),
    val safeTint: Color = Color(0xFFE7F0EA),

    /** body 배경 (#E7ECE8) — 폰 프레임 바깥 톤 */
    val appBackground: Color = Color(0xFFE7ECE8),
)

val LocalCareColors = staticCompositionLocalOf { CareColors() }
