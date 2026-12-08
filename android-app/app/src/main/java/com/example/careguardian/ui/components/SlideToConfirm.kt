package com.example.careguardian.ui.components

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.Orientation
import androidx.compose.foundation.gestures.draggable
import androidx.compose.foundation.gestures.rememberDraggableState
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import com.example.careguardian.R
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

/**
 * 피드백 1번 — 119 오작동 방지의 핵심 컴포넌트.
 *
 * 이동 중 화면을 스치는 정도로는 절대 접수되지 않고, 손잡이를 트랙 끝까지(95% 이상)
 * 의도적으로 밀어야만 [onConfirm] 이 호출된다. 손을 놓으면 원위치로 되돌아온다.
 */
@Composable
fun SlideToConfirm(
    hint: String,
    onConfirm: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    trackColor: Color = Color.White.copy(alpha = 0.15f),
    thumbColor: Color = Color.White,
    hintColor: Color = Color.White.copy(alpha = 0.75f),
    thumbIconColor: Color = Color(0xFF7A2323),
) {
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()

    val trackHeight = 56.dp
    val thumbSize = 48.dp
    val edgePadding = 4.dp

    var maxOffset by remember { mutableFloatStateOf(0f) }
    val offset = remember { Animatable(0f) }
    var confirmed by remember { androidx.compose.runtime.mutableStateOf(false) }

    // 비활성으로 바뀌면 손잡이를 원위치로
    LaunchedEffect(enabled) {
        if (!enabled && !confirmed) offset.animateTo(0f, tween(200))
    }

    val progress = if (maxOffset > 0f) (offset.value / maxOffset).coerceIn(0f, 1f) else 0f

    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(trackHeight)
            .clip(RoundedCornerShape(trackHeight / 2))
            .background(trackColor)
            .onSizeChanged { size ->
                val thumbPx = with(density) { thumbSize.toPx() }
                val padPx = with(density) { edgePadding.toPx() }
                maxOffset = (size.width - thumbPx - padPx * 2).coerceAtLeast(0f)
            },
        contentAlignment = Alignment.CenterStart,
    ) {
        Text(
            text = hint,
            style = com.example.careguardian.ui.theme.CareTheme.type.button,
            color = hintColor,
            modifier = Modifier
                .fillMaxWidth()
                .alpha(1f - progress)
                .padding(horizontal = thumbSize + edgePadding),
            textAlign = androidx.compose.ui.text.style.TextAlign.Center,
        )

        Box(
            modifier = Modifier
                .offset { IntOffset(offset.value.roundToInt(), 0) }
                .padding(start = edgePadding)
                .size(thumbSize)
                .clip(CircleShape)
                .background(thumbColor)
                .semantics { contentDescription = hint }
                .draggable(
                    orientation = Orientation.Horizontal,
                    enabled = enabled && !confirmed,
                    state = rememberDraggableState { delta ->
                        scope.launch {
                            offset.snapTo((offset.value + delta).coerceIn(0f, maxOffset))
                        }
                    },
                    onDragStopped = {
                        if (maxOffset > 0f && offset.value >= maxOffset * 0.95f) {
                            confirmed = true
                            offset.animateTo(maxOffset, tween(120))
                            onConfirm()
                        } else {
                            offset.animateTo(
                                targetValue = 0f,
                                animationSpec = spring(dampingRatio = Spring.DampingRatioMediumBouncy),
                            )
                        }
                    },
                ),
            contentAlignment = Alignment.Center,
        ) {
            CareIcon(
                id = if (progress > 0.95f) R.drawable.ic_check else R.drawable.ic_chevron_right,
                tint = thumbIconColor,
                modifier = Modifier.size(20.dp),
            )
        }
    }
}
