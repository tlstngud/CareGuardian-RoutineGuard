package com.example.careguardian.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SheetState
import androidx.compose.material3.Text
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import com.example.careguardian.R
import com.example.careguardian.data.Elder
import com.example.careguardian.data.VisitOutcome
import com.example.careguardian.ui.components.Avatar
import com.example.careguardian.ui.components.CareButton
import com.example.careguardian.ui.components.CareIcon
import com.example.careguardian.ui.components.careClickable
import com.example.careguardian.ui.theme.CareTheme

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun CareSheet(
    sheetState: SheetState,
    onDismiss: () -> Unit,
    content: @Composable () -> Unit,
) {
    val colors = CareTheme.colors
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = colors.surface,
        contentColor = colors.ink,
        scrimColor = Color(0xFF0E1613).copy(alpha = 0.45f),
        shape = RoundedCornerShape(topStart = 20.dp, topEnd = 20.dp),
        dragHandle = {
            Box(
                Modifier
                    .padding(top = 12.dp, bottom = 4.dp)
                    .size(width = 36.dp, height = 4.dp)
                    .clip(CircleShape)
                    .background(colors.lineStrong)
            )
        },
        content = { content() },
    )
}

/**
 * 3 · 전화 걸기 확인 (피드백 3번)
 *
 * 목록에서 옆 사람을 잘못 눌러도 여기서 이름·호실을 다시 확인하게 된다.
 * "전화 걸기"를 눌러야 다이얼러가 열린다.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun CallConfirmSheet(
    elder: Elder,
    targetName: String,
    targetRelation: String?,
    phone: String,
    sheetState: SheetState,
    onDismiss: () -> Unit,
    onCall: () -> Unit,
) {
    val colors = CareTheme.colors
    CareSheet(sheetState, onDismiss) {
        Column(
            Modifier
                .padding(start = 20.dp, end = 20.dp, top = 10.dp, bottom = 26.dp)
                .navigationBarsPadding()
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Avatar(
                    initials = targetName.take(2),
                    size = 38.dp,
                    background = colors.dangerTint,
                    contentColor = colors.dangerDark,
                    corner = 10.dp,
                )
                Column {
                    Text(
                        text = if (targetRelation != null) "$targetName ($targetRelation)"
                        else "${elder.name}님 (${elder.age})",
                        style = CareTheme.type.sectionTitle.copy(fontWeight = FontWeight.Bold),
                        color = colors.ink,
                    )
                    Text(
                        text = phone,
                        style = CareTheme.type.mono,
                        color = colors.inkSoft,
                    )
                }
            }
            Text(
                text = if (targetRelation != null) {
                    "${elder.name} 어르신의 보호자 ${targetName}님께 전화를 거시겠어요?"
                } else {
                    "${elder.address} 어르신께 전화를 거시겠어요? 이름을 다시 한 번 확인해주세요."
                },
                style = CareTheme.type.body,
                color = colors.inkSoft,
                modifier = Modifier.padding(top = 14.dp, bottom = 20.dp),
            )
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                CareButton(
                    text = "취소",
                    onClick = onDismiss,
                    modifier = Modifier.weight(1f),
                )
                CareButton(
                    text = "전화 걸기",
                    onClick = onCall,
                    modifier = Modifier.weight(1f),
                    iconRes = R.drawable.ic_phone,
                    container = colors.brand,
                    contentColor = Color.White,
                    borderColor = colors.brand,
                )
            }
        }
    }
}

/**
 * 방문 등록 — 현장에서 확인한 결과를 남기고, 필요하면 알림을 완료 처리한다.
 * 완료 처리를 같이 두어 "처리했는데 목록에 계속 남아 있는" 상황을 막는다.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VisitLogSheet(
    elder: Elder,
    hasOpenAlert: Boolean,
    sheetState: SheetState,
    onDismiss: () -> Unit,
    onSubmit: (VisitOutcome, String, Boolean) -> Unit,
) {
    val colors = CareTheme.colors
    var outcome by remember { mutableStateOf(VisitOutcome.SAFE_CONFIRMED) }
    var note by remember { mutableStateOf("") }
    var closeAlert by remember { mutableStateOf(hasOpenAlert) }

    CareSheet(sheetState, onDismiss) {
        Column(
            Modifier
                .padding(start = 20.dp, end = 20.dp, top = 10.dp, bottom = 26.dp)
                .navigationBarsPadding()
                .imePadding()
        ) {
            Text(
                text = "${elder.name}님 방문·확인 기록",
                style = CareTheme.type.sectionTitle,
                color = colors.ink,
            )
            Text(
                text = "${elder.address} · 확인한 결과를 남겨 주세요",
                style = CareTheme.type.body,
                color = colors.inkSoft,
                modifier = Modifier.padding(top = 4.dp, bottom = 14.dp),
            )

            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                VisitOutcome.entries.forEach { option ->
                    OutcomeRow(
                        outcome = option,
                        selected = outcome == option,
                        onSelect = { outcome = option },
                    )
                }
            }

            OutlinedTextField(
                value = note,
                onValueChange = { note = it },
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 14.dp),
                placeholder = {
                    Text("메모 (선택)", style = CareTheme.type.body, color = colors.inkFaint)
                },
                textStyle = CareTheme.type.body.copy(color = colors.ink),
                shape = RoundedCornerShape(12.dp),
                minLines = 2,
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                colors = TextFieldDefaults.colors(
                    focusedContainerColor = colors.surface,
                    unfocusedContainerColor = colors.surface,
                    focusedIndicatorColor = colors.brand,
                    unfocusedIndicatorColor = colors.line,
                ),
            )

            if (hasOpenAlert) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 12.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(if (closeAlert) colors.brandTint else colors.paper)
                        .careClickable { closeAlert = !closeAlert }
                        .padding(horizontal = 14.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Box(
                        Modifier
                            .size(20.dp)
                            .clip(RoundedCornerShape(6.dp))
                            .background(if (closeAlert) colors.brand else colors.surface)
                            .border(
                                1.dp,
                                if (closeAlert) colors.brand else colors.lineStrong,
                                RoundedCornerShape(6.dp),
                            ),
                        contentAlignment = Alignment.Center,
                    ) {
                        if (closeAlert) {
                            CareIcon(R.drawable.ic_check, Color.White, Modifier.size(12.dp))
                        }
                    }
                    Text(
                        text = "이 알림을 완료 처리하기",
                        style = CareTheme.type.bodyStrong,
                        color = if (closeAlert) colors.brandDark else colors.inkSoft,
                    )
                }
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier.padding(top = 18.dp),
            ) {
                CareButton(text = "취소", onClick = onDismiss, modifier = Modifier.weight(1f))
                CareButton(
                    text = "기록 저장",
                    onClick = { onSubmit(outcome, note.trim(), closeAlert) },
                    modifier = Modifier.weight(1f),
                    iconRes = R.drawable.ic_check,
                    container = colors.brand,
                    contentColor = Color.White,
                    borderColor = colors.brand,
                )
            }
        }
    }
}

@Composable
private fun OutcomeRow(
    outcome: VisitOutcome,
    selected: Boolean,
    onSelect: () -> Unit,
) {
    val colors = CareTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(if (selected) colors.brandTint else colors.paper)
            .border(
                1.dp,
                if (selected) colors.brand else Color.Transparent,
                RoundedCornerShape(12.dp),
            )
            .careClickable(onClick = onSelect)
            .padding(horizontal = 14.dp, vertical = 11.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Box(
            Modifier
                .size(18.dp)
                .clip(CircleShape)
                .background(if (selected) colors.brand else colors.surface)
                .border(1.dp, if (selected) colors.brand else colors.lineStrong, CircleShape),
            contentAlignment = Alignment.Center,
        ) {
            if (selected) CareIcon(R.drawable.ic_check, Color.White, Modifier.size(10.dp))
        }
        Column(Modifier.weight(1f)) {
            Text(
                outcome.label,
                style = CareTheme.type.bodyStrong,
                color = if (selected) colors.brandDark else colors.ink,
            )
            Text(
                outcome.description,
                style = CareTheme.type.chipCaption.copy(fontWeight = FontWeight.Normal),
                color = colors.inkFaint,
            )
        }
    }
}

/** 다른 담당자가 이미 잡고 있을 때 이어받기 확인 (중복 출동 방지) */
@Composable
fun TakeOverDialog(
    holderName: String,
    onConfirm: () -> Unit,
    onDismiss: () -> Unit,
) {
    val colors = CareTheme.colors
    androidx.compose.material3.AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = colors.surface,
        shape = RoundedCornerShape(16.dp),
        title = {
            Text("이미 ${holderName}님이 처리 중이에요", style = CareTheme.type.sectionTitle, color = colors.ink)
        },
        text = {
            Text(
                "두 사람이 같이 출동하지 않도록, 이어받기 전에 ${holderName}님과 먼저 상황을 확인해 주세요.",
                style = CareTheme.type.body,
                color = colors.inkSoft,
            )
        },
        confirmButton = {
            CareButton(
                text = "이어받기",
                onClick = onConfirm,
                container = colors.brand,
                contentColor = Color.White,
                borderColor = colors.brand,
            )
        },
        dismissButton = {
            CareButton(text = "취소", onClick = onDismiss)
        },
    )
}
