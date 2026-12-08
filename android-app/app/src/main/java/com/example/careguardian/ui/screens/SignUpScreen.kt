package com.example.careguardian.ui.screens

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.example.careguardian.data.Center
import com.example.careguardian.ui.AuthState
import com.example.careguardian.ui.components.CareButton
import com.example.careguardian.ui.components.careClickable
import com.example.careguardian.ui.theme.CareTheme

/**
 * 회원가입. 소속 센터를 고르고 구글 계정으로 가입한다. 가입하면 바로 로그인된다.
 * 센터마다 담당 어르신이 다르므로, 가입한 센터의 어르신만 보인다.
 */
@Composable
fun SignUpScreen(
    state: AuthState,
    centers: List<Center>,
    onSignup: (centerId: String, name: String) -> Unit,
    onBackToLogin: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    val signedOut = state as? AuthState.SignedOut
    val busy = signedOut?.busy == true
    var name by rememberSaveable { mutableStateOf("") }
    var centerId by rememberSaveable { mutableStateOf<String?>(null) }

    BackHandler(enabled = !busy, onBack = onBackToLogin)

    Box(
        modifier
            .fillMaxSize()
            .background(colors.surface)
            .safeDrawingPadding()
            .verticalScroll(rememberScrollState())
            .padding(start = 28.dp, end = 28.dp, top = 40.dp, bottom = 24.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            modifier = Modifier.fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text("회원가입", style = CareTheme.type.screenTitle, color = colors.brandDark)
            Text(
                "소속 센터를 고르고 구글 계정으로 가입해요",
                style = CareTheme.type.body,
                color = colors.inkSoft,
            )

            Text(
                "이름",
                style = CareTheme.type.label,
                color = colors.inkSoft,
                modifier = Modifier.padding(top = 18.dp),
            )
            OutlinedTextField(
                value = name,
                onValueChange = { name = it.take(30) },
                modifier = Modifier.fillMaxWidth(),
                enabled = !busy,
                singleLine = true,
                placeholder = {
                    Text("비워 두면 구글 계정 이름을 써요", style = CareTheme.type.body, color = colors.inkFaint)
                },
                textStyle = CareTheme.type.body.copy(color = colors.ink),
                shape = RoundedCornerShape(12.dp),
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                colors = TextFieldDefaults.colors(
                    focusedContainerColor = colors.surface,
                    unfocusedContainerColor = colors.surface,
                    disabledContainerColor = colors.paper,
                    focusedIndicatorColor = colors.brand,
                    unfocusedIndicatorColor = colors.line,
                ),
            )

            Text(
                "소속 센터",
                style = CareTheme.type.label,
                color = colors.inkSoft,
                modifier = Modifier.padding(top = 14.dp),
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                centers.forEach { c ->
                    CenterChoice(
                        center = c,
                        selected = centerId == c.id,
                        enabled = !busy,
                        onClick = { centerId = c.id },
                        modifier = Modifier.weight(1f),
                    )
                }
            }
            Text(
                "가입한 센터의 어르신만 보여요",
                style = CareTheme.type.meta,
                color = colors.inkFaint,
            )

            CareButton(
                text = when {
                    busy -> "가입하는 중…"
                    centerId == null -> "센터를 먼저 골라 주세요"
                    else -> "Google 계정으로 가입하기"
                },
                onClick = { centerId?.let { onSignup(it, name) } },
                enabled = !busy && centerId != null,
                container = colors.brand,
                contentColor = Color.White,
                borderColor = null,
                textStyle = CareTheme.type.buttonLarge,
                contentPadding = PaddingValues(vertical = 15.dp),
                modifier = Modifier
                    .padding(top = 18.dp)
                    .fillMaxWidth(),
            )

            signedOut?.error?.let { message ->
                Text(
                    message,
                    style = CareTheme.type.bodyStrong,
                    color = colors.dangerDark,
                    textAlign = TextAlign.Center,
                    modifier = Modifier
                        .padding(top = 6.dp)
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .background(colors.dangerTint)
                        .padding(12.dp),
                )
            }

            Text(
                "이미 가입했어요  ·  로그인",
                style = CareTheme.type.bodyStrong,
                color = colors.brand,
                textAlign = TextAlign.Center,
                modifier = Modifier
                    .align(Alignment.CenterHorizontally)
                    .padding(top = 8.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .careClickable(enabled = !busy, onClick = onBackToLogin)
                    .padding(horizontal = 14.dp, vertical = 10.dp),
            )
        }
    }
}

@Composable
private fun CenterChoice(
    center: Center,
    selected: Boolean,
    enabled: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    val shape = RoundedCornerShape(12.dp)
    Column(
        modifier = modifier
            .height(64.dp)
            .clip(shape)
            .background(if (selected) colors.brand else colors.paper)
            .border(1.dp, if (selected) colors.brand else colors.line, shape)
            .careClickable(enabled = enabled, onClick = onClick),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        // "A센터" → 큰 글자 A + 작은 글자 센터
        val letter = center.name.removeSuffix("센터").ifBlank { center.id }
        Text(
            letter,
            style = CareTheme.type.chipNumber,
            color = if (selected) Color.White else colors.ink,
        )
        Text(
            "센터",
            style = CareTheme.type.chipCaption,
            color = if (selected) Color.White.copy(alpha = 0.85f) else colors.inkSoft,
        )
    }
}
