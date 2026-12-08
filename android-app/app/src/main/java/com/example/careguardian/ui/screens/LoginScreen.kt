package com.example.careguardian.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.example.careguardian.ui.AuthState
import com.example.careguardian.ui.components.CareButton
import com.example.careguardian.ui.components.careClickable
import com.example.careguardian.ui.theme.CareTheme

/**
 * 담당자 로그인. 회원가입한 구글 계정으로 들어온다(처음이면 [onSignup] 으로 가입 화면).
 * 어르신 정보(이름·주소)를 다루므로 로그인 없이 볼 수 있는 화면은 두지 않는다.
 */
@Composable
fun LoginScreen(
    state: AuthState,
    onGoogleLogin: () -> Unit,
    onSignup: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    val signedOut = state as? AuthState.SignedOut
    val busy = signedOut?.busy == true

    Box(
        modifier
            .fillMaxSize()
            .background(colors.surface)
            .safeDrawingPadding()
            .padding(horizontal = 28.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            modifier = Modifier.fillMaxWidth(),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text("돌봄지킴이", style = CareTheme.type.screenTitle, color = colors.brandDark)
            Text(
                "담당 어르신의 이상 알림을 확인하고 대응합니다",
                style = CareTheme.type.body,
                color = colors.inkSoft,
                textAlign = TextAlign.Center,
            )

            if (state is AuthState.Checking) {
                Text(
                    "로그인 정보를 확인하고 있어요…",
                    style = CareTheme.type.meta,
                    color = colors.inkFaint,
                    modifier = Modifier.padding(top = 28.dp),
                )
                return@Column
            }

            CareButton(
                text = if (busy) "로그인하는 중…" else "Google 계정으로 로그인",
                onClick = onGoogleLogin,
                enabled = !busy,
                container = colors.brand,
                contentColor = Color.White,
                borderColor = null,
                textStyle = CareTheme.type.buttonLarge,
                contentPadding = androidx.compose.foundation.layout.PaddingValues(vertical = 15.dp),
                modifier = Modifier
                    .padding(top = 28.dp)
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
                "처음이신가요?  회원가입",
                style = CareTheme.type.bodyStrong,
                color = colors.brand,
                textAlign = TextAlign.Center,
                modifier = Modifier
                    .padding(top = 14.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .careClickable(enabled = !busy, onClick = onSignup)
                    .padding(horizontal = 14.dp, vertical = 10.dp),
            )
        }
    }
}
