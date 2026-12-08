package com.example.careguardian

import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.getValue
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.careguardian.ui.CareApp
import com.example.careguardian.ui.CareViewModel
import com.example.careguardian.ui.theme.CareGuardianTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // 시스템 바를 완전 투명으로 고정한다. 기본값은 일부 기기(MIUI 등)에서
        // 내비게이션 바에 밝은 스크림을 깔아, 119 화면의 어두운 배경 아래쪽에
        // 흰 띠가 남는다.
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT),
        )
        setContent {
            val viewModel: CareViewModel = viewModel()
            val settings by viewModel.settings.collectAsStateWithLifecycle()

            CareGuardianTheme(textScale = settings.textScale) {
                CareApp(viewModel)
            }
        }
    }
}
