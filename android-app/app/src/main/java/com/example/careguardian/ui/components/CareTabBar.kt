package com.example.careguardian.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.careguardian.R
import com.example.careguardian.ui.theme.CareTheme

enum class CareTab(val route: String, val label: String, val iconRes: Int) {
    HOME("home", "홈", R.drawable.ic_home),
    ALERTS("alerts", "알림", R.drawable.ic_bell),
    ELDERS("elders", "어르신", R.drawable.ic_person),
    SETTINGS("settings", "설정", R.drawable.ic_settings),
}

/** .tabbar — 목업의 하단 탭. 알림 탭에는 미확인 건수 배지가 붙는다. */
@Composable
fun CareTabBar(
    current: CareTab,
    unreadCount: Int,
    onSelect: (CareTab) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = CareTheme.colors
    Column(modifier.fillMaxWidth().background(colors.surface)) {
        Box(
            Modifier
                .fillMaxWidth()
                .height(1.dp)
                .background(colors.line)
        )
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 6.dp, vertical = 10.dp),
        ) {
            CareTab.entries.forEach { tab ->
                TabItem(
                    tab = tab,
                    selected = tab == current,
                    badgeCount = if (tab == CareTab.ALERTS) unreadCount else 0,
                    onClick = { onSelect(tab) },
                )
            }
        }
    }
}

@Composable
private fun RowScope.TabItem(
    tab: CareTab,
    selected: Boolean,
    badgeCount: Int,
    onClick: () -> Unit,
) {
    val colors = CareTheme.colors
    val tint = if (selected) colors.brand else colors.inkFaint
    Column(
        modifier = Modifier
            .weight(1f)
            .clip(androidx.compose.foundation.shape.RoundedCornerShape(12.dp))
            .careClickable(bounded = true, onClick = onClick)
            .padding(vertical = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Box {
            CareIcon(tab.iconRes, tint, Modifier.size(21.dp), contentDescription = tab.label)
            if (badgeCount > 0) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .offset(x = 8.dp, y = (-4).dp)
                        .size(if (badgeCount > 9) 18.dp else 14.dp)
                        .clip(CircleShape)
                        .background(colors.danger),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = if (badgeCount > 9) "9+" else badgeCount.toString(),
                        style = CareTheme.type.tabLabel.copy(
                            fontSize = CareTheme.type.tabLabel.fontSize * 0.82f,
                            fontWeight = FontWeight.ExtraBold,
                        ),
                        color = Color.White,
                    )
                }
            }
        }
        Text(
            text = tab.label,
            style = CareTheme.type.tabLabel,
            color = tint,
        )
    }
}
