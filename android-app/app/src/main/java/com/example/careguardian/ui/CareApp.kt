package com.example.careguardian.ui

import android.app.Activity
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.material3.Scaffold
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.core.view.WindowCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.example.careguardian.ui.components.CareTab
import com.example.careguardian.ui.components.CareTabBar
import com.example.careguardian.ui.screens.DetailScreen
import com.example.careguardian.ui.screens.EmergencyScreen
import com.example.careguardian.ui.screens.HomeScreen
import com.example.careguardian.ui.screens.LoginScreen
import com.example.careguardian.ui.screens.NotificationsScreen
import com.example.careguardian.ui.screens.RosterScreen
import com.example.careguardian.ui.screens.SettingsScreen
import com.example.careguardian.ui.screens.SignUpScreen
import com.example.careguardian.ui.theme.CareTheme

private const val ROUTE_DETAIL = "detail/{elderId}"
private const val ROUTE_EMERGENCY = "emergency/{elderId}"

@Composable
fun CareApp(viewModel: CareViewModel) {
    // 어르신 정보를 다루므로 로그인하기 전에는 어떤 화면도 보여주지 않는다.
    val auth by viewModel.auth.collectAsStateWithLifecycle()
    if (auth !is AuthState.SignedIn) {
        val context = LocalContext.current          // 구글 로그인 창을 띄울 Activity
        if ((auth as? AuthState.SignedOut)?.mode == AuthMode.SIGNUP) {
            val centers by viewModel.centers.collectAsStateWithLifecycle()
            SignUpScreen(
                state = auth,
                centers = centers,
                onSignup = { centerId, name -> viewModel.signupWithGoogle(context, centerId, name) },
                onBackToLogin = viewModel::showLogin,
            )
        } else {
            LoginScreen(
                state = auth,
                onGoogleLogin = { viewModel.loginWithGoogle(context) },
                onSignup = viewModel::showSignup,
            )
        }
        return
    }
    CareMain(viewModel)
}

@Composable
private fun CareMain(viewModel: CareViewModel) {
    val navController = rememberNavController()
    val data by viewModel.data.collectAsStateWithLifecycle()
    val settings by viewModel.settings.collectAsStateWithLifecycle()
    val now by viewModel.now.collectAsStateWithLifecycle()

    val backStackEntry by navController.currentBackStackEntryAsState()
    val route = backStackEntry?.destination?.route
    val currentTab = CareTab.entries.firstOrNull { it.route == route }
    val isEmergency = route == ROUTE_EMERGENCY

    // 119 화면만 배경이 어두우므로 상태바·내비게이션 바 아이콘을 밝게 뒤집는다.
    val view = LocalView.current
    LaunchedEffect(isEmergency) {
        val window = (view.context as? Activity)?.window ?: return@LaunchedEffect
        WindowCompat.getInsetsController(window, view).apply {
            isAppearanceLightStatusBars = !isEmergency
            isAppearanceLightNavigationBars = !isEmergency
        }
    }

    val colors = CareTheme.colors

    Scaffold(
        containerColor = colors.surface,
        contentWindowInsets = WindowInsets(0, 0, 0, 0),
        bottomBar = {
            if (currentTab != null) {
                CareTabBar(
                    current = currentTab,
                    unreadCount = data.unreadCount,
                    onSelect = { tab ->
                        if (tab.route != route) {
                            navController.navigate(tab.route) {
                                popUpTo(CareTab.HOME.route) { saveState = true }
                                launchSingleTop = true
                                restoreState = true
                            }
                        }
                    },
                )
            }
        },
    ) { innerPadding ->
        NavHost(
            navController = navController,
            startDestination = CareTab.HOME.route,
            modifier = Modifier
                .fillMaxSize()
                .background(colors.surface)
                .padding(innerPadding),
        ) {
            composable(CareTab.HOME.route) {
                HomeScreen(
                    data = data,
                    now = now,
                    onOpenElder = { navController.navigate("detail/$it") },
                    onSync = viewModel::sync,
                    modifier = Modifier.statusBarsPadding(),
                )
            }

            composable(CareTab.ALERTS.route) {
                NotificationsScreen(
                    data = data,
                    now = now,
                    onOpenElder = { navController.navigate("detail/$it") },
                    onMarkAllRead = viewModel::markAllRead,
                    onMarkRead = viewModel::markRead,
                    modifier = Modifier.statusBarsPadding(),
                )
            }

            composable(CareTab.ELDERS.route) {
                RosterScreen(
                    data = data,
                    now = now,
                    onOpenElder = { navController.navigate("detail/$it") },
                    modifier = Modifier.statusBarsPadding(),
                )
            }

            composable(CareTab.SETTINGS.route) {
                SettingsScreen(
                    data = data,
                    settings = settings,
                    now = now,
                    onTextScale = viewModel::setTextScale,
                    onEmergencyMode = viewModel::setEmergencyMode,
                    onConfirmBeforeCall = viewModel::setConfirmBeforeCall,
                    onNotifyDanger = viewModel::setNotifyDanger,
                    onNotifyWarn = viewModel::setNotifyWarn,
                    onQuietEnabled = viewModel::setQuietEnabled,
                    onAutoSync = viewModel::setAutoSync,
                    onSyncNow = viewModel::sync,
                    onLogout = viewModel::logout,
                    modifier = Modifier.statusBarsPadding(),
                )
            }

            composable(
                route = ROUTE_DETAIL,
                arguments = listOf(navArgument("elderId") { type = NavType.StringType }),
            ) { entry ->
                val elderId = entry.arguments?.getString("elderId").orEmpty()
                DetailScreen(
                    data = data,
                    elderId = elderId,
                    now = now,
                    settings = settings,
                    onBack = { navController.popBackStack() },
                    onEmergency = { navController.navigate("emergency/$it") },
                    onClaim = viewModel::claim,
                    onReleaseClaim = viewModel::releaseClaim,
                    onResolve = viewModel::resolve,
                    onRecordVisit = viewModel::recordVisit,
                    onRecordCall = viewModel::recordCall,
                    onRecordGuardianCall = viewModel::recordGuardianCall,
                    modifier = Modifier.statusBarsPadding(),
                )
            }

            composable(
                route = ROUTE_EMERGENCY,
                arguments = listOf(navArgument("elderId") { type = NavType.StringType }),
            ) { entry ->
                val elderId = entry.arguments?.getString("elderId").orEmpty()
                EmergencyScreen(
                    data = data,
                    elderId = elderId,
                    confirmMode = settings.emergencyConfirmMode,
                    onCancel = { navController.popBackStack() },
                    onReported = viewModel::recordEmergencyReport,
                )
            }
        }
    }
}
