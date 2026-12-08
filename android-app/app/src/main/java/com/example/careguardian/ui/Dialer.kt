package com.example.careguardian.ui

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.widget.Toast

/**
 * 전화 연결은 항상 ACTION_DIAL 로 다이얼러를 "열어"주기만 한다.
 *
 * CALL_PHONE 권한을 받아 즉시 발신하지 않는 이유는 이 앱의 설계 기조와 같다 —
 * 마지막 통화 버튼은 사람이 직접 누른다. 특히 119 는 앱이 임의로 걸어서는 안 된다.
 */
object Dialer {
    fun dial(context: Context, number: String) {
        val intent = Intent(Intent.ACTION_DIAL, Uri.parse("tel:${number.replace("-", "")}"))
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        try {
            context.startActivity(intent)
        } catch (e: ActivityNotFoundException) {
            Toast.makeText(context, "전화 앱을 찾을 수 없어요 ($number)", Toast.LENGTH_LONG).show()
        }
    }

    const val EMERGENCY_NUMBER = "119"
}
