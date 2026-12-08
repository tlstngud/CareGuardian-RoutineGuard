"""GuardCare — Streamlit caregiver dashboard mockup.

★ Render format follows Plan §8.3 example 1 (보호사 알림 텍스트 포맷).
   The renderer is backward-compatible: `subject` / `date` are optional and
   the function falls back to a compact block when those fields are absent.
"""
from __future__ import annotations


_SEVERITY_KO = {"high": "높음", "medium": "중간", "low": "낮음", "none": "정보"}


def _fmt_reason(tag: dict) -> str:
    name = tag.get("name", "")
    prob = tag.get("probability")
    if prob is None:
        return f"  ▪ {name}"
    return f"  ▪ {name} (확률 {round(float(prob) * 100)}%)"


def _fmt_subject(subject) -> str | None:
    if subject is None:
        return None
    if isinstance(subject, str):
        return f"대상: {subject}님"
    name = subject.get("name", "")
    age = subject.get("age")
    if age is None:
        return f"대상: {name}님"
    return f"대상: {name}님 ({age}세)"


def render(alert: dict) -> str:
    """Render an alert as a caregiver-friendly text block (Plan §8.3).

    Recognised optional fields (all backward-compatible):
        subject     — str | {name, age}
        date        — ISO date string; combined with time_range for `시간:` line.
        reason_tags — [{name, probability?, hint?}] — probability rendered as %.
        comparison  — {past_30day_avg, today, extra}
    """
    severity = alert.get("severity", "low")
    severity_ko = _SEVERITY_KO.get(severity, severity)
    lines = [f"[알림 · 중요도: {severity_ko}]"]

    subj_line = _fmt_subject(alert.get("subject"))
    if subj_line:
        lines.append(subj_line)

    date_str = alert.get("date")
    time_range = alert.get("time_range", "")
    if date_str and time_range:
        lines.append(f"시간: {date_str} {time_range}")
    elif time_range:
        lines.append(f"기간: {time_range}")

    reasons = alert.get("reason_tags", [])
    if reasons:
        lines.append("감지 내용:")
        for r in reasons:
            lines.append(_fmt_reason(r))
            hint = r.get("hint")
            if hint:
                lines.append(f"    {hint}")

    aux = alert.get("auxiliary_tags", [])
    if aux:
        lines.append("보조 태그:")
        for a in aux:
            lines.append(_fmt_reason(a))

    comp = alert.get("comparison", {}) or {}
    if comp:
        lines.append("비교:")
        if comp.get("past_30day_avg"):
            lines.append(f"  - 지난 30일: {comp['past_30day_avg']}")
        if comp.get("today"):
            lines.append(f"  - 오늘: {comp['today']}")
        if comp.get("extra"):
            lines.append(f"  - {comp['extra']}")

    lines.append(f"권장 조치: {alert.get('recommended_action', '확인')}")
    return "\n".join(lines)


def main():  # pragma: no cover — streamlit entry
    import streamlit as st

    st.title("GuardCare — 보호사 알림 대시보드")
    sample = {
        "severity": "high",
        "subject": {"name": "김OO", "age": 78},
        "date": "2026-04-22",
        "time_range": "14:00–17:00",
        "reason_tags": [{"name": "prolonged_inactivity", "probability": 0.84}],
        "auxiliary_tags": [{"name": "HR_context_anomaly", "probability": 0.71}],
        "comparison": {"past_30day_avg": "평균 중간 활동량", "today": "거의 없음"},
        "recommended_action": "전화 또는 방문 확인",
    }
    st.text(render(sample))


if __name__ == "__main__":
    main()
