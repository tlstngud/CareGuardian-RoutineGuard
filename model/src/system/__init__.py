"""System demo layer — Watch (MockWatch) → Phone (GuardSense) → Jetson → GuardCare.

Naming (Plan §11):
- System:    SISA-RoutineGuard
- Phone app: GuardSense    (Phone-resident PatchEncoder + BLE/WiFi transmitter)
- Caregiver: GuardCare     (Streamlit-based caregiver dashboard mockup)
"""
from src.system.mock_watch import MockWatch
from src.system.ble_simulator import BLESimulator
from src.system.caregiver_mockup import render as render_guardcare_alert

__all__ = ["MockWatch", "BLESimulator", "render_guardcare_alert"]
