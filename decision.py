"""Decision table from the proposal: PIR motion x person detected."""

NORMAL = "NORMAL"
MOTION_ONLY = "MOTION_ONLY"
PERSON_ONLY = "PERSON_ONLY"
ALERT = "ALERT"
SYSTEM_FAULT = "SYSTEM_FAULT"   # never shown as normal when a component is down

DESCRIPTIONS = {
    NORMAL: "Normal monitoring",
    MOTION_ONLY: "Motion detected; no person confirmed",
    PERSON_ONLY: "Person detected; record for review",
    ALERT: "Potential intrusion alert",
    SYSTEM_FAULT: "System fault: essential component unavailable",
}


def decide(pir_motion: bool, person_confirmed: bool) -> str:
    if pir_motion and person_confirmed:
        return ALERT
    if pir_motion:
        return MOTION_ONLY
    if person_confirmed:
        return PERSON_ONLY
    return NORMAL
