from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel


class WorkOrder(BaseModel):
    asset_id: str
    severity: Literal["critical", "high", "normal"]
    symptom: str
    recommended_action: str


def parse_field_transcript(transcript: str) -> WorkOrder:
    """Convert a field technician's text note or transcript into a schema-validated work order.

    Input is text. For WAV voice notes, ``assetpulse.audio.work_order_from_audio`` transcribes first.
    """
    asset = re.search(r"\b(TX-\d+|PUMP-\d+|SUB-\d+)\b", transcript, re.IGNORECASE)
    lower = transcript.lower()
    if any(w in lower for w in ("arcing", "trip", "overheat", "critical", "smoke")):
        sev: Literal["critical", "high", "normal"] = "critical"
    elif any(w in lower for w in ("leak", "vibration", "elevated", "high")):
        sev = "high"
    else:
        sev = "normal"
    return WorkOrder(
        asset_id=asset.group(1).upper() if asset else "UNKNOWN",
        severity=sev,
        symptom=transcript.strip(),
        recommended_action="Dispatch emergency crew" if sev == "critical" else "Schedule preventive inspection",
    )
