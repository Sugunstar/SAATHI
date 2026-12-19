from enum import IntEnum
from typing import Literal
from pydantic import BaseModel

MOODS = Literal["calm", "anxious", "low_mood", "hopeless", "crisis"]

class Status(IntEnum): GREEN = 0; AMBER = 1; RED = 2          # max() = worst

class Task(BaseModel):                                        # ⭐ Gemini output
    kind: Literal["medicine", "wound", "activity", "diet", "follow_up"]
    text_en: str
    text_local: str
    start_day: int
    end_day: int
    times: str                                                # "08:00, 20:00" (a str keeps data_editor simple)

class CarePlan(BaseModel):                                    # ⭐ Gemini output
    tasks: list[Task]
    red_flags: list[str]
    possible_conflicts: list[str]                             # level-up: clashing instructions → nurse
    unclear: list[str]
    def today(self, d: int) -> list[Task]: return [t for t in self.tasks if t.start_day <= d <= t.end_day]

class Evidence(BaseModel):
    field: str
    quote: str

class Checkin(BaseModel):                                     # ⭐ Gemini output (flat, no dicts, no defaults)
    english: str
    pain: int | None                                          # 0–10
    temp_c: float | None
    fever: bool
    wound_redness: bool
    wound_discharge_or_opening: bool
    calf_pain_swelling: bool
    chest_pain_or_breathless: bool
    poor_appetite: bool
    poor_sleep: bool
    missed_medicine: bool
    sugar_mgdl: int | None
    plan_red_flags_hit: list[str]
    mood: MOODS
    unexpected: bool
    evidence: list[Evidence]
    support_line: str                                         # 1–2 warm sentences, patient's language, no medical advice

class Mood(BaseModel): mood: MOODS                         # second-look answer

CLAIMS = set(Checkin.model_fields) - {"english", "mood", "unexpected", "evidence", "support_line", "plan_red_flags_hit"}
