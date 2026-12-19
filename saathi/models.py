from enum import IntEnum
from typing import Annotated, Literal
from pydantic import BaseModel, Field, model_validator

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


# ── Medical history: what a doctor must know before diagnosing or treating (stored in its own tables, see db.py) ──
Date = Annotated[str, Field(pattern=r"^\d{4}(-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?)?$")]   # YYYY, YYYY-MM or YYYY-MM-DD
Text = Annotated[str, Field(min_length=1)]

class Allergy(BaseModel):
    substance: Text                                           # e.g. "Penicillin"
    kind: Literal["drug", "food", "environmental", "other"]
    reaction: Text                                            # e.g. "hives"
    severity: Literal["mild", "moderate", "severe"]
    noted: Date | None = None
    notes: str = ""

class Condition(BaseModel):
    name: Text
    status: Literal["active", "resolved"]
    since: Date | None = None
    notes: str = ""

class Procedure(BaseModel):                                   # past surgeries and procedures
    name: Text
    date: Date | None = None
    notes: str = ""

class Prescription(BaseModel):                                # past and current medicines
    drug: Text
    dose: Text
    frequency: Text
    status: Literal["active", "stopped", "completed"]
    start: Date | None = None
    end: Date | None = None                                   # active: planned end, if any
    prescriber: str = ""
    reason: str = ""
    stop_reason: str = ""

    @model_validator(mode="after")
    def _dates(self):
        if self.status != "active" and not self.end: raise ValueError(f"{self.drug}: a {self.status} prescription needs an end date")
        if self.status == "stopped" and not self.stop_reason: raise ValueError(f"{self.drug}: say why it was stopped")
        if self.start and self.end and self.end < self.start: raise ValueError(f"{self.drug}: ends before it starts")
        return self

class Profile(BaseModel):
    blood_group: Literal["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"] | None = None
    height_cm: Annotated[float, Field(gt=30, lt=250)] | None = None
    weight_kg: Annotated[float, Field(gt=2, lt=400)] | None = None
    smoking: str = ""
    alcohol: str = ""
    pregnancy: str = ""
    allergy_status: Literal["known", "none known", "not recorded"] = "not recorded"   # "none known" ≠ "nobody asked"
    notes: str = ""

class MedicalRecord(BaseModel):
    profile: Profile = Profile()
    allergies: list[Allergy] = []
    conditions: list[Condition] = []
    procedures: list[Procedure] = []
    prescriptions: list[Prescription] = []

    @model_validator(mode="after")
    def _allergy_status(self):
        if bool(self.allergies) != (self.profile.allergy_status == "known"):
            raise ValueError("allergy_status must be 'known' exactly when allergies are listed")
        return self
