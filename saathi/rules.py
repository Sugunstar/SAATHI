from types import SimpleNamespace as NS
from .config import FEVER_C, SUGAR_MGDL, PAIN_HIGH, DRIFT, LOW_VALENCE, CRISIS_WORDS
from .emotion import EmotionEngine
from .models import Status as S

R_ = lambda x: any(h["id"].startswith("R-") for h in x.hits)   # rules can see earlier hits, so order matters
RULES = [  # (id, level, evidence field, condition, message)
    ("C-CRISIS",     S.RED,   None, lambda x: x.crisis, "Possible crisis language: call the patient now"),
    ("R-CHEST",      S.RED,   "chest_pain_or_breathless", lambda x: x.c.chest_pain_or_breathless, "Chest pain or breathlessness"),
    ("R-DVT",        S.RED,   "calf_pain_swelling", lambda x: x.c.calf_pain_swelling, "Calf pain/swelling (possible clot)"),
    ("R-WOUND",      S.RED,   "wound_discharge_or_opening", lambda x: x.c.wound_discharge_or_opening, "Wound discharge or opening"),
    ("R-FEVER",      S.RED,   "temp_c", lambda x: (x.c.temp_c or 0) >= FEVER_C, "Temperature ≥ 38 °C"),
    ("R-PLAN",       S.RED,   "plan_red_flags_hit", lambda x: bool(x.c.plan_red_flags_hit), "Matches a discharge red flag"),
    ("R-PAIN-TREND", S.RED,   "pain", lambda x: x.c.pain is not None and len(x.pain) > 2 and x.pain[-3] < x.pain[-2] < x.pain[-1], "Pain rising 3 check-ins in a row"),
    ("R-FEVER?",     S.AMBER, "fever", lambda x: x.c.fever and x.c.temp_c is None, "Fever reported, no reading"),
    ("R-PAIN",       S.AMBER, "pain", lambda x: x.c.pain is not None and (x.c.pain >= PAIN_HIGH or (len(x.pain) > 1 and x.pain[-1] - x.pain[-2] >= 2)), "High or sharply rising pain"),
    ("R-REDNESS",    S.AMBER, "wound_redness", lambda x: x.c.wound_redness, "Wound redness"),
    ("R-SUGAR",      S.AMBER, "sugar_mgdl", lambda x: (x.c.sugar_mgdl or 0) > SUGAR_MGDL, "Blood sugar > 250 mg/dL"),
    ("R-MEDS",       S.AMBER, "missed_medicine", lambda x: x.c.missed_medicine, "Missed medicine"),
    ("R-EATSLEEP",   S.AMBER, "poor_appetite", lambda x: x.eat2, "Poor appetite/sleep 2 check-ins running"),
    ("E-HOPELESS",   S.AMBER, None, lambda x: x.agree and x.c.mood == "hopeless", "Hopeless language"),
    ("E-LOW",        S.AMBER, None, lambda x: x.agree and x.e["valence"] <= LOW_VALENCE, "Strongly negative mood"),
    ("E-DRIFT",      S.AMBER, None, lambda x: x.agree and x.drift, "Mood dropped vs personal baseline"),
    ("E-SUSTAINED",  S.RED,   None, lambda x: x.agree and x.drift3, "Mood low 3 check-ins running"),
    ("E+PHYS",       S.RED,   None, lambda x: x.agree and x.drift and R_(x), "Mood drop + physical warning sign"),
    ("S-UNCLEAR",    S.AMBER, None, lambda x: x.c.unexpected, "Unexpected reply: please review"),
    ("S-AI-CHECK",   S.AMBER, None, lambda x: bool(x.bad), "AI claim not found in reply: please review"),
]

def assess(reply, c, bad, emo, hist):
    past = [h for h in hist if h["checkin"]]                  # skip missed days and failed analyses
    d = EmotionEngine.drifts([h["emotion"]["valence"] for h in past] + [emo["valence"]])
    neg = lambda ck: ck["poor_appetite"] or ck["poor_sleep"]
    x = NS(c=c, e=emo, bad=bad, hits=[],
           crisis="crisis" in (emo["top"], c.mood) or any(w in reply.casefold() for w in CRISIS_WORDS),
           agree=c.mood != "calm",      # Gemini's final mood (re-read when the vectors disagreed) gates the vector score rules
           pain=[p for p in [h["checkin"]["pain"] for h in past] + [c.pain] if p is not None],
           drift=d[-1] is not None and d[-1] <= DRIFT,
           drift3=len(d) > 2 and all(v is not None and v <= DRIFT for v in d[-3:]),
           eat2=bool(past) and neg(c.model_dump()) and neg(past[-1]["checkin"]))
    for rid, lvl, field, cond, msg in RULES:
        if cond(x): x.hits.append({"id": rid, "level": int(lvl), "msg": msg,
                                   "quote": next((e.quote for e in c.evidence if e.field == field), None)})
    return S(max((h["level"] for h in x.hits), default=0)), x.hits
