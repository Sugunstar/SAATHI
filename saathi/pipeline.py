from . import ai, db
from .config import MSG, CRISIS_WORDS
from .models import CarePlan, Status as S
from .rules import assess

def run_checkin(pid, reply, engine):
    p = db.patient(pid); plan, lang, day = CarePlan.model_validate_json(p["plan"]), p["lang"], p["day"]
    emo = c = None
    try:
        emo = engine.score(reply)                                # embeddings: own quota, keeps working when generation is down
        c, bad = ai.analyze(reply, plan, day, lang)
        if emo["top"] != c.mood and not ai.FAKE:                 # vectors disagree → Gemini re-reads (COMPARISON.md §2)
            emo["first_reading"], c.mood = c.mood, ai.second_look(reply, c.mood)
        status, hits = assess(reply, c, bad, emo, db.history(pid, before=day))
    except Exception as err:                                     # fail toward escalation, never silent green
        c, why = None, f"AI unavailable ({type(err).__name__}): review manually"
        crisis = any(w in reply.casefold() for w in CRISIS_WORDS) or (emo or {}).get("top") == "crisis"   # vectors: 9/12 vs keywords 0/12
        status, hits = (S.RED if crisis else S.AMBER), [{"id": "C-CRISIS" if crisis else "S-AI-FAIL", "level": 2 if crisis else 1,
                                                         "msg": why + (" (emotion vectors: crisis)" if crisis and emo and emo["top"] == "crisis" else ""), "quote": None}]
    msg = message(status, hits, c, plan, day, lang)
    db.save(pid, day, reply, c, emo, status, hits, msg)          # the reply is stored too, so the chat survives reloads
    return status, hits, msg

def message(status, hits, c, plan, day, lang):
    if any(h["id"] == "C-CRISIS" for h in hits): return MSG["crisis"][lang]
    if status == S.RED: return MSG["red"][lang]
    if c is None: return MSG["amber"][lang]
    if c.unexpected: return MSG["clarify"][lang]
    tail = MSG["amber"][lang] if status == S.AMBER else "\n".join(f"• {t.text_local} ({t.times})" for t in plan.today(day))
    return f"{c.support_line}\n\n{tail}"
