"""Thin HTTP layer over recoverai/. Run: uvicorn server:app --reload  (FAKE_AI=1 to work without a key)."""
import json, os
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from recoverai import ai, db, pipeline
from recoverai.config import MSG
from recoverai.config import EMOTIONS, EMBED_MODEL, MODELS, PROVIDER
from recoverai.emotion import EmotionEngine
from recoverai.models import CarePlan, Status

app = FastAPI(title="RecoverAI")
engine = EmotionEngine.load(ai.embed, EMOTIONS, EMBED_MODEL)   # the active provider's own emotion table
TEMPLATE = json.load(open("data/fake_checkin.json"))            # full Checkin shape, reused for seeded history


def seed():                                                     # no API calls at boot: plans and history come from data/
    if db.patients(): return
    db.add_patient("Ravi Kumar", 58, "Right total knee replacement", "Type 2 diabetes, hypertension", "hi",
                   CarePlan.model_validate_json(open("data/ravi_plan.json").read()))
    for p in json.load(open("data/seed_patients.json")):
        db.add_patient(p["name"], p["age"], p["surgery"], p["conditions"], p["lang"], CarePlan(**p["plan"]))
        pid = max(x["id"] for x in db.patients())
        db.q("UPDATE patients SET day=? WHERE id=?", p["day"], pid)
        for c in p["checkins"]:
            db.q("INSERT INTO checkins(pid,day,reply,checkin,emotion,status,hits) VALUES(?,?,?,?,?,?,?)", pid, c["day"], c["reply"],
                 json.dumps(TEMPLATE | {"english": c["reply"], "pain": c["pain"], "mood": c["top"], "support_line": ""}),
                 json.dumps({"top": c["top"], "valence": c["valence"], "scores": {}, "nearest": ""}), c["status"], json.dumps(c["hits"]))
seed()


def summary(p):
    rows = db.history(p["id"], all_rows=True)
    last = next((r for r in reversed(rows) if r["emotion"]), None)
    return p | {"plan": None, "open": sorted([h | {"day": r["day"]} for r in rows if not r["ack"] for h in r["hits"]], key=lambda h: (-h["level"], -h["day"])),  # worst, newest first
                "last_mood": last and (last["checkin"] or {}).get("mood", last["emotion"]["top"]),   # Gemini's final mood; vectors if Gemini failed
                "last_valence": last and last["emotion"]["valence"],
                "checked_in_today": any(r["day"] == p["day"] and r["reply"] for r in rows)}


@app.get("/api/patients")
def patients(): return [summary(p) for p in db.patients()]


@app.get("/api/patients/{pid}")
def patient(pid: int):
    p = next((x for x in db.patients() if x["id"] == pid), None)     # patients() carries the computed status
    if not p: raise HTTPException(404, "No such patient")
    plan = CarePlan.model_validate_json(p["plan"])
    return summary(p) | {"plan": plan.model_dump(), "today": [t.model_dump() for t in plan.today(p["day"])],
                         "ask": MSG["ask"][p["lang"]], "history": db.history(pid, all_rows=True)}


@app.post("/api/patients/{pid}/checkin")
def checkin(pid: int, reply: str = Body(..., embed=True)):
    if not reply.strip(): raise HTTPException(422, "Empty reply")
    status, hits, message = pipeline.run_checkin(pid, reply.strip(), engine)
    return {"status": int(status), "hits": hits, "message": message}


@app.post("/api/plan")
def draft_plan(discharge: str = Body(...), lang: str = Body(...)):
    try: return ai.build_plan(discharge, lang).model_dump()
    except Exception as e: raise HTTPException(502, f"Plan generation failed: {type(e).__name__}")


@app.post("/api/patients")
def approve(name: str = Body(...), age: int = Body(...), surgery: str = Body(...), conditions: str = Body(""),
            lang: str = Body(...), plan: CarePlan = Body(...)):
    db.add_patient(name, age, surgery, conditions, lang, plan)
    return {"id": max(p["id"] for p in db.patients())}


@app.post("/api/checkins/{cid}/review")
def review(cid: int, status: int = Body(...), note: str = Body("")):
    db.review(cid, Status(status), note); return {"ok": True}


@app.post("/api/demo/advance")
def advance(): db.advance_day(); return {"ok": True}


@app.post("/api/demo/play/{pid}")
def play(pid: int):
    reply = json.load(open("data/demo_script.json")).get(str(db.patient(pid)["day"]))
    if not reply: raise HTTPException(404, "No scripted reply for this day: try Advance day")
    return checkin(pid, reply) | {"reply": reply}


@app.post("/api/demo/reset")
def reset(): db.q("DELETE FROM checkins"); db.q("DELETE FROM patients"); seed(); return {"ok": True}


@app.get("/api/meta")
def meta(): return {"fake_ai": ai.FAKE, "provider": PROVIDER, "models": MODELS, "embed_model": EMBED_MODEL, "sample_discharge": open("data/ravi_discharge.txt").read()}


@app.get("/")
def index(): return FileResponse("static/index.html")
