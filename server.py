"""Thin HTTP layer over saathi/. Run: uvicorn server:app --reload  (FAKE_AI=1 to work without a key)."""
import json, os
from functools import partial
import numpy as np, yaml
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from saathi import ai, db, pipeline
from saathi.config import MSG
from saathi.config import EMOTIONS, EMBED_MODEL, MODELS, PROVIDER, CHOICES, table, tag
from saathi.emotion import EmotionEngine
from saathi.models import CarePlan, MedicalRecord, Status

app = FastAPI(title="SAATHI")
engine = EmotionEngine.load(ai.embed, EMOTIONS, EMBED_MODEL)   # the active provider's own emotion table
TEMPLATE = json.load(open("data/fake_checkin.json"))            # full Checkin shape, reused for seeded history


def seed():                                                     # no API calls at boot: plans and history come from data/
    if not db.patients(): seed_patients()
    recs = {k: MedicalRecord(**v) for k, v in json.load(open("data/medical_records.json")).items() if not k.startswith("_")}   # validated
    for p in db.patients():                                     # also fills existing databases; never overwrites a stored record
        if p["name"] in recs and not db.q("SELECT 1 FROM profiles WHERE pid=?", p["id"]): db.save_record(p["id"], recs[p["name"]])


def seed_patients():
    db.add_patient("Ravi Kumar", 58, "Right total knee replacement", "Type 2 diabetes, hypertension", "hi",
                   CarePlan.model_validate_json(open("data/ravi_plan.json").read()))
    for p in json.load(open("data/seed_patients.json")):
        db.add_patient(p["name"], p["age"], p["surgery"], p["conditions"], p["lang"], CarePlan(**p["plan"]))
        pid = max(x["id"] for x in db.patients())
        db.q("UPDATE patients SET day=? WHERE id=?", p["day"], pid)
        for c in p["checkins"]:
            db.q("INSERT INTO checkins(pid,day,reply,checkin,emotion,status,hits) VALUES(?,?,?,?,?,?,?)", pid, c["day"], c["reply"],
                 json.dumps(TEMPLATE | {"english": c["reply"], "pain": c["pain"], "mood": c["top"], "support_line": ""} | c.get("symptoms", {})),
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
                         "ask": MSG["ask"][p["lang"]], "history": db.history(pid, all_rows=True), "record": db.record(pid).model_dump()}


@app.put("/api/patients/{pid}/record")
def save_record(pid: int, record: MedicalRecord):              # replaces the whole medical history; validated by MedicalRecord
    try: db.save_record(pid, record)
    except KeyError: raise HTTPException(404, "No such patient")
    return db.record(pid).model_dump()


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


# ── Emotion map: both providers' emotion tables side by side (for the judges) ──
MAPS = {}

def emotion_map(p):                                             # engine + the 2-D plane where its 5 emotion centres differ most
    if p not in MAPS:
        e = EmotionEngine.load(partial(ai.embed, provider=p), table(p), CHOICES[p]["embed"])
        mu = e.C.mean(0); V = np.linalg.svd(e.C - mu, full_matrices=False)[2][:2].copy()
        P = (e.C - mu) @ V.T                                    # same orientation for every provider: calm left, anxious up
        if P[e.names.index("calm"), 0] > 0: V[0] *= -1
        if P[e.names.index("anxious"), 1] < 0: V[1] *= -1
        MAPS[p] = (e, lambda X, mu=mu, V=V: np.round((np.atleast_2d(X) - mu) @ V.T, 4).tolist())
    return MAPS[p]

def map_metrics(p, e, labels):                                  # leave-one-out on the example sentences + the 68-reply test
    y = np.array([e.names.index(l) for l in labels]); hits = []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        C = np.stack([e.A[m & (y == k)].mean(0) for k in range(len(e.names))]); C /= np.linalg.norm(C, axis=1, keepdims=True)   # as the engine
        hits.append(int(np.argmax(C @ e.A[i])) == y[i])
    out = {"loo": round(float(np.mean(hits)), 3), "probe": e.W is not None}
    if os.path.exists(f := f"data/compare_results{tag(p)}.json"):
        I = json.load(open(f))["items"]; V = lambda i: i["vec"]["top"]
        out |= {"test_n": len(I), "exact": round(sum(V(i) == i["label"] for i in I) / len(I), 3),
                "alert": round(sum((V(i) != "calm") == (i["label"] != "calm") for i in I) / len(I), 3),
                "crisis": f'{sum(V(i) == "crisis" for i in I if i["label"] == "crisis")}/{sum(i["label"] == "crisis" for i in I)}'}
    return out


@app.get("/api/emotion-map")
def emotion_maps():
    labels_of = {t: k for k, v in yaml.safe_load(open("data/anchors.yaml")).items() for t in v}
    script = json.load(open("data/demo_script.json")); out = []
    for p, c in CHOICES.items():
        base = {"provider": p, "name": c["name"], "model": c["embed"], "active": p == PROVIDER}
        try: e, xy = emotion_map(p)
        except Exception as ex: out.append(base | {"error": str(ex)}); continue
        labels = [labels_of[t] for t in e.anchors]
        path = []
        for d in sorted(script, key=int):                       # Ravi's demo replies, day by day
            try: r = e.score(script[d]); path.append({"day": int(d), "text": script[d], "xy": xy(e.embed([script[d]])[0])[0], "top": r["top"], "valence": r["valence"]})
            except Exception: pass                              # not embedded yet and no key: skip the day
        out.append(base | {"dims": int(e.A.shape[1]), "names": e.names, "metrics": map_metrics(p, e, labels),
                           "points": [{"xy": q, "label": l, "text": t} for q, l, t in zip(xy(e.A), labels, e.anchors)],
                           "centres": [{"xy": q, "label": n} for q, n in zip(xy(e.C), e.names)], "path": path})
    return out


@app.post("/api/emotion-map/score")
def emotion_score(text: str = Body(..., embed=True)):
    if not text.strip(): raise HTTPException(422, "Empty text")
    out = {}
    for p in CHOICES:
        try: e, xy = emotion_map(p); r = e.score(text.strip()); out[p] = r | {"xy": xy(e.embed([text.strip()])[0])[0]}
        except Exception as ex: out[p] = {"error": str(ex)[:160]}
    return out


@app.get("/")
def index(): return FileResponse("static/index.html")
