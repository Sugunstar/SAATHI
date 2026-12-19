import json, os, sqlite3
from .models import Status as S

DB = sqlite3.connect(os.getenv("RECOVERAI_DB", "recoverai.db"), check_same_thread=False); DB.row_factory = sqlite3.Row
DB.executescript("""
CREATE TABLE IF NOT EXISTS patients(id INTEGER PRIMARY KEY, name, age, surgery, conditions, lang, plan, day INT DEFAULT 1);
CREATE TABLE IF NOT EXISTS checkins(id INTEGER PRIMARY KEY, pid INT, day INT, reply, checkin, emotion,
                                    status INT, hits, ack INT DEFAULT 0, note);""")
j = lambda s: json.loads(s) if s else None

def q(sql, *a):
    rows = [dict(r) for r in DB.execute(sql, a).fetchall()]; DB.commit(); return rows

def add_patient(name, age, surgery, conditions, lang, plan):    # called on Approve; plan = CarePlan
    q("INSERT INTO patients(name,age,surgery,conditions,lang,plan) VALUES(?,?,?,?,?,?)",
      name, age, surgery, conditions, lang, plan.model_dump_json())

def patient(pid): return q("SELECT * FROM patients WHERE id=?", pid)[0]

def patients():                                                  # worst unacknowledged status first
    return q("""SELECT p.*, COALESCE(MAX(c.status), 0) AS status FROM patients p
                LEFT JOIN checkins c ON c.pid = p.id AND c.ack = 0 GROUP BY p.id ORDER BY status DESC""")

def history(pid, before=10**9, all_rows=False):                 # default: latest row per day
    sql = "SELECT * FROM checkins WHERE pid=? AND day<?" + ("" if all_rows else
          " AND id IN (SELECT MAX(id) FROM checkins WHERE pid=? GROUP BY day)") + " ORDER BY day, id"
    rows = q(sql, pid, before, *([] if all_rows else [pid]))
    return [r | {k: j(r[k]) for k in ("checkin", "emotion", "hits")} for r in rows]

def save(pid, day, reply, c, emo, status, hits):
    q("INSERT INTO checkins(pid,day,reply,checkin,emotion,status,hits) VALUES(?,?,?,?,?,?,?)",
      pid, day, reply, c and c.model_dump_json(), emo and json.dumps(emo), int(status), json.dumps(hits))

def review(cid, status, note): q("UPDATE checkins SET ack=1, status=?, note=? WHERE id=?", int(status), note, cid)

def advance_day():                                               # the ONLY place missed check-ins are created
    q("UPDATE patients SET day = day + 1")
    for p in q("SELECT id, day FROM patients WHERE day >= 2"):
        seen = {r["day"]: r["reply"] for r in q("SELECT day, reply FROM checkins WHERE pid=? AND day>=?", p["id"], p["day"] - 2)}
        if p["day"] - 1 not in seen:
            red = p["day"] - 2 in seen and seen[p["day"] - 2] is None
            save(p["id"], p["day"] - 1, None, None, None, S.RED if red else S.AMBER,
                 [{"id": "S-MISSED2" if red else "S-MISSED1", "level": 2 if red else 1, "quote": None,
                   "msg": "No check-in for 2 days: call the patient" if red else "Missed yesterday's check-in"}])
