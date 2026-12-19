# RecoverAI: Post-Surgery Home Recovery Companion (v2)

**Hackathon:** EPOCH ZERO (MIC Club, SNIST), 19 Dec 2026, 8 hours · **Problem statement:** 2.2 Home Alone After Surgery
**AI:** Google Gemini API (marked **⭐ GEMINI**) · **Code philosophy:** lazy senior engineer. Write the fewest lines that do the job properly. Reuse what the libraries already give us.

---

## 0. Review log: what changed from v1 and why

| # | Gap or issue found in v1 | Impact | Fix in v2 |
|---|---|---|---|
| 1 | Extraction asked for *every* symptom with a required evidence quote. Absent symptoms have no quote, so verification would fail on almost every reply. | 🔴 Breaks the core loop | Quotes are required **only for positive claims**. Unverified positives are reset, and `S-AI-CHECK` fires. |
| 2 | Exact-substring quote check fails when Gemini changes spacing, case or punctuation in Hindi/Telugu | 🔴 False alarms | Normalise (case, punctuation, spacing), then substring match, else a `difflib` contiguous match of ≥80%. Stdlib, 3 lines. Tested on Hinglish and Telugu. |
| 3 | Gemini generating 14 full `DayPlan`s: slow (long output), repetitive and inconsistent | 🟡 Slow, buggy plans | Gemini returns **tasks with day ranges**, and code filters by day (`plan.today(d)`). Output is about 5× smaller. |
| 4 | Pydantic `dict` fields and defaults in Gemini schemas can be rejected by structured output | 🔴 Runtime failure | Gemini-facing models are **flat, with no dicts and no defaults**. Hour-0 smoke test. |
| 5 | Free-text symptom list plus value strings ("100.8", "101 F") meant unit parsing in rules | 🟡 Fragile rules | **Typed fields**: `temp_c`, `pain`, `sugar_mgdl`, booleans. Gemini converts °F to °C. Rules become one-line checks. |
| 6 | "Finding matches a plan red flag" had no way to be implemented | 🟡 Dead rule | The plan's red flags go into the extraction prompt, Gemini returns `plan_red_flags_hit`, and the quote is verified. |
| 7 | One global demo day versus per-patient discharge dates | 🟡 Wrong day maths | A `day` column per patient. "Advance day" increments all patients. |
| 8 | Missed check-ins computed on dashboard load would duplicate alerts on every rerun | 🔴 Duplicate alerts | Computed **only inside `advance_day()`**, stored as a check-in row with `reply = NULL`. |
| 9 | Several check-ins on the same day (for example after a clarifying question) weren't defined | 🟡 Trend errors | History = **latest check-in per day**, one SQL query. Status = max of unacknowledged rows. |
| 10 | The first-2-days baseline misses a patient who is distressed from day 1 | 🟡 Missed case | Added an absolute rule `E-LOW` (valence ≤ −0.5) alongside drift. |
| 11 | `agrees_with_llm` lived inside the EmotionEngine, which coupled the "SDK" to Gemini extraction | 🟡 Bad design | Agreement is computed in the rules. The engine is **provider-agnostic** (the embed function is injected). |
| 12 | Valence axis plus a calibrated `k`, slope regression, 7 emotion classes | 🟡 Overbuilt | Valence = `P(calm) − P(negative)` from the softmax, which is bounded −1…+1 with no calibration. 5 classes. Drift only. |
| 13 | Responder module, runtime translations and the nurse-summary LLM call (3 calls per check-in) | 🟡 Latency, quota, code | **One Gemini call per check-in** returns the extraction plus a `support_line` in the patient's language. Questions and urgent messages are hand-written per language. The nurse view lists the rule messages. |
| 14 | Plan text was English only, but the patient sees it "in their language" | 🟡 Gap | Each task carries `text_en` and `text_local`, from the same plan call. |
| 15 | Streamlit reruns the script on every click, so a generated plan vanishes and gets regenerated | 🔴 Lost work, quota burn | Draft plan kept in `st.session_state`. Engine and client in `st.cache_resource`. |
| 16 | Team members blocked on each other (UI waits for AI code, everyone burns quota while developing) | 🔴 Slow build | **Contract first** (§5.2). `FAKE_AI=1` mode returns canned data, so the UI and rules can be built with no API key. |
| 17 | The demo depended on generating a plan live at boot, and the deployed SQLite resets | 🟡 Demo risk | Seed Ravi from a committed `data/ravi_plan.json`. Commit `data/emotions.npz`. |
| 18 | Eval set and anchors written the same way would give optimistic accuracy | 🟡 Misleading number | Anchors may be **drafted with Gemini in AI Studio** and then pruned. The eval set is **written by hand** by the team. |
| 19 | Retries were described but not designed | 🟡 Flaky demo | `tenacity` decorator (3 tries, exponential backoff). On failure, escalate to 🟡 and still run local crisis keywords. |
| 20 | Clashing instructions (level up) needed a separate call | ⚪ Extra work | Free: `possible_conflicts` field in the same plan call, shown to the nurse at approval. |
| 21 | Nurse couldn't fix a wrong plan | 🟡 Safety gap | `st.data_editor` on the task table gives editing in one line. |
| 22 | Too many modules (8+) with wiring in between | 🟡 Slow | **7 small files**, about 550 lines in total, with a line budget for each (§5.1). |

---

## 1. The problem (research-backed)

**Statement 2.2:** a patient goes home with a long list of instructions, and problems get noticed too late. **Level up:** clashing instructions, unexpected replies, and a patient who stops responding.

| Evidence | What we do with it |
|---|---|
| More than 40% of surgical complications appear **after the patient is home** ([NPR](https://www.npr.org/sections/health-shots/2012/11/19/165488673/many-surgical-complications-show-up-after-patients-get-home)) | Monitor days 1–14 at home |
| SSIs cause about 20% of surgical readmissions, and patients often don't recognise them ([PMC4811594](https://pmc.ncbi.nlm.nih.gov/articles/PMC4811594)). Signs: fever, discharge, redness, wound opening, pain ([NCT02767011](https://cdn.clinicaltrials.gov/large-docs/11/NCT02767011/Prot_SAP_000.pdf)) | Ask about specific wound signs. These become the red-flag rules. |
| Patients with complications reported **higher pain**, while single vitals didn't separate the groups ([PMC7914037](https://pmc.ncbi.nlm.nih.gov/articles/PMC7914037)) | Track **trends**, not one-off numbers |
| Only **25%** of patients in Indian hospitals understood all their post-discharge care ([Humphries 2020](https://research.birmingham.ac.uk/files/95028221/Humphries_et_al_Investigating_discharge_communication_PLoS_ONE_2020.pdf), [PMC6498929](https://pmc.ncbi.nlm.nih.gov/articles/PMC6498929)) | Simple daily plan in the patient's language |
| Daily electronic symptom reporting with alerts **reduced avoidable urgent-care visits** in an RCT ([PubMed 34132697](https://pubmed.ncbi.nlm.nih.gov/34132697)) | Daily check-in plus alerts is a proven pattern |
| Anxiety and depression are **associated with** more complications and readmissions ([OSU/Ann Surg](https://cancer.osu.edu/find-a-scientific-publication/the-impact-of-mental-illness-on-postoperative-outcomes-among-medicare-beneficiaries-a-missed-opportunity-to-help-surgical-patients), [Manchester](https://www.manchester.ac.uk/discover/news/psychological-problems-may-increase-surgery-complications/)). About 5–7% of patients worsen over 30 days ([PMC11718366](https://pmc.ncbi.nlm.nih.gov/articles/PMC11718366)). | **Emotion layer.** The evidence is observational, so emotion is a *reason to check in*, never a diagnosis. |

**Sharpened statement:** for an adult in the first 14 days at home after planned surgery, turn the discharge instructions into a daily plan, check in daily in their language, and detect **physical warning signs, emotional decline and silence** early, with a **traceable reason for every alert** and **no diagnosis by the tool**.

**Demo patient:** Ravi Kumar, 58 (fictional), after a total knee replacement, with type 2 diabetes and hypertension. That gives wound and infection risk, DVT risk, pain-driven low mood and possible medicine clashes. Languages: English, Hindi, Telugu.

**Users:** patient or caregiver (today's tasks, a quick reply, clear next step) · nurse (who needs attention first and why, in the patient's words) · surgeon (approve the plan).

**Success criteria:**
1. Discharge text becomes an approved plan in under 30 seconds.
2. A check-in becomes a status in under 6 seconds.
3. 100% of scripted red-flag cases go 🔴 (pytest).
4. Emotion accuracy ≥ 80% on 40 hand-written replies.
5. Silence gets escalated.
6. It's deployed at a public URL with synthetic data only.

---

## 2. AI technology choices

**Rule:** the LLM reads language, vectors produce numbers we can track, and plain rules make the safety decision.

| Job | Tech | Why |
|---|---|---|
| Discharge → task plan, red flags, possible clashes | ⭐ **GEMINI** `gemini-3.8-flash`, structured JSON | Messy text into a strict schema, in one call |
| Reply → typed symptoms, evidence quotes, mood label, English translation, supportive line | ⭐ **GEMINI** `gemini-3.8-flash`, structured JSON | Vague, code-mixed replies ("thoda bukhar hai") need an LLM. One call does everything. |
| Reply → **emotion vector** scores | ⭐ **GEMINI** `gemini-embedding-2` + numpy | The same input always gives the same number, so it's trackable over days. Multilingual, cheap, explainable through the nearest anchor. |
| 🟢/🟡/🔴 decision | Plain Python rule table | Predictable, testable, auditable. **Gemini never decides.** |
| Questions, urgent and crisis messages | Hand-written strings in 3 languages | Urgent wording must never drift. Zero calls. |

**Models** (checked on the Gemini models page, 18 Dec 2026): `gemini-3.8-flash` and `gemini-embedding-2`. Fallbacks: `gemini-3.6-flash`, `gemini-3.5-flash-lite` (if latency or quota is tight) and `gemini-embedding-001`. All IDs live in `config.py`.

**Why emotion vectors and not just "ask Gemini"?** We use both. The embedding score is numeric and repeatable, so drift against a personal baseline means something. Gemini's `mood` label is a second opinion. ~~An emotion rule only fires when the two agree.~~ *Build-day update, measured in COMPARISON.md:* Gemini's label reads replies better, so it decides; when the vectors disagree, Gemini re-reads the reply, and when Gemini fails the vectors still detect crisis.

> **Pitch line:** "Interpretability research has found emotion concepts represented as directions inside language models. We build explicit emotion directions in Gemini's embedding space and measure each reply against them, day by day, relative to the patient's own baseline."

---

## 3. Requirements

### 3.1 Functional

| ID | Requirement | Pri |
|---|---|---|
| FR1 | Create a patient (name, age, surgery, conditions, language). Paste the discharge text, Gemini builds the task plan, the nurse **edits** it in a table and **approves** it. Possible clashes are shown as warnings. | MUST |
| FR2 | Patient page: today's tasks (`text_local`) plus the check-in prompt in their language. Free-text reply in English, Hindi, Telugu or a mix. | MUST |
| FR3 | One Gemini call per reply → typed symptoms, verified evidence quotes, mood, translation, supportive line | MUST |
| FR4 | EmotionEngine → scores, valence, nearest anchor. Drift against the personal baseline. | MUST |
| FR5 | Rule table → status plus reasons (rule ID, message, patient quote) | MUST |
| FR6 | Patient reply: 🟢 supportive line + today's tasks · 🟡 supportive line + "a nurse will call you today" · 🔴 fixed urgent message (108) · crisis: fixed message with helplines · unclear reply: clarifying prompt | MUST |
| FR7 | "Advance day" → missed check-in rows: 1 missed day 🟡, 2 in a row 🔴 | MUST |
| FR8 | Dashboard: patients sorted by worst unacknowledged status. Detail view with reasons, quotes, valence and pain charts. Review form (set status, note, acknowledge). | MUST |
| FR9 | AI failure → 🟡 "review manually". Crisis keywords still checked locally. | MUST |
| FR10 | Demo page: advance day, play the scripted reply for today, reset | MUST |
| FR11 | Voice-note reply: `st.audio_input` → the same Gemini call with an audio part | COULD |
| FR12 | Discharge as photo or PDF: `st.file_uploader` → the same plan call with a file part (no change to `ai.py`, because `ask()` takes `*contents`) | COULD |

### 3.2 Non-functional

- **Safety:** no diagnosis, no medicine changes, no advice outside the approved plan. Fail toward escalation. A "Prototype, not a medical device" caption is shown.
- **Explainability:** every alert shows rule, message, quote and day.
- **Privacy:** synthetic data only. Key in `.env` or Streamlit secrets, never committed.
- **Latency and quota:** **2 API calls per check-in** (1 generate + 1 embed). About 120 anchor embeddings are built once and committed. Check per-model free-tier limits on the AI Studio rate-limit dashboard at hour 0, because they aren't in the docs.
- **Testability:** rules and emotion maths are tested with no API key (fake embed function, hand-built `Checkin` objects).

### 3.3 Out of scope

Real patient data, logins, real SMS or WhatsApp, voice-tone emotion, Alexa or Siri (future vision), FastAPI.

---

## 4. High-level design

```mermaid
flowchart LR
  subgraph APP["server.py (FastAPI) + static/index.html (thin UI only)"]
    ADM["Admin: create + edit/approve plan"]
    PAT["Patient: today's tasks + check-in"]
    DASH["Care team: queue, reasons, charts, review"]
    DEMO["Demo: advance day, scripted replies"]
  end
  subgraph CORE["recoverai/ package"]
    PIPE["pipeline.run_checkin()"]
    AI["ai.py: ask(), build_plan(), analyze(), embed()"]
    EMO["emotion.py: EmotionEngine (standalone SDK)"]
    RUL["rules.py: RULES table + assess()"]
    DB["db.py: sqlite, 2 tables"]
  end
  G["⭐ Gemini API: 3.8-flash, embedding-2"]
  NPZ[("data/emotions.npz")]
  ADM --> AI
  ADM --> DB
  PAT --> PIPE
  DEMO --> PIPE
  DEMO --> DB
  PIPE --> AI
  PIPE --> EMO
  PIPE --> RUL
  PIPE --> DB
  DASH --> DB
  EMO -. "embed() injected" .-> AI
  EMO --- NPZ
  AI --> G
```

**Check-in flow:** `run_checkin(pid, reply)` does `ai.analyze` (⭐ 1 call, with quotes verified), then `engine.score` (⭐ 1 embed), then `rules.assess(today, history)`, then `db.save`, then builds the patient message. On any exception: 🟡, plus a local crisis keyword check.

**Silence flow:** `db.advance_day()` increments the day for each patient. If yesterday has no row, it inserts a missed row (🟡, or 🔴 when the day before was also missed).

**Stack:** Python 3.11+ · `google-genai` · `pydantic` v2 · `numpy` · `tenacity` · `pyyaml` · `fastapi` + `uvicorn` · `sqlite3` (stdlib) · `pytest`. UI: one static HTML page, vanilla JS, Scrolltide UI tokens, plain-SVG charts, no build step. Deploy on Render (or any host that runs `uvicorn`).

> **Build-day change (19 Dec):** the UI moved from Streamlit to FastAPI plus one HTML page, so it could follow the Scrolltide UI style (accessible tokens, SVG charts, responsive layout). The `recoverai/` core is unchanged. Streamlit-specific items (rows 15 and 21 of the review log, §5.10 notes) now map to: draft plan kept in page state, editable task table as plain inputs.

---

## 5. Low-level design

### 5.1 Files and line budgets (about 550 lines in total)

```
recoverai/
  config.py     ~35   model IDs, thresholds, hand-written messages (3 langs), crisis words
  models.py     ~45   Pydantic: Gemini-facing schemas (the contract)
  ai.py         ~60   Gemini client, prompts, quote verification, FAKE_AI mode
  emotion.py    ~50   EmotionEngine + `python -m recoverai.emotion build|eval`
  rules.py      ~50   RULES table + assess()
  db.py         ~45   sqlite, 2 tables, advance_day()
  pipeline.py   ~30   run_checkin() + patient_message()
server.py       ~95   FastAPI endpoints + seed
static/index.html ~250 Care team / Patient / New patient views (Scrolltide UI tokens, SVG charts)
tests/          ~60   test_rules.py, test_emotion.py
data/           ravi_discharge.txt · ravi_plan.json · fake_checkin.json · anchors.yaml · emotions.npz · emotion_eval.csv · demo_script.json
README.md · requirements.txt · .env.example
```

**Lazy-senior rules for the team:**
1. **Pydantic models are the single source of truth.** They serve as the Gemini schema, the validation and the DB serialisation (`model_dump_json`). No duplicate types.
2. **Data over code.** Rules, messages and anchors are tables. Adding a rule means adding one line.
3. **No classes where a function works.** The only class is `EmotionEngine`, because it's the SDK surface.
4. **Lean on libraries:** `tenacity` for retries, `difflib` for fuzzy matching, `st.data_editor` for editing, `st.line_chart` for charts, `IntEnum` so that `max()` gives the worst status.
5. **No ORM, no async, no custom CSS, no config framework, no logging framework.**

### 5.2 Contracts (agree on these at 0:00, then build in parallel)

```python
ai.build_plan(discharge: str, lang: str) -> CarePlan
ai.analyze(reply: str, plan: CarePlan, day: int, lang: str) -> tuple[Checkin, list[str]]   # list = unverified fields
ai.embed(texts: list[str]) -> np.ndarray                                                     # (n, 768), unit-norm
EmotionEngine.load(embed, path).score(text) -> {"scores", "top", "valence", "nearest"}
rules.assess(reply, c: Checkin, bad: list[str], emo: dict, hist: list[dict]) -> tuple[Status, list[dict]]
pipeline.run_checkin(pid: int, reply: str, engine) -> tuple[Status, list[dict], str]       # str = message to patient
db: add_patient · patient · patients · history(pid, before) · save · review · advance_day
hit dict = {"id", "level", "msg", "quote"}    history row = db row + parsed "checkin", "emotion", "hits"
```

With `FAKE_AI=1`, `ai.*` returns canned data from `data/`, so the UI and rules work without a key.

### 5.3 `models.py`: the contract

```python
from enum import IntEnum
from typing import Literal
from pydantic import BaseModel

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
    mood: Literal["calm", "anxious", "low_mood", "hopeless", "crisis"]
    unexpected: bool
    evidence: list[Evidence]
    support_line: str                                         # 1–2 warm sentences, patient's language, no medical advice

CLAIMS = set(Checkin.model_fields) - {"english", "mood", "unexpected", "evidence", "support_line"}
```

### 5.4 `ai.py`: every Gemini call in one place

```python
import os, re
from difflib import SequenceMatcher
import numpy as np
from google import genai
from tenacity import retry, stop_after_attempt, wait_exponential
from .config import MODEL, EMBED_MODEL, LANGS
from .models import CarePlan, Checkin, CLAIMS

FAKE = os.getenv("FAKE_AI") == "1"
client = None if FAKE else genai.Client()                     # reads GEMINI_API_KEY
retry3 = retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)

PLAN_PROMPT = """Convert these discharge instructions into home-care tasks for days 1-14.
Use ONLY what the text says; never invent medicines, doses or advice. text_local = same task in {lang}, simple words.
red_flags: warning signs the text says need urgent care. possible_conflicts: instructions that may clash
(e.g. a painkiller vs a stated condition), phrased as questions for the care team. unclear: anything ambiguous."""

CHECKIN_PROMPT = """Day {day} after surgery. The patient replied to a daily check-in (may be English, Hindi, Telugu or mixed).
Set a field only if the reply says so; never infer. For EVERY true/non-null field add evidence with the exact words
copied from the reply in the same script. Convert °F to °C. plan_red_flags_hit: only from {flags}.
mood: the patient's emotional state. unexpected: reply doesn't address their health.
support_line: 1-2 warm sentences in {lang}; acknowledge feelings, no medical advice, no judgement of severity."""

@retry3
def ask(schema, *contents):
    r = client.models.generate_content(model=MODEL, contents=list(contents), config={
        "response_mime_type": "application/json", "response_schema": schema, "temperature": 0.1})
    return schema.model_validate_json(r.text)

def build_plan(discharge, lang):
    if FAKE: return CarePlan.model_validate_json(open("data/ravi_plan.json").read())
    return ask(CarePlan, PLAN_PROMPT.format(lang=LANGS[lang]), discharge)

norm = lambda s: " ".join(re.sub(r"[^\w\s.]", " ", s.casefold()).split())   # case, punctuation, spacing

def found(quote, text):                                       # exact after normalising, else ≥80% contiguous match
    q, t = norm(quote), norm(text)
    return bool(q) and (q in t or SequenceMatcher(None, q, t, autojunk=False).find_longest_match(0, len(q), 0, len(t)).size >= 0.8 * len(q))

def analyze(reply, plan, day, lang):
    c = (Checkin.model_validate_json(open("data/fake_checkin.json").read()) if FAKE else
         ask(Checkin, CHECKIN_PROMPT.format(day=day, flags=plan.red_flags, lang=LANGS[lang]), reply))
    ok = {e.field for e in c.evidence if found(e.quote, reply)}
    bad = [k for k, v in c.model_dump(include=CLAIMS).items() if v and k not in ok]
    for k in bad: setattr(c, k, type(getattr(c, k))() if isinstance(getattr(c, k), (bool, list)) else None)
    return c, bad                                             # unverified claims removed, then reported

@retry3
def _embed1(t):
    return client.models.embed_content(model=EMBED_MODEL, contents=f"task: classification | query: {t}",
                                       config={"output_dimensionality": 768}).embeddings[0].values

def embed(texts):                                             # embedding-2: no task_type; a list → ONE vector, so loop
    v = np.random.rand(len(texts), 768) if FAKE else np.array([_embed1(t) for t in texts])
    return v / np.linalg.norm(v, axis=1, keepdims=True)
```

> **Hour-0 smoke test (15 minutes, before anyone builds on this):**
> 1. `ask(Checkin, CHECKIN_PROMPT…, "thoda bukhar 100.8 hai, ghutne ke paas laal hai")` returns valid JSON with `temp_c≈38.2` and verified quotes.
> 2. `embed(["hi"]).shape == (1, 768)`.
>
> If structured output rejects the schema (`int | None` or `Literal`), simplify the type (`str`, then parse). If `generate_content` fails, switch the body of `ask()` to the Interactions API pattern from the docs (`client.interactions.create(..., response_format={"type":"text","mime_type":"application/json","schema": schema.model_json_schema()})`, read `.output_text`). Nothing else changes.

### 5.5 `emotion.py`: the emotion vectors (standalone, provider-agnostic SDK)

```python
"""Emotion vectors: each emotion = unit centroid of anchor-sentence embeddings. Pass any embed(list[str]) -> unit-norm array."""
import numpy as np

POS, NEG = "calm", ("anxious", "low_mood", "hopeless", "crisis")

class EmotionEngine:
    def __init__(self, embed, names, C, anchors, A):
        self.embed, self.names, self.C, self.anchors, self.A = embed, list(names), C, list(anchors), A

    @classmethod
    def build(cls, embed, anchors: dict[str, list[str]]):
        labels = np.array([k for k, v in anchors.items() for _ in v])
        A = embed(texts := [t for v in anchors.values() for t in v])
        C = np.stack([A[labels == k].mean(0) for k in anchors])
        return cls(embed, anchors, C / np.linalg.norm(C, axis=1, keepdims=True), texts, A)

    def save(self, path): np.savez(path, names=self.names, C=self.C, anchors=self.anchors, A=self.A)

    @classmethod
    def load(cls, embed, path):
        z = np.load(path); return cls(embed, z["names"].tolist(), z["C"], z["anchors"].tolist(), z["A"])

    def score(self, text: str, tau: float = 0.05) -> dict:
        v = self.embed([text])[0]
        p = np.exp(self.C @ v / tau); p /= p.sum()
        s = dict(zip(self.names, p.round(3).tolist()))
        return {"scores": s, "top": max(s, key=s.get), "valence": round(s[POS] - sum(s[n] for n in NEG), 3),
                "nearest": self.anchors[int(np.argmax(self.A @ v))]}

    @staticmethod
    def drifts(vals: list[float]) -> list[float | None]:      # vs personal baseline = mean of first 2 check-ins
        return [None] * len(vals) if len(vals) < 3 else [None, None] + [v - (vals[0] + vals[1]) / 2 for v in vals[2:]]

if __name__ == "__main__":                                    # python -m recoverai.emotion build|eval
    import sys, csv, yaml
    from .ai import embed
    if sys.argv[1] == "build":
        EmotionEngine.build(embed, yaml.safe_load(open("data/anchors.yaml"))).save("data/emotions.npz")
    else:
        e, rows = EmotionEngine.load(embed, "data/emotions.npz"), list(csv.DictReader(open("data/emotion_eval.csv")))
        hits = [({"crisis": "hopeless"}.get(t := e.score(r["text"])["top"], t) == r["label"], r["text"], t) for r in rows]
        [print("MISS", txt, "->", t) for ok, txt, t in hits if not ok]
        print(f"accuracy {sum(h[0] for h in hits) / len(hits):.0%} on {len(rows)}")
```

**`anchors.yaml`:** 5 keys (`calm`, `anxious`, `low_mood`, `hopeless`, `crisis`), each with about 24 short sentences mixing en, hi and te (romanised and native script). Include **pain idioms under `calm` or `low_mood`** ("dard se jaan nikal rahi hai") so that they don't land in `crisis`. Tune `tau` with the eval script: lower is sharper.

**`emotion_eval.csv`:** `text,label` with 40 rows, labels `calm|anxious|low_mood|hopeless`, **written by hand by the team**, not generated.

### 5.6 `rules.py`: table-driven, deterministic

```python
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
    ("R-PAIN-TREND", S.RED,   "pain", lambda x: len(x.pain) > 2 and x.pain[-3] < x.pain[-2] < x.pain[-1], "Pain rising 3 check-ins in a row"),
    ("R-FEVER?",     S.AMBER, "fever", lambda x: x.c.fever and x.c.temp_c is None, "Fever reported, no reading"),
    ("R-PAIN",       S.AMBER, "pain", lambda x: (x.c.pain or 0) >= PAIN_HIGH or (len(x.pain) > 1 and x.pain[-1] - x.pain[-2] >= 2), "High or sharply rising pain"),
    ("R-REDNESS",    S.AMBER, "wound_redness", lambda x: x.c.wound_redness, "Wound redness"),
    ("R-SUGAR",      S.AMBER, "sugar_mgdl", lambda x: (x.c.sugar_mgdl or 0) > SUGAR_MGDL, "Blood sugar > 250 mg/dL"),
    ("R-MEDS",       S.AMBER, "missed_medicine", lambda x: x.c.missed_medicine, "Missed medicine"),
    ("R-EATSLEEP",   S.AMBER, "poor_appetite", lambda x: x.eat2, "Poor appetite/sleep 2 check-ins running"),
    ("E-HOPELESS",   S.AMBER, None, lambda x: x.agree and x.e["top"] == "hopeless", "Hopeless language"),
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
           agree=emo["top"] != "calm" and c.mood != "calm",      # emotion rules fire only when BOTH signals say negative
           pain=[p for p in [h["checkin"]["pain"] for h in past] + [c.pain] if p is not None],
           drift=d[-1] is not None and d[-1] <= DRIFT,
           drift3=len(d) > 2 and all(v is not None and v <= DRIFT for v in d[-3:]),
           eat2=bool(past) and neg(c.model_dump()) and neg(past[-1]["checkin"]))
    for rid, lvl, field, cond, msg in RULES:
        if cond(x): x.hits.append({"id": rid, "level": int(lvl), "msg": msg,
                                   "quote": next((e.quote for e in c.evidence if e.field == field), None)})
    return S(max((h["level"] for h in x.hits), default=0)), x.hits
```

**Guarantees:** emotion alone reaches 🔴 only through crisis or a drop sustained over 3 check-ins. Hallucinated symptoms are removed and flagged. Missed days don't break the trend maths.

### 5.7 `db.py`: 2 tables, JSON columns

```python
import json, sqlite3
from .models import Status as S

DB = sqlite3.connect("recoverai.db", check_same_thread=False); DB.row_factory = sqlite3.Row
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
```

Note: `seen` keeps the last row per day by insertion order, so a day with a real reply is never treated as missed.

### 5.8 `pipeline.py`: glue (UI and demo both call this)

```python
from . import ai, db
from .config import MSG, CRISIS_WORDS
from .models import CarePlan, Status as S
from .rules import assess

def run_checkin(pid, reply, engine):
    p = db.patient(pid); plan, lang, day = CarePlan.model_validate_json(p["plan"]), p["lang"], p["day"]
    try:
        c, bad = ai.analyze(reply, plan, day, lang)
        emo = engine.score(reply)
        status, hits = assess(reply, c, bad, emo, db.history(pid, before=day))
    except Exception as err:                                     # fail toward escalation, never silent green
        crisis = any(w in reply.casefold() for w in CRISIS_WORDS)
        c = emo = None
        status, hits = (S.RED if crisis else S.AMBER), [{"id": "C-CRISIS" if crisis else "S-AI-FAIL", "level": 2 if crisis else 1,
                                                         "msg": f"AI unavailable ({type(err).__name__}): review manually", "quote": None}]
    db.save(pid, day, reply, c, emo, status, hits)
    return status, hits, message(status, hits, c, plan, day, lang)

def message(status, hits, c, plan, day, lang):
    if any(h["id"] == "C-CRISIS" for h in hits): return MSG["crisis"][lang]
    if status == S.RED: return MSG["red"][lang]
    if c is None: return MSG["amber"][lang]
    if c.unexpected: return MSG["clarify"][lang]
    tail = MSG["amber"][lang] if status == S.AMBER else "\n".join(f"• {t.text_local} ({t.times})" for t in plan.today(day))
    return f"{c.support_line}\n\n{tail}"
```

### 5.9 `config.py`

```python
MODEL, EMBED_MODEL = "gemini-3.8-flash", "gemini-embedding-2"   # fallbacks: gemini-3.6-flash / gemini-embedding-001
LANGS = {"en": "English", "hi": "Hindi", "te": "Telugu"}
FEVER_C, SUGAR_MGDL, PAIN_HIGH, DRIFT, LOW_VALENCE = 38.0, 250, 7, -0.4, -0.5
CRISIS_WORDS = ["want to die", "kill myself", "end my life", "marna chahta", "jeena nahi chahta", "chanipovali"]  # extend; native scripts too
MSG = {  # hand-written; a native speaker checks hi/te before the demo
    "ask":     {"en": "How are you today? Pain (0-10)? Fever or temperature? Wound: redness, discharge? Calf pain or swelling? "
                      "Eating and sleeping okay? Took all medicines? And how are you feeling?", "hi": "...", "te": "..."},
    "amber":   {"en": "Thank you. A nurse will call you today to check on you.", "hi": "...", "te": "..."},
    "red":     {"en": "Please call your care team now. If you have chest pain, breathlessness or heavy bleeding, call 108 immediately.", "hi": "...", "te": "..."},
    "crisis":  {"en": "You are not alone. Please call Tele-MANAS 14416 (free, 24x7) or 108 now. Your care team has been alerted.", "hi": "...", "te": "..."},
    "clarify": {"en": "Sorry, I didn't understand. Could you tell me about your pain, fever and wound today?", "hi": "...", "te": "..."},
}
```

(Verify the helpline numbers before the demo: 108 is the emergency ambulance, Tele-MANAS 14416 is the national mental-health line.)

### 5.10 UI (as first planned in Streamlit; built as `server.py` + `static/index.html`, see the §4 build-day note)

```python
engine = st.cache_resource(lambda: EmotionEngine.load(ai.embed, "data/emotions.npz"))()
if not db.patients(): db.add_patient("Ravi Kumar", 58, "Total knee replacement", "T2 diabetes, hypertension", "hi",
                                     CarePlan.model_validate_json(open("data/ravi_plan.json").read()))   # seed: no API call at boot
page = st.sidebar.radio("Page", ["Care team", "Patient", "Admin", "Demo"]); st.sidebar.caption("Prototype, not a medical device")
```

- **Care team:** `st.dataframe(db.patients())` with status as an emoji. Selecting a patient shows `history(pid, all_rows=True)` → hits (msg + quote) for each row, `st.line_chart` of valence and pain by day, and a review form (`st.selectbox` status + `st.text_input` note → `db.review`).
- **Patient:** select patient → `plan.today(day)` as a list of `text_local` → `MSG["ask"][lang]` → `st.chat_input` → `run_checkin` → show the message.
- **Admin:** form + discharge text area → `st.session_state.draft = ai.build_plan(...)` → `st.data_editor(DataFrame(draft.tasks))` → `st.warning` for each item in `possible_conflicts` and `unclear` → **Approve** → `db.add_patient(...)`.
- **Demo:** `advance_day` button · "Play today's scripted reply" (`demo_script.json[day]` → `run_checkin`) · reset (delete the db file and rerun).

**Deploy:** set `GEMINI_API_KEY` as an environment variable on the host; start command `uvicorn server:app --host 0.0.0.0 --port $PORT`. Commit `data/emotions.npz` (built with the real key) and `data/ravi_plan.json`.

### 5.11 Tests (no API key needed)

- `test_rules.py`: build `Checkin(...)` objects by hand. One test for each red rule, plus "max level wins", "emotion alone ≠ 🔴 (except crisis or sustained)", "unverified claim → S-AI-CHECK", and "missed days skipped in trend".
- `test_emotion.py`: an `EmotionEngine.build` with a fake `embed` (one-hot vectors per class) gives the right `top`, valence in −1…1, and correct `drifts`.
- Live: `python -m recoverai.emotion eval` prints accuracy. Screenshot it for the README.

---

## 6. Where Gemini is used

| # | Where | Model | Calls |
|---|---|---|---|
| 1 | Discharge → tasks (en + local), red flags, **possible clashes**, unclear items | ⭐ `gemini-3.8-flash` (structured) | 1 per patient |
| 2 | Reply → typed symptoms, evidence quotes, mood, translation, supportive line | ⭐ `gemini-3.8-flash` (structured) | 1 per check-in |
| 3 | **Anchor sentences → emotion vectors** | ⭐ `gemini-embedding-2` | About 120, once, committed |
| 4 | **Reply → emotion vector** | ⭐ `gemini-embedding-2` | 1 per check-in |
| 5 | Drafting anchors (dev time, in AI Studio, not code) | ⭐ Gemini in AI Studio | Manual |
| 6 | *(COULD)* Voice note → same call #2 with an audio part (+ a `transcript` field for quote checks) | ⭐ `gemini-3.8-flash` | 1 per voice note |
| 7 | *(COULD)* Discharge photo or PDF → same call #1 with a file part | ⭐ `gemini-3.8-flash` | 1 per patient |

**Deliberately not Gemini:** the status decision, crisis keywords, missed check-ins and urgent or crisis messages.

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Free-tier quota or 429 errors mid-demo | 2 calls per check-in, cached anchors, `FAKE_AI` for development, `tenacity` backoff, recorded video as backup |
| Structured-output schema rejected | Hour-0 smoke test. Flat schema. Interactions API fallback in `ask()`. |
| Quote check rejects real claims (transliteration) | Prompt asks for the same script. 80% fuzzy threshold. Shows as 🟡 review, never silently dropped. |
| Idioms ("pain is killing me") scored as crisis | Idiom anchors under non-crisis keys. A crisis false positive still fails safe (nurse calls). |
| Streamlit rerun loses state | `session_state` for the draft, `cache_resource` for engine and client |
| Deploy resets SQLite | Seed from committed JSON on boot |
| Hindi or Telugu message errors | Native speaker checks `MSG` and anchors at about hour 5 |

---

## 8. Build plan (8 hours, 3 people)

| Time | A: AI | B: Rules + data | C: App + deploy |
|---|---|---|---|
| 0:00–0:30 | Key, quota check, **hour-0 smoke test** | Repo, `models.py` + `config.py` (**the contract**), `requirements.txt` | `db.py`, Streamlit skeleton, `FAKE_AI=1` running |
| 0:30–2:00 | `ai.py` (plan + analyze), test on `ravi_discharge.txt`, save `ravi_plan.json` | Write `ravi_discharge.txt`, draft anchors in AI Studio → `anchors.yaml`, hand-write `emotion_eval.csv` | Admin page (draft → edit → approve), Patient page |
| 2:00–3:30 | `emotion.py`, `build`, `eval`, tune `tau` | `rules.py` + `test_rules.py` | `pipeline.py`, Care-team dashboard |
| 3:30–4:30 | Fix extraction prompt issues from real replies | `demo_script.json` (days 1–6), `test_emotion.py` | Demo page, `advance_day`, charts |
| 4:30–5:30 | **Switch `FAKE_AI=0`. Full end-to-end with live Gemini. Run the demo script 3 times (all).** | | |
| 5:30–6:30 | Bug fixes; native-speaker check of `MSG` and anchors | README (problem, evidence, diagram, AI choices, eval score) | Deploy, test from a phone |
| 6:30–7:15 | COULD: voice **or** photo discharge (only if everything is green) | Record the 2–3 minute video | Final deploy check |
| 7:15–8:00 | **Buffer. Submit Google Form + MLH portal before 2:00 PM.** | | |

**Cut order:** COULD items → Telugu (keep en + hi) → charts (keep the table) → note field. **Never cut:** plan, check-in analysis, emotion vectors, rules, dashboard, deploy.

---

## 9. Demo script (2–3 minutes)

1. **Problem (20s):** 40% of complications happen at home, 25% of patients understand their discharge care, and mood predicts recovery.
2. **Onboard (20s):** discharge → plan in Hindi and English → a clash warning is shown → nurse edits and approves.
3. **Days 1–2 (15s):** normal replies, 🟢, and a baseline is set.
4. **Day 3 (30s):** "dard theek hai par khaane ka mann nahi, I'm tired of all this" → `low_mood`, nearest anchor shown → `E-DRIFT` 🟡 with the quote.
5. **Day 4 (30s):** "thoda bukhar 100.8, ghutne ke paas laal hai" → `R-FEVER` + `R-REDNESS` + `E+PHYS` 🔴. Nurse reviews.
6. **Days 5–6 (15s):** silence → `S-MISSED1` 🟡, then `S-MISSED2` 🔴.
7. **Trust (20s):** pytest green, emotion accuracy X%, hallucinated claims removed, Gemini never decides.
8. **Vision (10s):** `EmotionEngine` is provider-agnostic, the first piece of an emotion-aware SDK for health apps and voice assistants.

---

## 10. Judging criteria

| Criterion | Our answer |
|---|---|
| Problem & impact | Narrow, research-backed problem: days 1–14 at home, one realistic patient |
| AI implementation | Gemini at the core in 3 ways (structured extraction, embedding-based emotion vectors, multilingual generation), plus a measured evaluation |
| Working demo | Deployed URL, scripted 6-day story |
| Innovation | Emotion vectors with personal-baseline drift, emotion combined with physical signals, silence as a signal, hallucination guard |
| Presentation | Visible reason chain, accuracy number, safety story |

---

## Sources

[NPR](https://www.npr.org/sections/health-shots/2012/11/19/165488673/many-surgical-complications-show-up-after-patients-get-home) · [PMC4811594](https://pmc.ncbi.nlm.nih.gov/articles/PMC4811594) · [NCT02767011](https://cdn.clinicaltrials.gov/large-docs/11/NCT02767011/Prot_SAP_000.pdf) · [PMC7914037](https://pmc.ncbi.nlm.nih.gov/articles/PMC7914037) · [PubMed 34132697](https://pubmed.ncbi.nlm.nih.gov/34132697) · [Humphries 2020](https://research.birmingham.ac.uk/files/95028221/Humphries_et_al_Investigating_discharge_communication_PLoS_ONE_2020.pdf) · [PMC6498929](https://pmc.ncbi.nlm.nih.gov/articles/PMC6498929) · [OSU/Ann Surg](https://cancer.osu.edu/find-a-scientific-publication/the-impact-of-mental-illness-on-postoperative-outcomes-among-medicare-beneficiaries-a-missed-opportunity-to-help-surgical-patients) · [Manchester](https://www.manchester.ac.uk/discover/news/psychological-problems-may-increase-surgery-complications/) · [PMC11718366](https://pmc.ncbi.nlm.nih.gov/articles/PMC11718366) · Gemini docs: [models](https://ai.google.dev/gemini-api/docs/models), [embeddings](https://ai.google.dev/gemini-api/docs/embeddings), [structured output](https://ai.google.dev/gemini-api/docs/structured-output), [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), [audio](https://ai.google.dev/gemini/docs/audio)
