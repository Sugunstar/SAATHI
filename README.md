# SAATHI: catching trouble after surgery, at home

**S**urgical **A**ftercare **A**ssistant **T**hat **H**ears **I**n-language. *Saathi* means "companion" in Hindi: no patient recovers alone.

**EPOCH ZERO 2026 · Domain: AI for Healthcare · Problem statement 2.2: Home Alone After Surgery**

More than 40% of surgical complications show up after the patient is home, and in Indian hospitals only about 25% of patients understand all of their discharge instructions. SAATHI turns a discharge summary into a simple day-by-day plan in the patient's language. It then checks in every day and reads each reply for **physical warning signs, emotional decline and silence**. The care team gets a queue sorted by who needs attention first, and every flag shows the rule that fired and the patient's own words. The AI never diagnoses: it flags, explains and escalates, and clinicians decide.

> All data is synthetic. This is a prototype, not a medical device.

## How the AI works

| Step | AI | Why |
|---|---|---|
| Discharge summary → task plan (English + patient language), red flags, **possible medicine clashes** | Gemini `gemini-3.8-flash`, structured JSON output | Turns messy clinical text into a strict schema in one call |
| Daily reply → typed symptoms (temperature in °C, pain 0–10, wound signs…), **evidence quotes**, mood label, supportive line | Gemini `gemini-3.8-flash`, structured JSON output | Handles vague, code-mixed replies ("thoda bukhar 100.8 hai"). Every claimed symptom must quote the reply, and quotes are verified in code, so a made-up symptom is removed and flagged for review. |
| Reply → **emotion vector** scores and valence, compared with the patient's own baseline | Gemini `gemini-embedding-2` + numpy | Each emotion (calm, anxious, low mood, hopeless, crisis) is the centroid of about 15–20 multilingual anchor sentences. A reply is scored by cosine similarity, which is repeatable, cheap and trackable over days. |
| 🟢 / 🟡 / 🔴 decision | **No LLM**: a table of deterministic rules | Safety decisions must be predictable and testable. Emotion rules fire only when the embedding *and* Gemini's mood label both say negative. |

That's 2 API calls per check-in. Urgent and crisis messages are hand-written per language, never generated.

**What the emotion vectors add (measured in [COMPARISON.md](COMPARISON.md)):** Gemini reads single replies better than the vectors do, so the vectors don't overrule it. Instead, when the vectors' emotion differs from Gemini's, Gemini reads the reply a second time. On 68 test replies this fixed all 3 crisis replies Gemini had softened to "hopeless", for 13 extra calls instead of 68. The vectors also give a mood score the dashboard can chart, and they keep detecting crisis when Gemini is unavailable.

**Same test on both providers** (68 synthetic replies; [COMPARISON.md](COMPARISON.md) for Gemini, [COMPARISON_nim.md](COMPARISON_nim.md) for NVIDIA NIM):

| | Gemini (flash-lite + embedding-2) | NIM (qwen4-35b-a3b + nemotron-embed-8b) |
|---|---|---|
| Emotion table on its own: exact emotion / right flag decision | 84% / 90% | 81% / 88% |
| LLM on its own: exact emotion / crisis named as crisis | 94% / 8 of 12 | 88% / 6 of 12 |
| LLM re-reads where the vectors disagree | 99% / 11 of 12, using 13 extra calls | 93% / 9 of 12, using 14 extra calls |
| LLM re-reads every reply (68 extra calls) | 100% / 12 of 12 | 93% / 9 of 12 |

On both providers, letting the vectors choose which replies get a second look recovers most or all of the benefit of re-reading everything, for about a fifth of the calls.

**Resilience:** if a model is overloaded, calls fall back from `gemini-3.8-flash` to `gemini-3.6-flash` to `gemini-3.5-flash-lite`, with a 60-second timeout and retries. If the AI still fails, the check-in is escalated to 🟡 for manual review, and the emotion vectors (a separate embedding quota) still check for crisis: they caught 9 of 12 crisis replies in testing, where the keyword list caught 0. Identical requests are answered from a local cache (`data/gemini_cache.db`), so scripted demo replies replay instantly and spend no quota. New free-text replies always go to Gemini.

## Architecture

```
static/index.html  ── fetch ──>  server.py (FastAPI)  ──>  saathi/pipeline.run_checkin()
 Care team · Patient · New patient                          ├─ ai.py       Gemini: plan, analysis, embeddings
                                                            ├─ emotion.py  EmotionEngine (provider-agnostic)
                                                            ├─ rules.py    RULES table → status + reasons
                                                            └─ db.py       SQLite (patients, check-ins)
```

Full requirements and high- and low-level design: [PLAN.md](PLAN.md).

## Run it

```bash
uv venv .venv && uv pip install -r requirements.txt --python .venv/bin/python
cp .env.example .env            # then put your key in GEMINI_API_KEY=
.venv/bin/python -m saathi.emotion build      # embed the anchor sentences once → data/emotions.npz
.venv/bin/python -m saathi.emotion eval       # accuracy on 40 labelled replies
.venv/bin/python -m saathi.compare            # vectors vs plain Gemini vs both → COMPARISON.md
.venv/bin/uvicorn server:app --port 8765         # open http://localhost:8765
```

Without a key, run with `FAKE_AI=1`. The app then uses canned analysis and random embeddings, so the UI and the rules still work.

## Emotion map (for the judges)

The **Emotion map** tab shows the emotion table on both embedding models side by side: Gemini (`gemini-embedding-2`, 768 dimensions) and NVIDIA NIM (`nemotron-3.5-embed-8b`, 4096 dimensions). Each dot is one of the 86 example sentences, placed on the plane where that model's five emotion centres differ most, with calm on the left and anxious at the top on both maps. Ravi's Days 1–4 are drawn as a path. Type any patient reply and it lands as a ★ on both maps, with both models' emotion scores and closest example sentence. Each map also shows its measured scores (leave-one-out, and the 68-reply test).

Each provider needs its own key to place *new* text; sentences it has embedded before come from the cache. Endpoints: `GET /api/emotion-map`, `POST /api/emotion-map/score`.

## Patient medical history

Each patient has a medical record in its own tables, separate from the check-ins: `profiles` (blood group, height, weight, smoking, alcohol, pregnancy, allergy status), `allergies`, `conditions`, `procedures` (past surgeries) and `prescriptions` (current and past, with why each was stopped). Deleting a patient deletes their record.

- **Validated on every save** (`saathi.models.MedicalRecord`): the allergy status must match the allergy list ("no known allergies" is different from "not recorded"), a stopped prescription needs an end date and a reason, dates must be real.
- **Saved all or nothing:** `PUT /api/patients/{id}/record` replaces the whole record in one transaction; a failed save leaves the old record untouched.
- **Shown first in the doctor's panel:** allergies in red, then current medicines, conditions, past surgeries, profile and past prescriptions.
- **Mock data** for the three demo patients is in `data/medical_records.json` (synthetic). It matches each patient's discharge plan and is added at startup to any patient that has no record yet; an existing record is never overwritten.

## Switch provider: Gemini or NVIDIA NIM

Everything that calls AI (replies, plans, second look and the emotion embeddings) follows one setting. Put the key and the switch in `.env`:

```bash
AI_PROVIDER=nim                 # default: gemini
NVIDIA_API_KEY=nvapi-...        # from build.nvidia.com
```

Each provider has its own emotion table, cache entries and comparison report, so results never mix. An emotion table only works with the embedding model that built it, and the app refuses a mismatched one. Build NIM's table once, then test it:

```bash
AI_PROVIDER=nim .venv/bin/python -m saathi.emotion build      # → data/emotions_nim.npz
AI_PROVIDER=nim .venv/bin/python -m saathi.emotion eval
AI_PROVIDER=nim .venv/bin/python -m saathi.compare --fresh    # → COMPARISON_nim.md
AI_PROVIDER=nim .venv/bin/python -m pytest -q tests/test_live.py
AI_PROVIDER=nim .venv/bin/uvicorn server:app --port 8765         # header shows "AI: NVIDIA NIM"
```

Models default to `qwen/qwen4-35b-a3b` (then `nvidia/nemotron-3.5-lightning-30b-a3b`) and `nvidia/nemotron-3.5-embed-8b`; override them with `NIM_MODELS` and `NIM_EMBED_MODEL`.

## Tests

```bash
FAKE_AI=1 .venv/bin/python -m pytest -q          # rules, emotion maths, db + pipeline (no key needed)
.venv/bin/python -m pytest -q tests/test_live.py # live Gemini smoke test (needs the key)
```

## Demo script

1. **Care team** shows the queue, with seeded patients.
2. **New patient → Use sample discharge → Generate plan with Gemini.** Possible clashes appear (ibuprofen with rivaroxaban). Edit the plan, then approve it.
3. Select Ravi, then use **Play scripted reply** for days 1 and 2 (🟢, which sets the mood baseline), clicking **Advance day** after each.
4. Day 3: "dard theek hai par khaane ka mann nahi, I'm tired of all this" gives low mood and a mood drop against the baseline: 🟡.
5. Day 4: "thoda bukhar 100.8 hai, ghutne ke paas laal hai…" gives fever, redness, and a mood drop combined with a physical sign: 🔴, with quotes.
6. Advance two days with no reply: 🟡, then 🔴 for silence.

## Layout

`saathi/` core package (about 290 lines) · `server.py` HTTP layer · `static/index.html` UI · `data/` synthetic discharge, plans, anchors, eval set, demo script · `tests/` unit, integration and live tests.
