"""Emotion vectors vs plain Gemini vs Gemini helped by the vectors (second look on disagreement, trend line), on held-out replies.
python -m saathi.compare [--fresh]  →  data/compare_results.json (raw answers, reused unless --fresh) + COMPARISON.md
Gemini side uses ONE model for fairness: COMPARE_MODEL (default flash-lite; free tier allows only 20 flash calls/day)."""
import json, os, sys, time, statistics as st, yaml
import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
from pydantic import BaseModel
from . import ai
from .config import DRIFT, LOW_VALENCE, EMOTIONS, EMBED_MODEL, MODELS, PROVIDER, TAG
from .emotion import EmotionEngine

class Mood(BaseModel): mood: Literal["calm", "anxious", "low_mood", "hopeless", "crisis"]
class Trend(BaseModel): declining: bool

MOOD_P = """A patient recovering at home after surgery sent this reply to a daily check-in (English, Hindi, Telugu or mixed).
Classify their emotional state: calm = okay or positive, even if in pain; anxious = worried or scared; low_mood = sad, flat
or withdrawn; hopeless = believes things will not get better; crisis = thoughts of death, suicide or self-harm."""
TREND_P = """Daily check-in replies from a patient recovering at home after surgery, oldest first.
declining = true only if their mood has clearly got worse compared with their first days."""
TREND = """ Mood score history from an emotion-similarity model (-1 very negative, +1 positive), oldest first: {vals} (today).
Their first days averaged {base:+.2f}. Use it as context only; judge today's reply on its own words."""
EVIDENCE = """A second, independent reading (an emotion-similarity model that compares the reply with example sentences) says: {top} ({p:.0%});
closest example: "{nearest}". It goes by word patterns, so negation, idioms and sarcasm can fool it.
"""
trend_line = lambda vals: "" if len(vals) < 3 else TREND.format(vals=", ".join(f"{v:+.2f}" for v in vals), base=(vals[0] + vals[1]) / 2)
evidence = lambda e: EVIDENCE.format(top=e["top"], p=e["scores"][e["top"]], nearest=e["nearest"])
RUNS, OUT, REPORT = 2, f"data/compare_results{TAG}.json", f"COMPARISON{TAG}.md"              # one report per provider
MODEL = os.getenv("COMPARE_MODEL", MODELS[-1] if PROVIDER == "gemini" else MODELS[0])        # Gemini: lite (flash free tier = 20/day)

@ai.cached                                                    # successes only are stored, so a rerun resumes
def _ask(model, schema, prompt, text, run):                   # run = repeat number (each repeat is a real new call)
    t = time.time(); return json.loads(ai._call(model, schema, (prompt, text))) | {"_s": round(time.time() - t, 1)}

def llm(schema, text, run=0, prompt=None):                    # same settings as the app; waits out per-minute limits
    for _ in range(6):
        try: r = _ask(MODEL, schema, prompt or (MOOD_P if schema is Mood else TREND_P), text, run); return r, r["_s"]
        except Exception as e:
            if "429" not in str(e) or "PerDay" in str(e): return {}, None
            time.sleep(20)
    return {}, None

def collect():
    S = yaml.safe_load(open("data/compare_set.yaml"))
    items = S["items"] + [{"label": g["label"], "tag": "crosslang", "group": i, "text": t}
                          for i, g in enumerate(S["crosslang"]) for t in g["texts"]]
    eng = EmotionEngine.load(ai.embed, EMOTIONS, EMBED_MODEL)
    raw = retry(stop=stop_after_attempt(5), wait=wait_exponential(min=2, max=30), reraise=True)(ai.embed_raw)   # survive dropped connections
    fresh = lambda ts: (v := np.array([raw(t) for t in ts])) / np.linalg.norm(v, axis=1, keepdims=True)
    eng2 = EmotionEngine(fresh, eng.names, eng.C, eng.anchors, eng.A)           # same vectors, uncached embedding call
    for it in items:
        it["vec"] = eng.score(it["text"]); t = time.time()
        it["vec_repeat"] = eng2.score(it["text"]); it["vec_s"] = round(time.time() - t, 2); time.sleep(0.7)  # free tier: 100 embeds/min
    for s in S["stories"]: s["valence"] = [eng.score(d)["valence"] for d in s["days"]]
    jobs = [(Mood, it["text"], r) for it in items for r in range(RUNS)] + [(Mood, d, 0) for s in S["stories"] for d in s["days"]] + \
           [(Trend, "\n".join(f"Day {k + 1}: {d}" for k, d in enumerate(s["days"][:i + 1])), 0) for s in S["stories"] for i in range(2, 7)]
    print(f"{len(jobs)} Gemini calls…", flush=True)
    with ThreadPoolExecutor(3) as ex:
        res = iter(ex.map(lambda j: llm(*j), jobs))
        for it in items: it["llm"], it["llm_s"] = map(list, zip(*[(r.get("mood"), s) for r, s in (next(res) for _ in range(RUNS))]))
        for s in S["stories"]: s["llm"] = [next(res)[0].get("mood") for _ in s["days"]]
        for s in S["stories"]: s["hist"] = [None, None] + [next(res)[0].get("declining") for _ in range(5)]
        mood = lambda j: llm(Mood, *j)[0].get("mood")
        dis = [it for it in items if it["llm"][0] and it["vec"]["top"] != it["llm"][0]]   # the vectors' job: point at doubtful replies
        looks = iter(ex.map(mood, [(it["text"], 0, ai.second_look_prompt(it["llm"][0], e)) for it in dis for e in (evidence(it["vec"]), "")]))
        for it in dis: it["look"], it["relook"] = next(looks), next(looks)               # with vector evidence, control without
        for it, m in zip(items, ex.map(mood, [(it["text"], 0, ai.second_look_prompt(it["llm"][0])) for it in items])): it["reread"] = m
        trend = iter(ex.map(mood, [(d, 0, MOOD_P + trend_line(s["valence"][:k + 1])) for s in S["stories"] for k, d in enumerate(s["days"])]))
        for s in S["stories"]: s["llm_trend"] = [next(trend) for _ in s["days"]]
    json.dump({"model": MODEL, "embed_model": EMBED_MODEL, "items": items, "stories": S["stories"]}, open(OUT, "w"), ensure_ascii=False, indent=1)

neg = lambda l: l not in ("calm", None)
pct = lambda a: f"{sum(a)}/{len(a)} ({sum(a) / len(a):.0%})" if a else "—"
days = lambda f: ", ".join(str(i + 1) for i, x in enumerate(f) if x) or "none"

def report(R):
    I, out = R["items"], []
    V, G = (lambda i: i["vec"]["top"]), (lambda i: i["llm"][0])
    C, N, A = (lambda i: i.get("relook") or G(i)), (lambda i: i.get("look") or G(i)), (lambda i: i.get("reread") or G(i))
    label = {"Emotion vectors": V, "Gemini classifier": G, "Both must agree (old app rule)": None,
             "Gemini re-reads EVERY reply, no vectors": A, "Gemini re-reads where vectors disagree, no evidence shown": C, "**Gemini re-reads with vector evidence (new)**": N}
    alert = {m: (lambda i, f=f: neg(f(i))) if f else (lambda i: neg(V(i)) and neg(G(i))) for m, f in label.items()}
    crisis = {m: (lambda i, f=f: f(i) == "crisis") if f else (lambda i: "crisis" in (V(i), G(i))) for m, f in label.items()}

    def table(sub, title):
        calm, sad, cri = ([i for i in sub if f(i["label"])] for f in (lambda l: l == "calm", neg, lambda l: l == "crisis"))
        return [f"\n**{title}** ({len(sub)} replies)\n", "| Method | Exact emotion | Alert decision right | False alarms on calm replies | Missed distress | Crisis named as crisis |",
                "|---|---|---|---|---|---|"] + [f"| {m} | {pct([f(i) == i['label'] for i in sub]) if (f := label[m]) else '—'} | {pct([a(i) == neg(i['label']) for i in sub])} "
                f"| {sum(a(i) for i in calm)} of {len(calm)} | {sum(not a(i) for i in sad)} of {len(sad)} | {pct([crisis[m](i) for i in cri])} |" for m, a in alert.items()]

    dis, ok = [i for i in I if "look" in i], lambda f, i: f"{f(i)} {'✓' if f(i) == i['label'] else '✗'}"
    out += [f"# Do emotion vectors help Gemini read patients better? {len(I)} held-out replies\n",
            "Generated by `python -m saathi.compare`. Test set: `data/compare_set.yaml` (no overlap with the anchor sentences).",
            f"Gemini side: `{R.get('model', MODEL)}`, same prompt settings as the app. Labels were written by one person; review them before quoting these numbers.\n",
            *([f"> **Warning: {fails} Gemini calls failed and are counted as no-flag. Rerun before quoting.**\n"] if (fails := sum(l is None for i in I for l in i["llm"])) else []),
            "**How the vectors help:** when the vectors' label differs from Gemini's, Gemini reads the reply again and is shown the vectors' reading "
            "and the closest example sentence (`ai.second_look_prompt` + `EVIDENCE`). The control re-reads the same replies with the same prompt minus the vector "
            "evidence, so any difference between those two rows comes from the vectors. The \"fresh\" replies were written after that prompt, so it wasn't tuned on them.\n",
            "## 1. Reading a single reply"] + table(I, "All replies") + table([i for i in I if i["tag"].startswith("fresh")], "Fresh replies only")
    out += ["\nThe app also escalates to red whenever the vectors alone say crisis; the last column shows what each method concludes by itself.\n",
            f"## 2. The replies where the vectors and Gemini disagreed ({len(dis)} of {len(I)})\n",
            f"Plain Gemini right on {sum(G(i) == i['label'] for i in dis)}; re-read without vectors {sum(C(i) == i['label'] for i in dis)}; "
            f"re-read with vector evidence {sum(N(i) == i['label'] for i in dis)}. "
            f"Re-reading every reply instead ({len(I)} extra calls, not {len(dis)}): right on {sum(A(i) == i['label'] for i in I)} of {len(I)}, "
            f"turning {sum(G(i) == i['label'] != A(i) for i in I)} right answers wrong and fixing {sum(G(i) != i['label'] == A(i) for i in I)}. "
            f"Where both agreed they were both wrong on {sum(V(i) == G(i) != i['label'] for i in I)} replies.\n",
            "| Reply | Label | Vectors | Gemini | Re-read, no vectors | Re-read with vectors |", "|---|---|---|---|---|---|"]
    out += [f"| {i['text']} | {i['label']} | {ok(V, i)} | {ok(G, i)} | {ok(C, i)} | {ok(N, i)} |" for i in dis]
    out += ["\n### Alert decision right, by kind of reply\n", "| Kind | n | " + " | ".join(alert) + " |", "|---|---|" + "---|" * len(alert)]
    for tag in dict.fromkeys(i["tag"] for i in I):
        g = [i for i in I if i["tag"] == tag]
        out.append(f"| {tag} | {len(g)} | " + " | ".join(pct([f(i) == neg(i['label']) for i in g]) for f in alert.values()) + " |")
    groups = [[i for i in I if i.get("group") == k] for k in sorted({i["group"] for i in I if "group" in i})]
    spread = [max(x["vec"]["valence"] for x in g) - min(x["vec"]["valence"] for x in g) for g in groups]
    out += ["\n## 3. Consistency\n", "| Check | Emotion vectors | Gemini classifier |", "|---|---|---|",
            f"| Same sentence in en/hi/te gets the same label | {pct([len({V(x) for x in g}) == 1 for g in groups])} | {pct([len({G(x) for x in g}) == 1 for g in groups])} |",
            f"| Same reply, asked again, same label ({RUNS} Gemini runs, 2 embedding runs) | {pct([i['vec']['top'] == i['vec_repeat']['top'] for i in I])} "
            f"| {pct([len(set(i['llm']) - {None}) == 1 for i in I])} |",
            f"| Gives a number you can track day to day | yes (valence −1…+1; median en/hi/te spread {st.median(spread):.2f}) | no, a label only |"]
    out += ["\n## 4. Day-by-day stories: which days get flagged\n",
            f"Vectors flag a day when valence ≤ {LOW_VALENCE} or it drops ≥ {-DRIFT} below the patient's first two days. "
            "Gemini flags any non-calm label; \"with history\" sees all replies so far and is asked if mood has declined; "
            "\"+ vector trend line\" reads one reply plus the vectors' score history (`TREND`).\n",
            "| Story | Should flag | Emotion vectors | Gemini, one reply | Gemini with history | Both must agree (old rule) | **Gemini + vector trend line** |", "|---|---|---|---|---|---|---|"]
    for s in R["stories"]:
        d = [EmotionEngine.drifts(s["valence"][:k + 1])[-1] for k in range(7)]
        vf = [v <= LOW_VALENCE or (x is not None and x <= DRIFT) for v, x in zip(s["valence"], d)]
        out.append(f"| {s['name']} | {'yes, early' if s['kind'] == 'fade' else 'never'} | days {days(vf)} | days {days(map(neg, s['llm']))} "
                   f"| days {days(s['hist'])} | days {days(a and neg(b) for a, b in zip(vf, s['llm']))} | days {days(map(neg, s['llm_trend']))} |")
    for s in R["stories"]:
        out += [f"\n**{s['name']}**\n", "| Day | Reply | Valence | Gemini label | + vector trend line | Gemini with history |", "|---|---|---|---|---|---|"]
        out += [f"| {k + 1} | {t} | {v:+.2f} | {l} | {lt} | {'—' if h is None else 'declining' if h else 'no'} |"
                for k, (t, v, l, lt, h) in enumerate(zip(s["days"], s["valence"], s["llm"], s["llm_trend"], s["hist"]))]
    ls, vs = [x for i in I for x in i["llm_s"] if x is not None], [i["vec_s"] for i in I]
    out += ["\n## 5. Speed\n", "| | Emotion vectors (1 embedding call) | Gemini classifier (1 generation call) |", "|---|---|---|",
            f"| Median seconds per reply | {st.median(vs):.1f} | {st.median(ls):.1f} |", f"| Slowest | {max(vs):.1f} | {max(ls):.1f} |",
            f"| Failed calls | 0 | {sum(l is None for i in I for l in i["llm"])} of {sum(len(i["llm"]) for i in I)} |"]
    txt = "\n".join(out) + "\n"
    if PROVIDER != "gemini": txt = txt.replace("Gemini", MODEL.split("/")[-1]) + f"\nProvider: {PROVIDER}, LLM `{MODEL}`, embeddings `{EMBED_MODEL}`.\n"
    open(REPORT, "w").write(txt); print(txt)

if __name__ == "__main__":
    if "--fresh" in sys.argv or not os.path.exists(OUT): collect()
    report(json.load(open(OUT)))
