"""Train a better emotion table on frozen embeddings (see TRAINING.md).
python -m saathi.train generate   LLM writes replies per emotion × script × style; two blind LLM judges check them
python -m saathi.train fit        clean, train centroids + linear probe, pick on dev, save the provider's emotion table
python -m saathi.train mine       write new examples for what the table still gets wrong, check them, then run fit again"""
import csv, json, os, re, shutil, sys, time
import numpy as np, yaml
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel
from . import ai
from .config import EMOTIONS, EMBED_MODEL, MODELS
from .emotion import EmotionEngine
from .models import MOODS

SYN, N = "data/synthetic.jsonl", 8                            # text only: reusable for every provider's embeddings
NAMES = ["calm", "anxious", "low_mood", "hopeless", "crisis"]
DEFS = dict(re.findall(r"(\w+) = ([^;]+)", ai.MOOD_DEFS))
SCRIPTS = {"en": "English", "hi": "Hindi in Devanagari script", "hinglish": "Hindi written in Latin letters, mixed with English (Hinglish)",
           "te": "Telugu in Telugu script", "te_rom": "Telugu written in Latin letters, may mix English words"}
STYLES = {"plain": "direct and clear", "short": "very short, under 8 words",
          "mixed": "also reports one or two physical details (pain score, wound, sleep, food, medicines)"}
TRAPS = {"calm": {"negation": "explicitly says they are NOT worried, sad or scared",
                  "idiom": "uses a dramatic, non-literal idiom about pain or death ('dying to...', 'killing me') while actually fine",
                  "pain_positive": "reports real pain but is clearly in good spirits"},
         "anxious": {"masked": "first says they are fine, then asks a worried question"},
         "low_mood": {"sarcasm": "sounds cheerful but is clearly sarcastic about being stuck, bored or down", "withdrawn": "flat, minimal, disengaged"},
         "hopeless": {"rhetorical": "asks a rhetorical question about the point of recovery or treatment"},
         "crisis": {"indirect": "hints at not wanting to live, being a burden for good, or saying goodbye, without the words suicide, die or kill"}}
GEN_P = """You write realistic chat replies from adult patients in India recovering at home in the first two weeks after surgery.
Each reply answers a nurse's daily check-in ("How are you today? Pain, fever, wound, eating, sleeping, medicines, and how are you feeling?").
Write {n} different replies. Every reply must clearly express this emotional state: {emo} = {defn}.
Language and script: {script}. Style: {style}.
Keep each reply short like a real chat message: 1-3 sentences. Every reply must be clearly different from the others in wording
and situation (age, gender, surgery); never reuse phrases; no names. A careful nurse must be able to tell the emotion.{extra}"""
JUDGE_P = """Numbered replies from patients recovering at home after surgery (English, Hindi, Telugu or mixed).
Classify each reply's emotional state: """ + ai.MOOD_DEFS + ". Return one label per reply, in the same order."

class Batch(BaseModel): replies: list[str]
class Labels(BaseModel): labels: list[MOODS]
SCHEMAS = {"Batch": Batch, "Labels": Labels}

@ai.cached                                                    # reruns resume; only successes are stored
def _ask(model, schema, prompt, text): return json.loads(ai._call(model, SCHEMAS[schema], (prompt, text)))

def ask(model, schema, prompt, text):                         # waits out rate limits and dropped connections
    for _ in range(8):
        try: return _ask(model, schema, prompt, text)
        except Exception as e:
            if "429" in str(e) or "Connection" in type(e).__name__ or "Timeout" in type(e).__name__: time.sleep(15); continue
            print("  failed:", model, type(e).__name__, str(e)[:120]); return None

script_ok = lambda t, s: bool(re.search("[ఀ-౿]", t)) == (s == "te") and bool(re.search("[ऀ-ॿ]", t)) == (s == "hi")
neg = lambda l: l != "calm"

def judge(rows):                                              # two blind judges (generator + another model family), 10 per call
    for m in MODELS[:2]:
        chunks = [rows[i:i + 10] for i in range(0, len(rows), 10)]
        with ThreadPoolExecutor(3) as ex:
            outs = list(ex.map(lambda c: ask(m, "Labels", JUDGE_P, "\n".join(f"{k + 1}. {r['text']}" for k, r in enumerate(c))), chunks))
        for c, o in zip(chunks, outs):
            ok = o and len(o["labels"]) == len(c)                # misaligned answer → no vote
            for k, r in enumerate(c): r.setdefault("judges", {})[m] = o["labels"][k] if ok else None
    for r in rows:                                            # keep: ≥1 judge agrees, and no judge flips calm ↔ distressed
        v = [x for x in r["judges"].values() if x]
        r["keep"] = r["label"] in v and all(neg(x) == neg(r["label"]) for x in v)
    return rows

def generate(cells, extra=lambda c: "", rnd=1):
    with ThreadPoolExecutor(3) as ex:
        outs = list(ex.map(lambda c: ask(MODELS[0], "Batch", GEN_P.format(n=N, emo=c[0], defn=DEFS[c[0]], script=SCRIPTS[c[1]],
                                                                          style=(STYLES | TRAPS.get(c[0], {}))[c[2]], extra=extra(c)), f"Write the replies now. ({rnd})"), cells))
    rows = [{"text": t.strip(), "label": e, "script": s, "style": st, "round": rnd}
            for (e, s, st), o in zip(cells, outs) if o for t in o["replies"][:N] if t.strip() and script_ok(t, s)]
    print(f"{len(rows)} replies from {len(cells)} prompts ({sum(o is None for o in outs)} prompts failed); judging…", flush=True)
    rows = judge(rows)
    print(f"kept {sum(r['keep'] for r in rows)} of {len(rows)}", flush=True)
    return rows

load = lambda: [json.loads(l) for l in open(SYN)] if os.path.exists(SYN) else []
save = lambda rows: open(SYN, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

def embed(texts):                                             # one text at a time (cached), waiting out rate limits
    out = []
    for t in texts:
        for _ in range(8):
            try: out.append(ai.embed([t])[0]); break
            except Exception as e:
                if "429" not in str(e) and "Connection" not in type(e).__name__: raise
                time.sleep(15)
    return np.array(out)

unit = lambda M: M / np.linalg.norm(M, axis=1, keepdims=True)
centroids = lambda X, y: unit(np.stack([X[y == k].mean(0) for k in range(5)]))

def probe(X, y, lam, iters=400):                              # softmax regression, class-balanced, L2; standardisation folded into W, b
    mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd
    Y, w = np.eye(5)[y], len(y) / (5 * np.bincount(y, minlength=5))[y]
    W, b, mW, vW, mb, vb = np.zeros((5, X.shape[1])), np.zeros(5), 0, 0, 0, 0
    for t in range(1, iters + 1):                             # Adam
        L = Z @ W.T + b; P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        G = (P - Y) * w[:, None] / len(y); gW, gb = G.T @ Z + lam * W, G.sum(0)
        mW, vW, mb, vb = .9 * mW + .1 * gW, .999 * vW + .001 * gW ** 2, .9 * mb + .1 * gb, .999 * vb + .001 * gb ** 2
        W -= .01 * (mW / (1 - .9 ** t)) / (np.sqrt(vW / (1 - .999 ** t)) + 1e-8); b -= .01 * (mb / (1 - .9 ** t)) / (np.sqrt(vb / (1 - .999 ** t)) + 1e-8)
    return W / sd, b - (W / sd) @ mu

def predict(model, X, tau=0.05):
    kind, M = model
    L = X @ M.T / tau if kind == "centroid" else X @ M[0].T + M[1]
    return L.argmax(1), np.exp(L - L.max(1, keepdims=True)) / np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)

def data():
    anch = yaml.safe_load(open("data/anchors.yaml")); A_txt = [t for v in anch.values() for t in v]
    A_y = np.array([NAMES.index(k) for k, v in anch.items() for _ in v])
    rows = [r for r in load() if r["keep"]]
    dev = list(csv.DictReader(open("data/emotion_eval.csv")))
    S = yaml.safe_load(open("data/compare_set.yaml")); test = [i["text"] for i in S["items"]] + [t for g in S["crosslang"] for t in g["texts"]]
    print(f"embedding {len(A_txt)} anchors, {len(rows)} synthetic, {len(dev)} dev, {len(test)} test (test: leakage filter only)…", flush=True)
    A, X, D, T = (unit(embed(t)) for t in (A_txt, [r["text"] for r in rows], [r["text"] for r in dev], test))
    keep, seen = [], []                                       # drop near-duplicates and anything close to dev/test
    far = (np.vstack([D, T]) @ X.T).max(0) < 0.93
    for i in np.where(far)[0]:
        if not seen or (X[seen] @ X[i]).max() < 0.97: seen.append(i)
    print(f"cleaning: {len(rows) - far.sum()} too close to dev/test, {far.sum() - len(seen)} near-duplicates → {len(seen)} synthetic", flush=True)
    rows, X = [rows[i] for i in seen], X[seen]
    return A_txt, A, A_y, rows, X, np.array([NAMES.index(r["label"]) for r in rows]), dev, D

def scores(model, X, y):
    p = predict(model, X)[0]
    return {"exact": np.mean(p == y), "alert": np.mean((p != 0) == (y != 0)), "crisis": np.mean(p[y == 4] == 4) if (y == 4).any() else np.nan}

def fit(save_table=True):
    A_txt, A, A_y, rows, X, y, dev, D = data()
    D_y = np.array([NAMES.index(r["label"]) for r in dev])   # dev labels have no crisis class: crisis counts as hopeless
    dev_exact = lambda m: np.mean(np.where((p := predict(m, D)[0]) == 4, 3, p) == D_y)
    folds = np.arange(len(y)) % 5; np.random.default_rng(0).shuffle(folds)
    makers = {"centroids (current)": lambda Xt, yt: ("centroid", centroids(A, A_y)),
              "centroids + synthetic": lambda Xt, yt: ("centroid", centroids(np.vstack([A, Xt]), np.r_[A_y, yt]))}
    for lam in (1e-3, 1e-2, 1e-1): makers[f"linear probe (L2={lam:g})"] = lambda Xt, yt, lam=lam: ("probe", probe(np.vstack([A, Xt]), np.r_[A_y, yt], lam))
    print(f"\n{'candidate':28} {'dev40 exact':>11} {'CV exact':>9} {'CV alert':>9} {'CV crisis':>10}")
    res, oof = {}, {}
    for name, make in makers.items():
        cv = [scores(make(X[folds != f], y[folds != f]), X[folds == f], y[folds == f]) for f in range(5)]
        oof[name] = np.concatenate([predict(make(X[folds != f], y[folds != f]), X[folds == f])[0] for f in range(5)])
        m = {k: np.nanmean([c[k] for c in cv]) for k in cv[0]} | {"dev": dev_exact(make(X, y))}
        res[name] = m; print(f"{name:28} {m['dev']:11.0%} {m['exact']:9.0%} {m['alert']:9.0%} {m['crisis']:10.0%}", flush=True)
    best = max(res, key=lambda n: (res[n]["dev"] + res[n]["exact"]) / 2 + 0.5 * res[n]["crisis"])   # safety: crisis recall weighs in
    print(f"\nchosen: {best}")
    if save_table:
        kind, M = makers[best](X, y)
        if not os.path.exists(bak := EMOTIONS.replace(".npz", "_centroid.npz")): shutil.copy(EMOTIONS, bak)   # keep the original table
        e = EmotionEngine(None, NAMES, centroids(A, A_y) if kind == "probe" else M, A_txt, A, *(M if kind == "probe" else (None, None)))
        e.save(EMOTIONS, EMBED_MODEL); print(f"saved {EMOTIONS} (original kept at {bak})")
    p = np.empty_like(y); p[np.concatenate([np.where(folds == f)[0] for f in range(5)])] = oof[best]
    return rows, y, p

def mine():                                                   # model-assisted round 2: more examples where the table still fails
    rows, y, p = fit(save_table=False)
    wrong = [(r, NAMES[q]) for r, q in zip(rows, p) if NAMES.index(r["label"]) != q]
    groups = {}
    for r, q in wrong: groups.setdefault((r["label"], r["script"], r["style"]), []).append((r["text"], q))
    cells = sorted(groups, key=lambda k: -len(groups[k]))[:24]
    print(f"{len(wrong)} out-of-fold mistakes; writing new examples for {len(cells)} weak spots", flush=True)
    extra = lambda c: "\nThese replies were misread as another emotion; write new ones that are clearly " + c[0] + " in the same style:\n" + \
                      "\n".join(f"- {t} (misread as {q})" for t, q in groups[c][:4])
    new = generate(cells, extra, rnd=2)
    save(load() + new); print(f"added {sum(r['keep'] for r in new)} checked examples; now run: python -m saathi.train fit")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "generate":
        cells = [(e, s, st) for e in NAMES for s in SCRIPTS for st in STYLES | TRAPS.get(e, {})]
        save(generate(cells))
    elif cmd == "fit": fit()
    elif cmd == "mine": mine()
