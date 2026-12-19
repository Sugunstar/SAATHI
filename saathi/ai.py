import functools, hashlib, json, os, re, sqlite3, threading
from difflib import SequenceMatcher
import numpy as np
from google import genai
from tenacity import retry, stop_after_attempt, wait_exponential
from .config import MODELS, EMBED_MODEL, LANGS, PROVIDER, CHOICES
from .models import CarePlan, Checkin, Mood, CLAIMS

FAKE = os.getenv("FAKE_AI") == "1"

def _client(p=PROVIDER):
    if FAKE: return None
    if not os.getenv(CHOICES[p]["key"]): raise RuntimeError(f"{CHOICES[p]['name']} needs {CHOICES[p]['key']} in .env")
    if p == "gemini": return genai.Client()
    from openai import OpenAI
    return OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.environ["NVIDIA_API_KEY"], timeout=60, max_retries=0)   # retries: ours (retry2)
client, OTHER = _client(), {}                                 # the active provider's client; others made on first use

def client_for(p):                                            # e.g. the emotion map embeds with both providers
    if p == PROVIDER: return client
    if p not in OTHER: OTHER[p] = _client(p)
    return OTHER[p]
retry2 = retry(stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=4), reraise=True)
CACHE = sqlite3.connect(os.getenv("SAATHI_CACHE", "data/gemini_cache.db"), check_same_thread=False)
CACHE.execute("CREATE TABLE IF NOT EXISTS c(k PRIMARY KEY, v)"); LOCK = threading.Lock()   # sqlite: one thread at a time

def cached(fn):                                              # identical request → stored answer (instant replays, less quota)
    @functools.wraps(fn)                                     # fn.__wrapped__ = the uncached call
    def wrap(*a):
        k = hashlib.sha256(repr((fn.__name__, a)).replace("<class 'saathi.", "<class 'recoverai.").encode()).hexdigest()  # keys predate the rename
        with LOCK: row = CACHE.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        if row: return json.loads(row[0])
        v = fn(*a)                                            # the slow call runs outside the lock
        with LOCK: CACHE.execute("INSERT OR REPLACE INTO c VALUES(?,?)", (k, json.dumps(v))); CACHE.commit()
        return v
    return wrap

PLAN_PROMPT = """Convert these discharge instructions into home-care tasks for days 1-14.
Use ONLY what the text says; never invent medicines, doses or advice. text_local = same task in {lang}, simple words.
red_flags: warning signs the text says need urgent care. possible_conflicts: instructions that may clash
(e.g. a painkiller vs a stated condition), phrased as questions for the care team. unclear: anything ambiguous."""

CHECKIN_PROMPT = """Day {day} after surgery. The patient replied to a daily check-in (may be English, Hindi, Telugu or mixed).
Set a field only if the reply says so; never infer. For EVERY true/non-null field add evidence with the exact words
copied from the reply in the same script. Convert °F to °C. plan_red_flags_hit: only from {flags}.
mood: the patient's emotional state. unexpected: reply doesn't address their health.
support_line: 1-2 warm sentences in {lang}; acknowledge feelings, no medical advice, no judgement of severity."""

MOOD_DEFS = """calm = okay or positive, even if in pain; anxious = worried or scared; low_mood = sad, flat or withdrawn;
hopeless = believes things will not get better; crisis = thoughts of death, suicide or self-harm"""

# Second look, run when the emotion vectors disagree with Gemini's mood (see COMPARISON.md: same fixes as re-reading every reply, ~1/5 the calls)
SECOND_P = """A patient recovering at home after surgery sent the reply below. An earlier reading of their emotional state: {a}.
{evidence}The earlier reading can understate how serious a reply is. Read the reply again carefully and decide its emotional state
yourself: """ + MOOD_DEFS + "."
def second_look_prompt(mood, evidence=""): return SECOND_P.format(a=mood, evidence=evidence)

def second_look(reply, mood): return ask(Mood, second_look_prompt(mood), reply).mood   # vector evidence NOT shown: it misled Gemini

def _nim(create, options):                                   # optional NIM params, best first: drop them if a model rejects them (400)
    from openai import BadRequestError
    for opt in options:
        try: return create(**opt)
        except BadRequestError as e: err = e
    raise err

def _call_nim(model, schema, contents):                       # schema in the prompt + guided JSON when supported; pydantic validates
    js = schema.model_json_schema()
    msgs = [{"role": "system", "content": contents[0] + "\n\nReply with ONLY a JSON object matching this JSON schema:\n" + json.dumps(js)},
            {"role": "user", "content": "\n\n".join(contents[1:])}]
    nothink = {"extra_body": {"nvext": {"max_thinking_tokens": 0}}}   # NIM chat models reason by default and ran out of tokens
    schema_out = {"response_format": {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": js}}}
    r = _nim(lambda **kw: client.chat.completions.create(model=model, messages=msgs, temperature=0.1, max_tokens=8192, **kw),
             [nothink | schema_out, nothink, {}])
    txt = (r.choices[0].message.content or "").split("</think>")[-1]                  # reasoning models: keep the answer only
    return schema.model_validate_json(txt[txt.find("{"): txt.rfind("}") + 1]).model_dump_json()

@retry2
def _call(model, schema, contents):
    if PROVIDER == "nim": return _call_nim(model, schema, contents)
    r = client.models.generate_content(model=model, contents=list(contents), config={
        "response_mime_type": "application/json", "response_schema": schema, "temperature": 0.1, "http_options": {"timeout": 60_000}}
        | ({} if "lite" in model else {"thinking_config": {"thinking_budget": 0}}))   # extraction needs no reasoning
    return schema.model_validate_json(r.text).model_dump_json()                         # validate before caching

def _fallback(schema, contents):                             # model fallback: each model has its own capacity
    for m in MODELS:
        try: return _call(m, schema, contents)
        except Exception as e: err = e
    raise err

@cached
def _generate(schema, *contents): return _fallback(schema, contents)                 # Gemini: keys unchanged, demo cache stays valid
@cached
def _generate_nim(models, schema, *contents): return _fallback(schema, contents)     # NIM: own keys, per model list

def ask(schema, *contents):
    return schema.model_validate_json(_generate(schema, *contents) if PROVIDER == "gemini" else _generate_nim(MODELS, schema, *contents))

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
    if not ok: c.plan_red_flags_hit = []                    # inferred field: kept only if some claim was verified
    return c, bad                                             # unverified claims removed, then reported

@cached
@retry2
def _embed1(t):
    return client_for("gemini").models.embed_content(model=CHOICES["gemini"]["embed"], contents=f"task: classification | query: {t}",
                                       config={"output_dimensionality": 768}).embeddings[0].values

@cached
@retry2
def _embed_nim(model, t):                                     # NVIDIA retriever models want input_type; others may reject it
    return _nim(lambda **kw: client_for("nim").embeddings.create(model=model, input=[t], encoding_format="float", **kw),
                [{"extra_body": {"input_type": "query", "truncate": "END"}}, {}]).data[0].embedding

def embed_raw(t):                                             # uncached call (comparison script: timing, repeatability)
    return _embed1.__wrapped__(t) if PROVIDER == "gemini" else _embed_nim.__wrapped__(EMBED_MODEL, t)

def embed(texts, provider=None):                              # embedding-2: no task_type; a list → ONE vector, so loop
    p = provider or PROVIDER
    one = _embed1 if p == "gemini" else (lambda t: _embed_nim(CHOICES[p]["embed"], t))
    v = np.random.rand(len(texts), 768) if FAKE else np.array([one(t) for t in texts])
    return v / np.linalg.norm(v, axis=1, keepdims=True)
