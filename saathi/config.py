import os
from dotenv import load_dotenv

load_dotenv()

CHOICES = {                                                                  # every provider the app can use; models tried in order on failure
    "gemini": {"name": "Gemini", "key": "GEMINI_API_KEY", "embed": "gemini-embedding-2",
               "models": ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite")},
    "nim": {"name": "NVIDIA NIM", "key": "NVIDIA_API_KEY", "embed": os.getenv("NIM_EMBED_MODEL", "nvidia/nemotron-3.5-embed-8b"),
            "models": tuple(os.getenv("NIM_MODELS", "qwen/qwen4-35b-a3b,nvidia/nemotron-3.5-lightning-30b-a3b").split(","))}}
tag = lambda p: "" if p == "gemini" else f"_{p}"                            # per-provider files never mix
table = lambda p: f"data/emotions{tag(p)}.npz"                              # an emotion table only works with its own embedding model
PROVIDER = os.getenv("AI_PROVIDER", "gemini").lower()                      # gemini | nim: the provider the app runs on
MODELS, EMBED_MODEL, TAG, EMOTIONS = CHOICES[PROVIDER]["models"], CHOICES[PROVIDER]["embed"], tag(PROVIDER), table(PROVIDER)
LANGS = {"en": "English", "hi": "Hindi", "te": "Telugu"}
FEVER_C, SUGAR_MGDL, PAIN_HIGH, DRIFT, LOW_VALENCE = 38.0, 250, 7, -0.4, -0.5
CRISIS_WORDS = ["want to die", "kill myself", "end my life", "suicide", "no reason to live",
                "marna chahta", "marna chahti", "jeena nahi chahta", "jeena nahi chahti", "मरना चाहता", "मरना चाहती",
                "जीना नहीं चाहता", "आत्महत्या", "chanipovali", "చనిపోవాలి", "ఆత్మహత్య", "బతకాలని లేదు"]
MSG = {  # hand-written; a native speaker checks hi/te before the demo. No LLM touches these at runtime.
    "ask": {
        "en": "How are you today? Pain (0-10)? Any fever or temperature reading? Wound: redness or discharge? "
              "Calf pain or swelling? Eating and sleeping okay? Took all medicines? And how are you feeling?",
        "hi": "आज आप कैसे हैं? दर्द कितना है (0-10)? बुखार या तापमान? घाव में लाली या पानी/मवाद? पिंडली में दर्द या सूजन? "
              "खाना और नींद ठीक है? सारी दवाइयाँ लीं? और मन से आप कैसा महसूस कर रहे हैं?",
        "te": "ఈ రోజు మీరు ఎలా ఉన్నారు? నొప్పి ఎంత (0-10)? జ్వరం లేదా ఉష్ణోగ్రత? గాయం దగ్గర ఎరుపు లేదా చీము? "
              "పిక్కలో నొప్పి లేదా వాపు? తిండి, నిద్ర బాగున్నాయా? అన్ని మందులు వేసుకున్నారా? మనసులో ఎలా అనిపిస్తోంది?"},
    "amber": {
        "en": "Thank you. A nurse will call you today to check on you.",
        "hi": "धन्यवाद। आज एक नर्स आपको फ़ोन करके हालचाल पूछेगी।",
        "te": "ధన్యవాదాలు. ఈ రోజు ఒక నర్సు మీకు ఫోన్ చేసి మాట్లాడతారు."},
    "red": {
        "en": "Please call your care team now. If you have chest pain, breathlessness or heavy bleeding, call 108 immediately.",
        "hi": "कृपया अभी अपनी केयर टीम को फ़ोन करें। सीने में दर्द, साँस की तकलीफ़ या ज़्यादा खून बहने पर तुरंत 108 पर कॉल करें।",
        "te": "దయచేసి ఇప్పుడే మీ కేర్ టీమ్‌కు ఫోన్ చేయండి. ఛాతీ నొప్పి, ఊపిరి ఆడకపోవడం లేదా ఎక్కువ రక్తస్రావం ఉంటే వెంటనే 108కు కాల్ చేయండి."},
    "crisis": {
        "en": "You are not alone. Please call Tele-MANAS 14416 (free, 24x7) or 108 now. Your care team has been alerted.",
        "hi": "आप अकेले नहीं हैं। कृपया अभी टेली-मानस 14416 (मुफ़्त, 24x7) या 108 पर कॉल करें। आपकी केयर टीम को सूचना दे दी गई है।",
        "te": "మీరు ఒంటరిగా లేరు. దయచేసి ఇప్పుడే టెలి-మానస్ 14416 (ఉచితం, 24x7) లేదా 108కు కాల్ చేయండి. మీ కేర్ టీమ్‌కు సమాచారం అందించాం."},
    "clarify": {
        "en": "Sorry, I didn't understand. Could you tell me about your pain, fever and wound today?",
        "hi": "माफ़ कीजिए, मैं समझ नहीं पाया। क्या आप आज के दर्द, बुखार और घाव के बारे में बता सकते हैं?",
        "te": "క్షమించండి, నాకు అర్థం కాలేదు. ఈ రోజు మీ నొప్పి, జ్వరం, గాయం గురించి చెప్పగలరా?"},
}
