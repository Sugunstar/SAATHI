"""Emotion vectors: each emotion = unit centroid of anchor-sentence embeddings. Pass any embed(list[str]) -> unit-norm array."""
import numpy as np

POS, NEG = "calm", ("anxious", "low_mood", "hopeless", "crisis")

class EmotionEngine:
    def __init__(self, embed, names, C, anchors, A, W=None, b=None):   # W, b: optional trained linear probe (saathi.train)
        self.embed, self.names, self.C, self.anchors, self.A, self.W, self.b = embed, list(names), C, list(anchors), A, W, b

    @classmethod
    def build(cls, embed, anchors: dict[str, list[str]]):
        labels = np.array([k for k, v in anchors.items() for _ in v])
        A = embed(texts := [t for v in anchors.values() for t in v])
        C = np.stack([A[labels == k].mean(0) for k in anchors])
        return cls(embed, anchors, C / np.linalg.norm(C, axis=1, keepdims=True), texts, A)

    def save(self, path, model=""):
        np.savez(path, names=self.names, C=self.C, anchors=self.anchors, A=self.A, model=model,
                 **({} if self.W is None else {"W": self.W, "b": self.b}))

    @classmethod
    def load(cls, embed, path, model=None):                   # model given → refuse a table built by another embedding model
        try: z = np.load(path)
        except FileNotFoundError: raise FileNotFoundError(f"{path} missing: run  python -m saathi.emotion build") from None
        if model and str(z.get("model", "")) != model:
            raise ValueError(f"{path} was built with '{z.get('model', 'unknown')}', not '{model}': run  python -m saathi.emotion build")
        return cls(embed, z["names"].tolist(), z["C"], z["anchors"].tolist(), z["A"], z.get("W"), z.get("b"))

    def score(self, text: str, tau: float = 0.05) -> dict:
        v = self.embed([text])[0]
        z = self.C @ v / tau if self.W is None else self.W @ v + self.b     # centroids, or the trained probe
        p = np.exp(z - z.max()); p /= p.sum()
        s = dict(zip(self.names, p.round(3).tolist()))
        return {"scores": s, "top": max(s, key=s.get), "valence": round(s[POS] - sum(s[n] for n in NEG), 3),
                "nearest": self.anchors[int(np.argmax(self.A @ v))]}

    @staticmethod
    def drifts(vals: list[float]) -> list[float | None]:      # vs personal baseline = mean of first 2 check-ins
        return [None] * len(vals) if len(vals) < 3 else [None, None] + [v - (vals[0] + vals[1]) / 2 for v in vals[2:]]

if __name__ == "__main__":                                    # python -m saathi.emotion build|eval
    import sys, csv, yaml
    from .ai import embed
    from .config import EMOTIONS, EMBED_MODEL
    if sys.argv[1] == "build":
        EmotionEngine.build(embed, yaml.safe_load(open("data/anchors.yaml"))).save(EMOTIONS, EMBED_MODEL); print("built", EMOTIONS, EMBED_MODEL)
    else:
        e, rows = EmotionEngine.load(embed, EMOTIONS, EMBED_MODEL), list(csv.DictReader(open("data/emotion_eval.csv")))
        hits = [({"crisis": "hopeless"}.get(t := e.score(r["text"])["top"], t) == r["label"], r["text"], t) for r in rows]
        [print("MISS", txt, "->", t) for ok, txt, t in hits if not ok]
        print(f"accuracy {sum(h[0] for h in hits) / len(hits):.0%} on {len(rows)}")
