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
