# Training a better emotion table

## What gets trained

The embedding models (`gemini-embedding-2`, `nemotron-3.5-embed-8b`) are hosted and can't be fine-tuned through their APIs, so they stay frozen. What we train is the **emotion table on top of them**: the layer that turns a reply's embedding into five emotion scores. Today that layer is five averages of 86 hand-written sentences. After training it can be either:

- **centroids from more data:** the same averaging method, with hundreds of checked synthetic sentences added; or
- **a linear probe:** a small softmax classifier (5 × embedding-size weights) learned from the data. It can learn that "not worried" is calm, which an average can't.

The app interface doesn't change: each reply still gets five scores, a top emotion, a mood score and the closest example sentence.

## Steps (`python -m saathi.train generate | fit | mine`)

1. **Generate (model-assisted data).** An LLM (Qwen on NIM) writes short check-in replies for every cell of: 5 emotions × 5 scripts (English, Hindi in Devanagari, Hinglish, Telugu in Telugu script, romanised Telugu) × several styles. Every emotion gets *plain*, *short* and *mixed with symptoms*. The known traps get their own styles: calm with *negation*, *death idioms* and *pain but positive*; anxious *masked as fine*; low mood as *sarcasm* and *withdrawn*; hopeless as *rhetorical questions*; crisis as *indirect* hints.
2. **Check (model-assisted labels).** Two judges label every generated reply blind, without seeing the intended emotion: Qwen, and Nemotron (a different model family). A reply is kept if at least one judge agrees with its intended emotion and no judge flips its polarity (calm vs distressed). This keeps hard but valid cases, such as indirect crisis replies that one judge softens, while dropping replies the generator got wrong.
3. **Clean.** Drop exact and near duplicates, and anything too close (cosine > 0.93) to a dev or test reply, so the scores can't leak.
4. **Fit and select.** Train three candidates: today's centroids, centroids with the synthetic data, and the linear probe. Pick the best on the **dev set** (the 40-reply `emotion_eval.csv` plus 5-fold cross-validation on the synthetic data).
5. **Mine (model-assisted round 2).** Take the synthetic replies the chosen table still gets wrong (out-of-fold). Ask the generator for new replies that are clearly the intended emotion in the same tricky style, check them with the judges, add them and refit once.
6. **Test once.** Rerun `python -m saathi.compare` on the 68 held-out replies, which no model has seen, and compare with the current table.

## Rules that keep it honest

- The 68 test replies are never shown to any model and never used to choose anything.
- The current table is kept (`*_centroid.npz`), so the change can be undone and compared.
- Synthetic data written by an LLM has an LLM's style, and the test set is synthetic too. A gain here is evidence, not proof that it works on real patients. Real, consented replies would be the next step.
