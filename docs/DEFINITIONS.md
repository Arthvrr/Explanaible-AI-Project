# Definitions (project P7)

Terms as they are used in our two notebooks: `case_study.ipynb` (one sentence) and `demo_end_to_end.ipynb` (SST-2 validation).
Names in `code font` are the variable or column names in the notebooks.

---

## Setup

**Target**
The class we explain: the class the model **predicts**, not the true label. A misclassified sentence is explained for its wrong prediction.

**Hard / easy sentence** (`hard`, `P_HARD = 0.8`)
*Hard* = misclassified, or P(predicted class) < 0.8. *Easy* = all the others. 79 hard (67 misclassified + 12 unsure) and 680 easy sentences out of 759. Every result is also reported per group.

**Sentence filter** (`MIN_WORDS, MAX_WORDS = 5, 30`)
Only validation sentences of 5 to 30 whitespace words are kept (759 of 872).

**Layer index**
Layers are numbered 0 to 5, heads 0 to 11. "(4, 10)" means layer 4, head 10.

---

## Words and pieces

**Piece**
A WordPiece token. A rare word is split into several pieces (`un`, `##watch`, `##able`). 7.4 % of words are split, but 70 % of sentences contain at least one split word.

**Word**
What the tokenizer's pre-tokenizer separates. **Punctuation counts as a word.**

**`word_ids`**
For each piece, the index of the word it belongs to (`None` for [CLS]/[SEP]).

**Word-level aggregation** (`to_words`)
Score of a word = **sum** of the scores of its pieces. [CLS] and [SEP] are not words, so they never appear in rankings.

---

## Explainers

**Explainer**
Any method that gives one importance score per word of a sentence. The demo notebook has 15: `attn L0`–`attn L5`, `norm L0`–`norm L5`, `rollout`, `IG`, `|IG|`. The "main" ones used in plots (`MAIN`) are `attn L5`, `norm L5`, `rollout`, `IG`.

**[CLS] attention row**
Row 0 of an attention matrix: how much [CLS] looks at each token. All attention-based explainers start from it, because the final [CLS] vector is what the classifier reads.

**`attn Ll`** (head-averaged attention)
The [CLS] row of layer *l*, averaged over the 12 heads. `case_study`, Graph 4, shows it for one sentence.

**`norm Ll`** (norm-based attention, Kobayashi et al. 2020)
Like `attn Ll`, but each attention weight is multiplied by the vector the head actually sends (value vector passed through the output matrix), summed over heads, and the **length** of the result is the score. A token that gets attention but sends a tiny vector scores low.

**`rollout`** (Attention Rollout, Abnar & Zuidema 2020)
Per layer, `0.5 · attention + 0.5 · identity` (the identity stands for the residual connection), rows renormalised, then the 6 layers are multiplied together. The [CLS] row says how much each input token contributes to [CLS] through the whole network.

**`IG`** (Integrated Gradients, signed)
Gradients of the target logit, averaged along a path from a baseline to the real sentence, on the word embeddings (Captum `LayerIntegratedGradients`), summed over the 768 dimensions. **Positive** = pushes towards the predicted class; **negative** = pushes against it.

**`|IG|`**
Absolute value of a word's IG score: importance without direction. The fairer comparison for attention, which is always positive.

**IG baseline**
The "empty" sentence IG starts from: every word piece replaced by [PAD], [CLS]/[SEP] kept. Open point: [PAD] was barely seen in training; [MASK] or zero embeddings are alternatives.

**`IG_STEPS = 50`**
Number of points used to approximate the IG path.

**Completeness / convergence delta** (`ig_rel_err`)
IG scores should sum to logit(sentence) − logit(baseline). The relative gap measures IG's accuracy: median 0.004, above 0.1 for 3 % of sentences.

---

## Model outputs used as effects

**`p`**
P(predicted class) on the original sentence.

**`ld`** (logit difference)
Logit of the predicted class − logit of the other class. Used because it does not **saturate**: near P = 1, the probability barely moves when a word is removed, but `ld` still does.

**`drop`**
`p` before − after a perturbation or ablation.

**`ld_drop`**
`ld` before − after. The main effect measure.

**`flip`**
1 if the predicted class changes after the perturbation, else 0. The mean is the flip rate.

---

## Experiment 1: ranking agreement

**Ranking**
Words of a sentence sorted by an explainer's scores.

**Spearman ρ** (`spear`)
Correlation between two explainers' rankings of the same sentence: 1 = same order, 0 = unrelated, −1 = reversed. Computed per sentence, then averaged (`agreement.png`). Best value ≈ 0.33 (`norm L5` / `attn L4` vs `|IG|`).

**Attention sink / punctuation effect**
In layers 1 and 3, [CLS] puts most of its attention on [CLS]/[SEP]. They are excluded, so the little attention left mostly goes to punctuation, which then ranks first in ~80 % of sentences (82 % for rollout). Not evidence that punctuation matters.

---

## Experiment 2: token perturbation

**Top-k** (`K_LIST = [1, 2, 3]`)
The k highest-ranked words of an explainer.

**Perturbation rule** (`RULES`)
`mask`: every piece of the word becomes [MASK]. `delete`: the pieces are removed. Only `mask` is in the saved run.

**Random control** (`N_RAND_TOK = 10`)
For each sentence and each k, 10 random sets of k words are removed; their effects are averaged. An explainer is useful only if its top-k beats this.

---

## Experiment 3: head ablation

**Head ablation**
Switching off a head: its 64-dimensional output is set to zero just before the attention output layer (`out_lin`), via a forward pre-hook (`ablate`). Checked: ablating nothing changes nothing.

**Head score** (`head_scores`)
For each of the 72 heads: the [CLS] attention it puts on the pieces of the **IG top-3 words**, averaged over the selection set. Shown as a 6 × 12 heatmap.

**Selected heads** (`HEAD_SIZES = [3, 6]`)
The 3 or 6 heads with the highest head score. Seed 0: (4,10), (4,5), (4,2), (4,7), (5,3), (5,5).

**Selection set / evaluation set** (`N_SEL = 100`)
The sentences are shuffled; 100 are used to choose heads, the other 659 to measure the effect. Avoids measuring on the data used for the choice.

**Random head sets** (`N_RAND_HEADS = 20`)
20 random groups of 3 (or 6) heads per seed: the control. Seed 0: 3 selected heads → `ld_drop` 1.83, random mean 0.15 (max 0.71).

---

## Statistics

**Bootstrap 95 % CI** (`boot`, `N_BOOT = 1000`)
Resample the sentences with replacement 1,000 times, take the mean each time; the 2.5th and 97.5th percentiles are the interval. Written `mean [low, high]`.

**Seed** (`SEEDS`)
Fixes the random draws (sentence split, random words, random heads). Saved run: seed 0 only; final runs planned with 0, 1, 2.

---

## case_study only

**Head-averaged attention matrix**
Mean of the 12 heads' attention matrices of one layer (rows = token that looks, columns = token looked at; rows sum to 1). Graphs 1 and 2.

**Hidden state** (`hidden_states`)
A token's 768-dim vector after the embeddings ("Emb") or after layer 0–5. `hidden_states[l]` is the input of layer *l*.

**Cosine similarity (with baseline)**
Whether two hidden states point in the same direction. Compared with the mean over all word pairs, since all vectors become more similar in deep layers. Graphs 5 and 6 show that the second "is" and "terrible" become almost aligned (0.963 after layer 5, baseline 0.576), so attention to "is" in deep layers is not attention to the word "is" alone.

**Inverted sentence**
"The acting is terrible but the scenario is brilliant." Same tokens, other order. P(NEGATIVE) goes from 0.994 to 0.0002; [CLS] attention in layer 5 is much flatter. Graph 7.
