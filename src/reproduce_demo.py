"""Check p7.py against the demo notebook (DistilBERT, demo settings) and save the shared split.

Demo settings: tokenizer word split, IG target = predicted logit, [MASK] rule for layer selection.
"""
import json
import time

import numpy as np

from p7 import OUT, SEEDS, Classifier, demo_split, explain_all, fmt, head_effect, head_scores, load_sst2, perturb, \
    select_layers, spearman

t = time.time()
M, df = Classifier("distilbert"), load_sst2()
ALL = explain_all(M, df, split="tokenizer", ig_target="logit")
hard = np.array([e["hard"] for e in ALL])
sel = demo_split(hard)
ev = np.setdiff1d(np.arange(len(ALL)), sel)
(OUT / "split.json").write_text(json.dumps(dict(selection=sel.tolist())))
print(f"explained in {time.time() - t:.0f} s")


def show(what, demo, ours):
    print(f"{what:42s} demo {demo:22s} here {ours}")


show("accuracy", "0.912", f"{1 - np.mean([e['wrong'] for e in ALL]):.3f}")
show("hard: all / selection / evaluation", "79 / 21 / 58", f"{hard.sum()} / {hard[sel].sum()} / {hard[ev].sum()}")
layers, best = select_layers(M, ALL, sel, "mask")
show("selected layers", "attn 4, norm 4", str(best))
for m, demo in [("attn L4", "3.19, 0.33"), ("norm L4", "3.29, 0.32"), ("attn L5", "1.96, 0.25")]:
    show(f"selection part {m}: ld_drop, Spearman |IG|", demo, "{:.2f}, {:.2f}".format(*layers.loc[m]))
for a, b, demo in [("attn L4", "ig", "0.26 [0.24, 0.28]"), ("attn L4", "|ig|", "0.33 [0.30, 0.35]"),
                   ("norm L4", "|ig|", "0.32 [0.30, 0.35]"), ("rollout", "|ig|", "0.18 [0.16, 0.20]"),
                   ("ig_mask", "ig", "0.65 [0.63, 0.66]")]:
    show(f"Spearman {a} vs {b}", demo, fmt([spearman(ALL[i]["scores"][a], ALL[i]["scores"][b]) for i in ev]))
p = perturb(M, ALL, ev, ["attn L4", "norm L4", "rollout", "ig", "|ig|", "ig_mask"], [1], ["mask", "delete"], SEEDS)
p.loc[p.method.str.startswith("random"), "method"] = "random"
means = p.groupby(["method", "rule"]).ld_drop.mean()
for m, demo in [("attn L4", "2.77, 2.73"), ("norm L4", "3.15, 3.12"), ("rollout", "0.36, 0.14"), ("ig", "2.88, 2.70"),
                ("|ig|", "2.71, 2.56"), ("ig_mask", "3.57, 3.47"), ("random", "0.52, 0.41")]:
    show(f"k=1 ld_drop {m}: mask, delete", demo, f"{means[m, 'mask']:.2f}, {means[m, 'delete']:.2f}")
ranked = [divmod(int(i), M.H) for i in np.argsort(-head_scores(M, ALL, sel), axis=None)][:6]
show("top heads", "4,5 4,10 4,2 4,7 5,10 5,5", " ".join(f"{l},{h}" for l, h in ranked))
for k, demo in [(3, "1.76 [1.68, 1.85]"), (6, "2.77 [2.68, 2.88]")]:
    show(f"ablate top {k} heads: ld_drop", demo, fmt(head_effect(M, ALL, ev, ranked[:k]).ld_drop))
assert np.allclose(head_effect(M, ALL, ev, []).values, 0, atol=1e-4)
print(f"ablating no heads changes nothing; total {time.time() - t:.0f} s")
