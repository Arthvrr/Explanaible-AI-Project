"""P7: attention vs attribution, one interface for BERT, DistilBERT, RoBERTa and GPT-2 classifiers.

    python src/p7.py distilbert     # runs everything for one model, writes results/model_comparison/<model>/

Scores are per word. ld = logit difference: predicted class minus the best other class (any number of classes).
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = {  # name: (checkpoint, revision)
    "tinybert": ("philschmid/tiny-bert-sst2-distilled", "main"),
    "distilbert": ("distilbert-base-uncased-finetuned-sst-2-english", "main"),
    # main has only an old pickle file that torch refuses to load safely; this revision has the safetensors copy
    "bert": ("textattack/bert-base-uncased-SST-2", "refs/pr/2"),
    "roberta": ("textattack/roberta-base-SST-2", "main"),
    "gpt2": ("tanganke/gpt2_sst2", "main"),
}
OUT = Path(__file__).resolve().parents[1] / "results" / "model_comparison"
SEEDS = [0, 1, 2]              # seeds for random words and random heads
N_SEL = 200                    # selection sentences; the rest is evaluation
P_HARD = 0.8                   # hard = misclassified or P(predicted class) < P_HARD
IG_STEPS = {"roberta": 150, "gpt2": 300}   # 50 for the others; these two need more for a small completeness error
K_LIST = [1, 2, 3]             # number of words removed
N_RAND_TOK = 10                # random word draws per sentence, k and seed
HEAD_SIZES = [3, 6]            # number of heads ablated
N_RAND_HEADS = 20              # random head sets per size, control and seed
N_BOOT = 1000
BATCH = 256
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def margin(logits, pred):
    """Logit of class `pred` minus the best other class, per row."""
    pred = torch.as_tensor(pred, device=logits.device).expand(len(logits))[:, None]
    return (logits.gather(1, pred) - logits.scatter(1, pred, -torch.inf).max(1, keepdim=True).values)[:, 0]


class Classifier:
    """A model with the few architecture-specific parts hidden behind one interface."""

    def __init__(self, name):
        self.name, (ckpt, rev) = name, MODELS[name]
        self.tok = AutoTokenizer.from_pretrained(ckpt, revision=rev)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            ckpt, revision=rev, attn_implementation="eager").eval().to(DEVICE)
        self.model.requires_grad_(False)
        cfg = self.model.config
        self.L, self.H, self.dim = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size
        self.dh = self.dim // self.H
        self.is_gpt2 = cfg.model_type == "gpt2"
        self.read = -1 if self.is_gpt2 else 0        # position the classifier reads: last token or [CLS]
        self.pad = self.tok.eos_token_id if self.tok.pad_token_id is None else self.tok.pad_token_id
        cfg.pad_token_id = self.pad
        self.mask = self.tok.mask_token_id           # None for GPT-2
        self.rules = ["delete"] + (["mask"] if self.mask is not None else [])
        self.embed = self.model.get_input_embeddings()

    def parts(self, l):
        """(value function of the layer input, output projection module, its weight as (out, in))."""
        base = self.model.base_model
        if self.is_gpt2:                             # Conv1D: joint q/k/v and a transposed weight
            b = base.h[l]
            return lambda x: b.attn.c_attn(b.ln_1(x)).split(self.dim, -1)[2], b.attn.c_proj, b.attn.c_proj.weight.T
        if hasattr(base, "transformer"):             # DistilBERT
            a = base.transformer.layer[l].attention
            return a.v_lin, a.out_lin, a.out_lin.weight
        a = base.encoder.layer[l].attention          # BERT, RoBERTa
        return a.self.value, a.output.dense, a.output.dense.weight

    def encode(self, text, split="space"):
        """Piece ids and the word index of each piece (None = special token).

        split="space": words are whitespace-separated, the same for all models.
        split="tokenizer": the tokenizer's own word split, as in the demo notebook.
        """
        text = " ".join(text.split())                # also drops SST-2's trailing space
        enc = self.tok(text, truncation=True, return_offsets_mapping=True, return_special_tokens_mask=True)
        if split == "space":
            words = text.split()
            char2word = np.cumsum([c == " " for c in text])
            # the last character decides: GPT-2 offsets include the space before the word
            wid = [None if s else int(char2word[b - 1])
                   for (_, b), s in zip(enc["offset_mapping"], enc["special_tokens_mask"])]
        else:
            wid = enc.word_ids()
            words = [""] * (max(w for w in wid if w is not None) + 1)
            for t, w in zip(self.tok.convert_ids_to_tokens(enc["input_ids"]), wid):
                if w is not None:
                    words[w] += t.removeprefix("##")
        assert {w for w in wid if w is not None} == set(range(len(words))), text
        return dict(ids=enc["input_ids"], wid=wid, words=words, n=len(words))

    def forward(self, emb, **kw):
        # from embeddings: GPT-2 then always reads the last position, whatever the baseline token is
        return self.model(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], device=DEVICE), **kw)

    @torch.no_grad()
    def predict(self, id_lists):
        """Logits for a list of id lists (padded batches, similar lengths together)."""
        order = np.argsort([len(x) for x in id_lists], kind="stable")
        out = [None] * len(order)
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            T = max(len(id_lists[i]) for i in idx)
            ids = torch.tensor([id_lists[i] + [self.pad] * (T - len(id_lists[i])) for i in idx], device=DEVICE)
            mask = torch.tensor([[1] * len(id_lists[i]) + [0] * (T - len(id_lists[i])) for i in idx], device=DEVICE)
            for i, z in zip(idx, self.model(input_ids=ids, attention_mask=mask).logits.cpu()):
                out[i] = z
        return torch.stack(out)

    def ablate(self, heads):
        """Hooks that zero the outputs of the given (layer, head) pairs. Remove the handles afterwards."""
        handles = []
        for l in {l for l, _ in heads}:
            keep = torch.ones(self.dim, device=DEVICE)
            for h in [h for x, h in heads if x == l]:
                keep[h * self.dh:(h + 1) * self.dh] = 0
            handles.append(self.parts(l)[1].register_forward_pre_hook(lambda m, inp, keep=keep: (inp[0] * keep,)))
        return handles

    def head_outputs(self, l, att, hidden):
        """What head h passes from piece t to the read position: (H, T, dim), before the bias."""
        value, _, W = self.parts(l)
        v = value(hidden).view(-1, self.H, self.dh)
        return torch.einsum("ht,thd,ohd->hto", att[:, self.read], v, W.reshape(self.dim, self.H, self.dh))

    def explain(self, e, ig_target="ld"):
        """Word scores of every explainer for one encoded sentence."""
        ids = torch.tensor([e["ids"]], device=DEVICE)
        emb = self.embed(ids).detach().requires_grad_()
        out = self.forward(emb, output_attentions=True, output_hidden_states=True)
        logits = out.logits.detach()
        pred = logits[0].argmax().item()
        ld = margin(out.logits, pred)
        grads = torch.autograd.grad(ld.sum(), out.attentions)
        T, piece = ids.shape[1], {}
        with torch.no_grad():
            R = eye = torch.eye(T, device=DEVICE)
            for l, (a, g) in enumerate(zip(out.attentions, grads)):
                a, g = a[0].detach(), g[0]
                piece[f"attn L{l}"] = a[:, self.read].mean(0)
                piece[f"axg L{l}"] = (a * g)[:, self.read].mean(0)
                piece[f"norm L{l}"] = self.head_outputs(l, a, out.hidden_states[l][0]).sum(0).norm(dim=-1)
                A = 0.5 * a.mean(0) + 0.5 * eye
                R = (A / A.sum(-1, keepdim=True)) @ R
            piece["rollout"] = R[self.read]

        def score(x):
            z = self.forward(x).logits
            return margin(z, pred) if ig_target == "ld" else z[:, pred]

        is_word = torch.tensor([w is not None for w in e["wid"]], device=DEVICE)
        err = {}
        for name, tid in [("ig", self.pad), ("ig_mask", self.mask)]:
            if tid is None:
                continue
            base = self.embed(torch.where(is_word, tid, ids)).detach()
            attr, delta = IntegratedGradients(score).attribute(
                emb.detach(), baselines=base, n_steps=IG_STEPS.get(self.name, 50),
                internal_batch_size=BATCH, return_convergence_delta=True)
            with torch.no_grad():
                change = (score(emb) - score(base)).item()
            piece[name] = attr.sum(-1)[0]
            err[f"{name}_err"] = abs(delta.item()) / abs(change)

        head_att = torch.stack([a[0, :, self.read] for a in out.attentions]).detach().cpu().numpy()   # (L, H, T)
        scores = {}
        for m, s in piece.items():
            s, w = s.detach().cpu().numpy(), np.zeros(e["n"])
            for x, i in zip(s, e["wid"]):
                if i is not None:
                    w[i] += x
            scores[m] = w
        scores["|ig|"] = np.abs(scores["ig"])
        return e | err | dict(pred=pred, p=logits.softmax(-1)[0, pred].item(), ld=ld.item(),
                              scores=scores, head_att=head_att)


# ---------- data and split ----------

def load_sst2():
    df = load_dataset("stanfordnlp/sst2", split="validation").to_pandas()
    return df[df.sentence.str.split().str.len().between(5, 30)].reset_index(drop=True)


def demo_split(hard):
    """The demo notebook's split: 200 selection sentences with the same share of (DistilBERT-)hard ones."""
    rng = np.random.default_rng(0)
    n_hard = round(N_SEL * hard.mean())
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(hard), n_hard, replace=False),
                                   rng.choice(np.flatnonzero(~hard), N_SEL - n_hard, replace=False)]))


def get_split(n):
    """Fixed selection and evaluation indices, the same for every model."""
    sel = np.array(json.loads((OUT / "split.json").read_text())["selection"])
    return sel, np.setdiff1d(np.arange(n), sel)


def explain_all(M, df, sel=None, **kw):
    """Explain every sentence and add label, wrong and hard. Fixes a swapped label order."""
    enc_kw = {k: kw.pop(k) for k in ["split"] if k in kw}
    ALL = [M.explain(M.encode(s, **enc_kw), **kw) for s in df.sentence]
    ok = np.array([e["pred"] == y for e, y in zip(ALL, df.label)])
    M.swapped = bool(ok[sel if sel is not None else slice(None)].mean() < 0.5)      # two classes only
    for e, y in zip(ALL, df.label):
        e["label"] = int(1 - y if M.swapped else y)  # label in the model's own class numbering
        e["wrong"] = e["pred"] != e["label"]
        e["hard"] = e["wrong"] or e["p"] < P_HARD
    return ALL


# ---------- word removal ----------

def topk(s, k):
    return set(np.argsort(-s)[:k].tolist())


def remove_words(M, e, drop, rule):
    if rule == "delete":
        return [t for t, w in zip(e["ids"], e["wid"]) if w not in drop]
    return [M.mask if w in drop else t for t, w in zip(e["ids"], e["wid"])]


def effects(M, ALL, sents, id_lists):
    """Drop in P, drop in ld and flip for changed inputs; sents[i] is the sentence behind id_lists[i]."""
    z = M.predict(id_lists)
    pred = torch.tensor([ALL[i]["pred"] for i in sents])
    p = z.softmax(-1).gather(1, pred[:, None])[:, 0].numpy()
    return pd.DataFrame(dict(sent=sents, drop=np.array([ALL[i]["p"] for i in sents]) - p,
                             ld_drop=np.array([ALL[i]["ld"] for i in sents]) - margin(z, pred).numpy(),
                             flip=(z.argmax(-1) != pred).numpy().astype(float)))


def perturb(M, ALL, sents, methods, k_list, rules, seeds=()):
    """Remove the top-k words of each method; "random s" = mean over the draws of seed s."""
    rngs = {s: np.random.default_rng(s) for s in seeds}
    ids, meta = [], []
    for i in sents:
        e = ALL[i]
        for k in k_list:
            drops = [(m, topk(e["scores"][m], k)) for m in methods]
            drops += [(f"random {s}", set(rng.choice(e["n"], k, replace=False).tolist()))
                      for s, rng in rngs.items() for _ in range(N_RAND_TOK)]
            for rule in rules:
                for m, d in drops:
                    ids.append(remove_words(M, e, d, rule))
                    meta.append((i, rule, k, m))
    r = effects(M, ALL, [m[0] for m in meta], ids)
    r[["rule", "k", "method"]] = [m[1:] for m in meta]
    return r.groupby(["sent", "rule", "k", "method"], as_index=False).mean()


def leave_one_out(M, ALL, rule):
    """Signed drop in ld when each word is removed alone (positive = the word supports the prediction)."""
    sents = [i for i, e in enumerate(ALL) for _ in range(e["n"])]
    ids = [remove_words(M, e, {w}, rule) for e in ALL for w in range(e["n"])]
    return effects(M, ALL, sents, ids).ld_drop.values


def select_layers(M, ALL, sel, rule):
    """Per attention type, the layer whose top word hurts ld most when removed (selection part).

    GPT-2 reads its answer at the last word, so removing that word has a large effect whatever it means.
    It is therefore left out here (only for choosing the layer, not in the evaluation).
    """
    methods = [f"{kind} L{l}" for kind in ["attn", "norm"] for l in range(M.L)]
    cand = ALL
    if M.is_gpt2:
        cand = [e | dict(scores={m: np.append(e["scores"][m][:-1], -np.inf) for m in methods}) for e in ALL]
    t = perturb(M, cand, sel, methods, [1], [rule]).groupby("method").ld_drop.mean().loc[methods].to_frame()
    t["rho_abs_ig"] = [np.nanmean([spearman(ALL[i]["scores"][m], ALL[i]["scores"]["|ig|"]) for i in sel])
                       for m in methods]
    best = {kind: int(t[t.index.str.startswith(kind)].ld_drop.idxmax().split("L")[1]) for kind in ["attn", "norm"]}
    return t, best


# ---------- head ablation ----------

def head_scores(M, ALL, sel):
    """Attention each head puts on the IG top-3 words, mean over the selection part: (L, H)."""
    return np.mean([ALL[i]["head_att"][:, :, [w in topk(ALL[i]["scores"]["ig"], 3) for w in ALL[i]["wid"]]].sum(-1)
                    for i in sel], axis=0)


def head_effect(M, ALL, ev, heads):
    handles = M.ablate(heads)
    try:
        return effects(M, ALL, ev, [ALL[i]["ids"] for i in ev]).set_index("sent")
    finally:
        for h in handles:
            h.remove()


def matched_heads(M, chosen, rng):
    """Random heads, as many per layer as in `chosen`, avoiding `chosen` if the layer has enough others."""
    out = []
    for l in sorted({l for l, _ in chosen}):
        used = [h for x, h in chosen if x == l]
        other = [h for h in range(M.H) if h not in used]
        n = min(len(used), len(other))
        picks = [*rng.choice(other, n, replace=False), *rng.choice(used, len(used) - n, replace=False)]
        out += [(l, int(h)) for h in picks]
    return out


def ablation_test(M, ALL, sel, ev):
    """Selected heads vs random heads. Returns per-set means, per-sentence effects and the selected heads."""
    ranked = [divmod(int(i), M.H) for i in np.argsort(-head_scores(M, ALL, sel), axis=None)]
    every = [(l, h) for l in range(M.L) for h in range(M.H)]
    sets, per_sent = [], []
    if len(every) <= max(HEAD_SIZES):                # Tiny BERT: each head alone instead of sets
        for r, x in enumerate(ranked):
            eff = head_effect(M, ALL, ev, [x])
            sets.append(dict(size=1, set=f"head {x}", seed=-1) | eff.mean().to_dict())
            per_sent.append(eff.assign(size=1, set=f"head {x}"))
        return pd.DataFrame(sets), pd.concat(per_sent).reset_index(), ranked
    for size in HEAD_SIZES:
        chosen = ranked[:size]
        eff = head_effect(M, ALL, ev, chosen)
        sets.append(dict(size=size, set="selected", seed=-1) | eff.mean().to_dict())
        per_sent.append(eff.assign(size=size, set="selected"))
        for control in ["any layer", "same layers"]:
            effs = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                for _ in range(N_RAND_HEADS):
                    heads = ([every[i] for i in rng.choice(len(every), size, replace=False)]
                             if control == "any layer" else matched_heads(M, chosen, rng))
                    effs.append(head_effect(M, ALL, ev, heads))
                    sets.append(dict(size=size, set=control, seed=seed) | effs[-1].mean().to_dict())
            per_sent.append((sum(effs) / len(effs)).assign(size=size, set=control))
    return pd.DataFrame(sets), pd.concat(per_sent).reset_index(), ranked[:max(HEAD_SIZES)]


# ---------- statistics ----------

def spearman(a, b):
    """Rank correlation; NaN if one side is constant."""
    return np.nan if np.ptp(a) == 0 or np.ptp(b) == 0 else spearmanr(a, b)[0]


def boot(num, den=None):
    """Mean and 95 % bootstrap CI over sentences; with `den`, the ratio sum(num) / sum(den)."""
    num = np.asarray(num, float)
    den = np.ones(len(num)) if den is None else np.asarray(den, float)
    ok = ~(np.isnan(num) | np.isnan(den))
    num, den = num[ok], den[ok]
    i = np.random.default_rng(0).integers(0, len(num), (N_BOOT, len(num)))
    with np.errstate(invalid="ignore", divide="ignore"):
        lo, hi = np.nanpercentile(num[i].sum(1) / den[i].sum(1), [2.5, 97.5])
    return num.sum() / den.sum(), lo, hi


def fmt(num, den=None, d=2):
    return "{:.{d}f} [{:.{d}f}, {:.{d}f}]".format(*boot(num, den), d=d)


# ---------- tables from saved results (evaluation part only) ----------

GROUPS = ["all", "easy", "hard"]


def load(name):
    """Saved results of one model. words and sents keep the evaluation part only."""
    d = {f: pd.read_csv(OUT / name / f"{f}.csv", keep_default_na=False, na_values=[""])
         for f in ["words", "sentences", "perturb", "layers", "head_sets", "head_sentences"]}
    d["meta"] = json.loads((OUT / name / "meta.json").read_text())
    s, w = d["sentences"], d["words"]
    w["|ig|"] = w.ig.abs()
    in_sel = w.sent.isin(s.sent[s.part == "selection"])
    d["majority_positive"] = bool((w.loo_delete[in_sel] > 0).mean() > 0.5)    # majority sign, from the selection part
    d["sents"] = s[s.part == "evaluation"].set_index("sent")
    d["words"] = w[~in_sel].merge(s[["sent", "hard"]], on="sent")
    assert not set(d["perturb"].sent) & set(s.sent[s.part == "selection"])
    return d


def in_group(x, group):
    return x if group == "all" else x[x.hard == (group == "hard")]


def loo_agreement(d, methods, loo="loo_delete"):
    """Per sentence: Spearman of each method with signed and absolute leave-one-out."""
    rows = {i: {(m, kind): spearman(g[m], ref) for m in methods
                for kind, ref in [("signed", g[loo]), ("absolute", g[loo].abs())]}
            for i, g in d["words"].groupby("sent")}
    r = pd.DataFrame(rows).T
    return r, d["sents"].hard.loc[r.index]


def top3_split(d, group, by="ig", loo="loo_delete"):
    """Top-3 attention words split by the sign of `by`: mean leave-one-out effect and share that raise ld."""
    w = in_group(d["words"], group)
    top = w[w.groupby("sent").attn.rank(ascending=False, method="first") <= 3]
    out = {}
    for name, part in [("for", top[top[by] > 0]), ("against", top[top[by] < 0])]:
        g = part.groupby("sent")[loo]                # resample sentences, not words
        out[name] = dict(words=len(part), effect=boot(g.sum(), g.size()),
                         raises=boot(g.agg(lambda x: (x < 0).sum()), g.size()))
    return out


def sign_match(d, group, methods, top3=False, loo="loo_delete"):
    """Share of words whose sign matches leave-one-out, and the share for always guessing the majority sign."""
    w = in_group(d["words"], group)
    if top3:
        w = w[w.groupby("sent").attn.rank(ascending=False, method="first") <= 3]
    n = w.groupby("sent").size()
    hits = {m: (w[m] > 0) == (w[loo] > 0) for m in methods}
    hits["majority sign"] = (w[loo] > 0) == d["majority_positive"]
    per_sent = {m: h.groupby(w.sent).sum() for m, h in hits.items()}
    return per_sent, n


# ---------- everything for one model ----------

def run(name):
    t0 = time.time()
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    M, df = Classifier(name), load_sst2()
    sel, ev = get_split(len(df))
    cache = OUT / "cache" / f"{name}.pkl"            # explanations are the slow part
    if cache.exists():
        ALL, M.swapped = pickle.loads(cache.read_bytes())
    else:
        ALL = explain_all(M, df, sel)
        cache.parent.mkdir(exist_ok=True)
        (cache.parent / ".gitignore").write_text("*\n")
        cache.write_bytes(pickle.dumps((ALL, M.swapped)))
    print(f"{name}: explained {len(ALL)} sentences, {time.time() - t0:.0f} s", flush=True)

    layers, best = select_layers(M, ALL, sel, "delete")
    layers.to_csv(out / "layers.csv")
    for e in ALL:                                    # short names for the selected layers
        for new, old in [("attn", f"attn L{best['attn']}"), ("axg", f"axg L{best['attn']}"),
                         ("norm", f"norm L{best['norm']}")]:
            e["scores"][new] = e["scores"][old]
    methods = ["attn", "norm", "rollout", "axg", "ig", "|ig|"] + (["ig_mask"] if M.mask is not None else [])

    # one row per word: scores and leave-one-out effect
    words = pd.concat([pd.DataFrame(dict(sent=i, pos=range(e["n"]), word=e["words"])
                                    | {m: e["scores"][m] for m in methods if m != "|ig|"}) for i, e in enumerate(ALL)])
    for rule in M.rules:
        words[f"loo_{rule}"] = leave_one_out(M, ALL, rule)
    words.to_csv(out / "words.csv", index=False, float_format="%.6g")
    keys = ["n", "label", "pred", "p", "ld", "wrong", "hard", "ig_err", "ig_mask_err"]
    sents = pd.DataFrame([{k: e.get(k) for k in keys} for e in ALL]).rename_axis("sent").reset_index()
    sents["part"] = np.where(np.isin(sents.sent, sel), "selection", "evaluation")
    sents.to_csv(out / "sentences.csv", index=False, float_format="%.6g")
    print(f"{name}: leave-one-out done, {time.time() - t0:.0f} s", flush=True)

    perturb(M, ALL, ev, methods, K_LIST, M.rules, SEEDS).to_csv(out / "perturb.csv", index=False, float_format="%.6g")
    print(f"{name}: word removal done, {time.time() - t0:.0f} s", flush=True)
    sets, per_sent, heads = ablation_test(M, ALL, sel, ev)
    sets.to_csv(out / "head_sets.csv", index=False, float_format="%.6g")
    per_sent.to_csv(out / "head_sentences.csv", index=False, float_format="%.6g")
    (out / "meta.json").write_text(json.dumps(dict(
        checkpoint=MODELS[name][0], revision=MODELS[name][1], layers=M.L, heads=M.H, swapped_labels=M.swapped,
        attn_layer=best["attn"], norm_layer=best["norm"], selected_heads=heads, seconds=round(time.time() - t0)), indent=1))
    print(f"{name}: done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
