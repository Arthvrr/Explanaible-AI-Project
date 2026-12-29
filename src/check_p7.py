"""Quick checks of p7.py on 20 sentences per model: python src/check_p7.py [model ...]"""
import sys

import numpy as np
import torch

from p7 import MODELS, Classifier, effects, load_sst2, margin

df = load_sst2().iloc[:20]
for name in sys.argv[1:] or MODELS:
    M = Classifier(name)
    enc = [M.encode(s) for s in df.sentence]
    x = max(enc, key=lambda e: len(e["ids"]) - e["n"])       # the sentence with the most split words
    print(f"\n{name}: {M.L} x {M.H}, reads position {M.read}, pad {M.pad}, mask {M.mask}")
    print("  pieces -> words:", [("|".join(t for t, w in zip(M.tok.convert_ids_to_tokens(x["ids"]), x["wid"]) if w == i), word)
                                 for i, word in enumerate(x["words"])][:14])
    ALL = [M.explain(e) for e in enc]
    acc = np.mean([e["pred"] == y for e, y in zip(ALL, df.label)])
    err = max(e["ig_err"] for e in ALL)

    # batched, padded ids give the same ld as the single sentence from embeddings
    d_batch = effects(M, ALL, range(20), [e["ids"] for e in ALL]).ld_drop.abs().max()

    # decomposition: head outputs summed over heads and pieces + bias = the attention layer's real output;
    # ablating one head removes exactly that head's part
    seen, d_dec, d_abl, d_read, d_row = {}, 0, 0, 0, 0
    emb = M.embed(torch.tensor([x["ids"]], device=M.model.device)).requires_grad_()
    out = M.forward(emb, output_attentions=True, output_hidden_states=True)
    for l in range(M.L):
        proj = M.parts(l)[1]
        parts = M.head_outputs(l, out.attentions[l][0], out.hidden_states[l][0]).sum(1)     # (H, dim)
        for heads in [[], [(l, 1)]]:
            hs = M.ablate(heads) + [proj.register_forward_hook(lambda m, i, o: seen.update(o=o[0, M.read]))]
            M.forward(emb)
            [h.remove() for h in hs]
            want = parts.sum(0) + proj.bias - (parts[1] if heads else 0)
            diff = (seen["o"] - want).abs().max().item() / want.abs().max().item()
            if heads:
                d_abl = max(d_abl, diff)
            else:
                d_dec = max(d_dec, diff)
    # in the last layer only the attention row of the read position can influence the output
    g = torch.autograd.grad(margin(out.logits, out.logits[0].argmax().item()).sum(), out.attentions)[-1][0]
    rows = g.abs().amax((0, 2))
    assert rows.argmax().item() == M.read % len(rows) and (rows > 0).sum() == 1
    print(f"  accuracy {acc:.2f}, max IG error {err:.3f}, batched vs single {d_batch:.1e}, "
          f"decomposition {d_dec:.1e}, ablation {d_abl:.1e} (relative)")
    assert d_batch < 1e-3 and d_dec < 1e-3 and d_abl < 1e-3

    if M.is_gpt2:                                            # does the IG baseline keep the read position?
        base = torch.full((1, len(x["ids"])), M.pad, device=M.model.device)
        o = M.forward(M.embed(base), output_hidden_states=True)
        last = M.model.score(o.hidden_states[-1])[0]
        by_ids = M.model(input_ids=base).logits[0]
        print(f"  all-baseline input: from embeddings {o.logits[0].tolist()}, last position {last[-1].tolist()}, "
              f"from ids {by_ids.tolist()} = position {(last - by_ids).abs().sum(1).argmin().item()} of {len(last)}")
        assert torch.allclose(o.logits[0], last[-1], atol=1e-3)
