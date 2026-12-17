"""Training pipeline.  python -m training.train"""
import copy, json, pickle, random, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config as C
from models.transformer_encoder import CharTokenizer
from models.evidence_model import EvidenceModel
from models.classifier import FakeNewsVerifier
from modules.source_credibility import credibility_vector
from modules.confidence_estimation import fit_temperature, softmax

MODES = {"text_only": [1, 0, 0], "text_evidence": [1, 1, 0], "full_fusion": [1, 1, 1]}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def build_features(df, tok, em):
    ids, ev, ev_m, cr, cr_m = [], [], [], [], []
    for _, r in df.iterrows():
        ids.append(tok.encode(r.headline, r.body))
        e = em.run(r.headline, r.body, r.language, r.pub_date)         # cutoff = article date
        ev.append(e.vector); ev_m.append(e.mask)
        c, m = credibility_vector(r.source); cr.append(c); cr_m.append(m)
    return dict(ids=torch.tensor(ids), evid=torch.tensor(np.array(ev)), ev_mask=torch.tensor(ev_m, dtype=torch.float32),
                cred=torch.tensor(np.array(cr)), cr_mask=torch.tensor(cr_m, dtype=torch.float32),
                y=torch.tensor(df.label.map(C.LABEL2ID).values))


def make_mask(F, mode, train=False):
    base = torch.tensor(MODES[mode], dtype=torch.float32)
    n = len(F["y"])
    m = torch.ones(n, 3) * base
    m[:, 1] *= F["ev_mask"]; m[:, 2] *= F["cr_mask"]
    if train and mode != "text_only":      # source dropout so the model learns to cope with missing evidence
        drop = (torch.rand(n) < 0.10).float()
        m[:, 1] *= (1 - drop)
    return m


def batches(F, mask, idx, bs):
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield F["ids"][j], F["evid"][j], F["cred"][j], mask[j], F["y"][j]


def logits_for(model, F, mode, bs=64):
    model.eval(); out, att = [], []
    mask = make_mask(F, mode)
    with torch.no_grad():
        for ids, ev, cr, m, y in batches(F, mask, torch.arange(len(F["y"])), bs):
            lg, a = model(ids, ev, cr, m); out.append(lg); att.append(a)
    return torch.cat(out).numpy(), torch.cat(att).numpy()


def train_one(Ftr, Fva, vocab_size, mode, seed, log=None):
    set_seed(seed)
    model = FakeNewsVerifier(vocab_size)
    cnt = np.bincount(Ftr["y"].numpy(), minlength=3)
    w = torch.tensor(len(Ftr["y"]) / (3 * cnt), dtype=torch.float32)       # class weights from TRAIN only
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    best, best_state, bad, hist = 1e9, None, 0, []
    vmask = make_mask(Fva, mode)
    for ep in range(C.EPOCHS):
        model.train()
        mask = make_mask(Ftr, mode, train=True)
        perm = torch.randperm(len(Ftr["y"]))
        tl = 0
        for ids, ev, cr, m, y in batches(Ftr, mask, perm, C.BATCH_SIZE):
            opt.zero_grad(); lg, _ = model(ids, ev, cr, m); loss = lossf(lg, y); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tl += loss.item() * len(y)
        model.eval()
        with torch.no_grad():
            vlg, _ = model(Fva["ids"], Fva["evid"], Fva["cred"], vmask)
            vl = lossf(vlg, Fva["y"]).item(); vacc = (vlg.argmax(1) == Fva["y"]).float().mean().item()
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(Ftr["y"]), val_loss=vl, val_acc=vacc))
        if log and (ep % 10 == 0 or ep == C.EPOCHS - 1):
            log(f"    [{mode} seed={seed}] epoch {ep+1:02d} train_loss={tl/len(Ftr['y']):.4f} val_loss={vl:.4f} val_acc={vacc:.3f}")
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= C.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, hist


def main():
    t0 = time.time()
    df = pd.read_csv(C.PROCESSED_DIR / "processed.csv")
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
    tok = CharTokenizer().fit(pd.concat([tr.headline, tr.body]).tolist())       # vocab from TRAIN only
    em = EvidenceModel()
    print(f"train={len(tr)} val={len(va)} test={len(te)} vocab={len(tok)}")
    Ftr, Fva, Fte = (build_features(d, tok, em) for d in (tr, va, te))
    results = {}
    for mode in MODES:
        for seed in C.EVAL_SEEDS:
            model, hist = train_one(Ftr, Fva, len(tok), mode, seed, log=print)
            vlg, _ = logits_for(model, Fva, mode); tlg, att = logits_for(model, Fte, mode)
            T = fit_temperature(vlg, Fva["y"].numpy())
            results[(mode, seed)] = dict(val_logits=vlg, test_logits=tlg, attention=att, T=T, hist=hist)
            if mode == "full_fusion" and seed == C.SEED:
                torch.save(model.state_dict(), C.ARTIFACT_DIR / "model.pt")
                with open(C.ARTIFACT_DIR / "meta.json", "w", encoding="utf-8") as f:
                    json.dump(dict(vocab=tok.vocab, temperature=T, mode="full_fusion", seed=seed,
                                   encoder_mode=C.ENCODER_MODE), f, ensure_ascii=False)
                pd.DataFrame(hist).to_csv(C.EVAL_DIR / "training_history.csv", index=False)
    with open(C.ARTIFACT_DIR / "results.pkl", "wb") as f:
        pickle.dump(dict(results=results, test=te, val=va, y_test=Fte["y"].numpy(), y_val=Fva["y"].numpy(),
                         ev_mask_test=Fte["ev_mask"].numpy(),
                         n_params=sum(p.numel() for p in model.parameters())), f)
    print(f"finished in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
