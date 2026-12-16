"""The three trained systems. Each picks one of six settings inside the N labels it is given, then refits on all N.

Every system uses the same inner split (80% fit, 20% check, stratified by label) and the same rule: highest accuracy
on the inner check, ties to the lower log loss, then to the first setting listed. No label outside the N is used.
"""
from __future__ import annotations

import math
import random

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
MAX_TOKENS = 96
LORA = dict(task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.1,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
SETTINGS = {
    "tfidf": [(feat, c) for feat in ("word+char", "word") for c in (4.0, 1.0, 16.0)],
    "embed": [(pool, c) for pool in ("mean", "last") for c in (0.01, 0.001, 0.1)],
    "lora": [(lr, ep) for lr in (3e-4, 1e-4) for ep in (4, 2, 6)],
}


def inner_split(y: list[int], seed: int) -> tuple[list[int], list[int]]:
    """Positions for fitting and checking: 20% of each class, at least one, is held for checking."""
    rng = random.Random(f"inner-{seed}")
    check: list[int] = []
    for cls in (0, 1):
        pos = [i for i, v in enumerate(y) if v == cls]
        rng.shuffle(pos)
        check += pos[:max(1, round(0.2 * len(pos)))]
    held = set(check)
    return [i for i in range(len(y)) if i not in held], sorted(check)


def score(p1: list[float], y: list[int]) -> tuple[float, float]:
    """(accuracy at 0.5, log loss) of predicted probabilities of class 1."""
    acc = sum((p > 0.5) == bool(v) for p, v in zip(p1, y)) / len(y)
    eps = 1e-6
    loss = -sum(math.log(min(max(p if v else 1 - p, eps), 1)) for p, v in zip(p1, y)) / len(y)
    return acc, loss


def pick(tuning: list[dict]) -> int:
    """Index of the chosen setting: best accuracy, then lowest log loss, then first listed."""
    return min(range(len(tuning)), key=lambda i: (-tuning[i]["acc"], tuning[i]["loss"], i))


def fit_tfidf(x: list[str], y: list[int], setting: tuple):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union

    feat, c = setting
    parts = [TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)]
    if feat == "word+char":
        parts.append(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True))
    return make_pipeline(make_union(*parts), LogisticRegression(C=c, max_iter=3000, class_weight="balanced")).fit(x, y)


def fit_embed(x, y: list[int], setting: tuple):
    """x: array of frozen embeddings for the chosen pooling."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=setting[1], max_iter=5000,
                                                              class_weight="balanced")).fit(x, y)


def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    return tok


def batches(tok, texts: list[str], size: int):
    """(positions, encoded batch), longest sentences together so little is spent on padding."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for i in range(0, len(order), size):
        pos = order[i:i + size]
        yield pos, tok([texts[j] for j in pos], return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS)


def embed_texts(texts: list[str]) -> dict:
    """Frozen last-layer embeddings of the same base model: mean over tokens, and the last token."""
    import numpy as np
    import torch
    from transformers import AutoModel

    tok = tokenizer()
    m = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    out = {k: np.zeros((len(texts), m.config.hidden_size), dtype=np.float32) for k in ("mean", "last")}
    with torch.no_grad():
        for pos, enc in batches(tok, texts, 32):
            h = m(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1)
            out["mean"][pos] = ((h * mask).sum(1) / mask.sum(1)).numpy()
            out["last"][pos] = h[torch.arange(len(pos)), enc["attention_mask"].sum(1) - 1].numpy()
    return out


def new_lora(seed: int):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification

    torch.manual_seed(seed)
    m = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=2, dtype=torch.float32)
    m.config.pad_token_id = tokenizer().pad_token_id
    return get_peft_model(m, LoraConfig(**LORA))


def lora_proba(m, tok, texts: list[str]) -> list[float]:
    import torch

    m.eval()
    out = [0.0] * len(texts)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for pos, enc in batches(tok, texts, 32):
            p = torch.softmax(m(**enc).logits.float(), -1)[:, 1]
            for j, v in zip(pos, p.tolist()):
                out[j] = v
    return out


def train_lora(x: list[str], y: list[int], lr: float, epochs: int, seed: int, after_epoch=None):
    """Batch 8, AdamW at a constant rate, gradient clipping at 1. after_epoch(epoch, model) is called at each end."""
    import torch

    tok, m = tokenizer(), new_lora(seed)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(f"order-{seed}")
    for ep in range(1, epochs + 1):
        m.train()
        order = list(range(len(x)))
        rng.shuffle(order)
        for i in range(0, len(order), 8):
            b = order[i:i + 8]
            enc = tok([x[j] for j in b], return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = m(**enc).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([y[j] for j in b]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad()
        if after_epoch:
            after_epoch(ep, m)
    return m, tok


def tune_lora(x: list[str], y: list[int], xc: list[str], yc: list[int], seed: int) -> list[dict]:
    """One run per learning rate; the epoch counts are read from the same run, since the rate is constant."""
    found = {}
    for lr in sorted({s[0] for s in SETTINGS["lora"]}):
        wanted = {ep for r, ep in SETTINGS["lora"] if r == lr}
        tok = tokenizer()

        def check(ep, m, lr=lr, wanted=wanted, tok=tok):
            if ep in wanted:
                found[(lr, ep)] = score(lora_proba(m, tok, xc), yc)

        train_lora(x, y, lr, max(wanted), seed, check)
    return [{"setting": s, "acc": found[s][0], "loss": found[s][1]} for s in SETTINGS["lora"]]
