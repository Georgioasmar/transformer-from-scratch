# Adapted from LebNet course utilities
from __future__ import annotations

import math
import os
import re

try:
    import torch
except Exception:  # pragma: no cover
    torch = None
try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None


# ============================================================================
# 1. DATA & TRAINING HELPERS  (used by the notebook; you don't edit these)
# ----------------------------------------------------------------------------
# DATASET: TinyStories (~10M chars of simple children's stories), bundled as
# data/input.txt and treated as a WORD-level corpus. `tokenize` splits text into
# words + punctuation (newlines -> the <nl> token); `load_data` keeps the most
# frequent `vocab_size` tokens and maps the rest to <unk>.
# ============================================================================
def tokenize(text: str):
    """Split raw text into word/punctuation tokens (newline -> '<nl>')."""
    text = text.replace("\n", " <nl> ")
    text = re.sub(r'([.,;:!?()\[\]\-"])', r" \1 ", text)   # punctuation -> its own token
    return text.split()


def _detokenize(tokens):
    """Best-effort inverse of `tokenize`: join tokens back into readable text."""
    s = " ".join(tokens)
    s = s.replace(" <nl> ", "\n").replace("<nl>", "\n")
    s = re.sub(r'\s+([.,;:!?])', r"\1", s)     # no space before closing punctuation
    s = re.sub(r'([(\[])\s+', r"\1", s)        # no space after opening bracket
    return s


def load_data(vocab_size: int = 8000, split_frac: float = 0.9):
    """Load the WORD-level TinyStories corpus.

    Args:
        vocab_size: keep the `vocab_size - 1` most frequent tokens; everything
            rarer maps to <unk> (index 0). A larger vocabulary covers more words
            but makes the model's output layer bigger.
        split_frac: fraction of tokens used for training (the rest are validation).
    Returns a dict with:
        text        : the raw string.
        vocab       : list of the kept tokens (index 0 is '<unk>').
        vocab_size  : number of kept tokens V.
        stoi, itos  : token<->id lookup dicts.
        encode      : str  -> list[int]  (unknown tokens become <unk> = 0).
        decode      : list[int] -> str   (a readable de-tokenization).
        data        : 1-D LongTensor of every token id in the corpus.
        train_data  : the first `split_frac` of `data`.
        val_data    : the remaining tail of `data`.
    """
    from collections import Counter
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "data", "input.txt")
    if not os.path.exists(path):
        raise RuntimeError(f"dataset not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    tokens = tokenize(text)
    counts = Counter(tokens)
    # index 0 is reserved for <unk>; fill the rest with the most common tokens
    vocab = ["<unk>"] + [w for w, _ in counts.most_common(vocab_size - 1)]
    stoi = {w: i for i, w in enumerate(vocab)}
    itos = {i: w for i, w in enumerate(vocab)}

    def encode(s):
        return [stoi.get(w, 0) for w in tokenize(s)]

    def decode(ids):
        return _detokenize([itos[int(i)] for i in ids])

    data = torch.tensor([stoi.get(w, 0) for w in tokens], dtype=torch.long)
    n = int(split_frac * len(data))
    return {
        "text": text, "vocab": vocab, "vocab_size": len(vocab),
        "stoi": stoi, "itos": itos, "encode": encode, "decode": decode,
        "data": data, "train_data": data[:n], "val_data": data[n:],
    }


def get_device():
    """Return 'cuda' if a GPU is available, else 'cpu'. Use this everywhere so the
    same notebook runs fast on a GPU and still works on a laptop CPU."""
    return "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"


def get_batch(data, block_size: int, batch_size: int = 32, device: str = "cpu"):
    """Sample a batch of contiguous chunks for SEQUENCE modelling (the Transformer).

    Args:
        data: a 1-D LongTensor of token ids (e.g. train_data).
        block_size: context length T (how many tokens the model sees at once).
        batch_size: number of independent sequences B in the batch.
        device: where to place the batch ('cpu' or 'cuda').
    Returns:
        x: (B, T) inputs.
        y: (B, T) targets — x shifted left by one, so y[b, t] is the token that
           follows x[b, t]. Every position is a next-token prediction.
    """
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def get_batch_ff(data, context: int, batch_size: int = 64, device: str = "cpu"):
    """Sample a batch for the FIXED-WINDOW feedforward LM (Part 1).

    Args:
        data: a 1-D LongTensor of token ids.
        context: number of previous characters the model conditions on.
        batch_size: number of examples B.
        device: where to place the batch ('cpu' or 'cuda').
    Returns:
        x: (B, context) the previous `context` characters.
        y: (B,)         the single next character to predict.
    """
    ix = torch.randint(len(data) - context - 1, (batch_size,))
    x = torch.stack([data[i:i + context] for i in ix])
    y = torch.stack([data[i + context] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def average_loss(model, sample_batch, vocab_size: int, batches: int = 50):
    """Mean cross-entropy of `model` over `batches` freshly-sampled batches.

    `sample_batch` is a zero-argument callable returning (x, y) — e.g.
    `lambda: get_batch(val_data, block_size=32, batch_size=64)`. Uses PyTorch's
    cross-entropy internally (an evaluation utility — your own cross_entropy_loss
    is what you train with). Handy for reporting validation loss/perplexity.
    """
    import torch.nn.functional as F
    model.eval()
    tot = 0.0
    for _ in range(batches):
        x, y = sample_batch()
        logits = model(x)
        tot += F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1)).item()
    model.train()
    return tot / batches


@torch.no_grad()
def generate(model, idx, max_new_tokens: int, block_size: int):
    """Autoregressively sample from a Transformer (the "iterative generation" loop).

    Args:
        model: a GPT-style model mapping (B, T) ids -> (B, T, vocab) logits.
        idx: (B, T0) LongTensor of seed context (may be a single token).
        max_new_tokens: how many new tokens to append.
        block_size: the model's maximum context length (crop to the last
            block_size tokens each step).
    Returns:
        (B, T0 + max_new_tokens) LongTensor.
    """
    model.eval()
    idx = idx.to(next(model.parameters()).device)   # follow the model onto GPU/CPU
    for _ in range(max_new_tokens):
        logits = model(idx[:, -block_size:])[:, -1, :]      # (B, vocab)
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)        # (B, 1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


@torch.no_grad()
def generate_ff(model, data_dict, context: int, max_new_tokens: int,
                prompt: str = "\n"):
    """Autoregressively sample from the fixed-window feedforward LM.

    Feeds the last `context` characters, samples the next one, and repeats.
    Returns the generated string (including the prompt).
    """
    model.eval()
    device = next(model.parameters()).device
    encode, decode = data_dict["encode"], data_dict["decode"]
    ids = encode(prompt)
    for _ in range(max_new_tokens):
        window = ids[-context:]
        if len(window) < context:                # left-pad short seeds with 0
            window = [0] * (context - len(window)) + window
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(x)[0]                      # (vocab,)
        probs = torch.softmax(logits, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1))
        ids.append(nxt)
    return decode(ids)


def plot_loss_curve(history, title: str = "Training loss"):
    """history: a list of per-step losses, or a dict label -> list."""
    if plt is None:
        print("matplotlib not available")
        return
    plt.figure(figsize=(6, 4))
    if isinstance(history, dict):
        for label, vals in history.items():
            plt.plot(vals, label=str(label))
        plt.legend()
    else:
        plt.plot(history)
    plt.xlabel("step"); plt.ylabel("loss"); plt.title(title)
    plt.grid(alpha=0.3); plt.show()


def plot_attention(head, data_dict, sentence: str):
    """Run a single attention `head` on `sentence` and heat-map its attention matrix.

    After a forward pass your Head should store the softmax weights on
    `head.attn` (shape (B, T, T)); this reads them back. Row t shows how much
    position t attends to each earlier position (a causal head is lower-triangular).
    """
    if plt is None:
        print("matplotlib not available")
        return
    import torch.nn as nn
    encode = data_dict["encode"]
    try:
        device = next(head.parameters()).device
    except StopIteration:
        device = "cpu"
    ids = torch.tensor([encode(sentence)], dtype=torch.long, device=device)
    # Embed the characters so the head has vectors to attend over. We use a
    # throwaway random embedding just for visualization.
    T = ids.shape[1]
    n_embd = head.key.in_features if hasattr(head, "key") else 16
    torch.manual_seed(0)
    emb = nn.Embedding(data_dict["vocab_size"], n_embd).to(device)
    x = emb(ids)
    head.eval()
    with torch.no_grad():
        head(x)
    attn = getattr(head, "attn", None)
    if attn is None:
        print("head has no .attn attribute — store the softmax weights on "
              "self.attn inside Head.forward to visualize them.")
        return
    A = attn[0].detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(A, cmap="viridis")
    ticks = list(range(T))
    labels = [data_dict["itos"][int(i)].replace("<nl>", "\\n") for i in ids[0].tolist()]
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=8, rotation=90)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("attends to (key)"); ax.set_ylabel("query position")
    ax.set_title("Attention weights")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); plt.show()


# ============================================================================
# 2. SELF-CHECKS  (the pieces you implement)
# ============================================================================
GREEN, RED, YELLOW, RESET = "\033[92m", "\033[91m", "\033[93m", "\033[0m"


