"""LebNet exercise implementation and supplied baseline components."""
import math, torch
from torch import nn

def perplexity(loss) -> float:
    """Perplexity = exp(loss). `loss` is a mean cross-entropy (a float or 0-d tensor)."""
    # Implement perplexity from the formula above.
    return float(math.exp(float(loss)))

class FeedForward(nn.Module):
    """A small MLP: Linear -> ReLU -> Linear. Our basic neural building block."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        # Build the MLP described above (Linear -> ReLU -> Linear).
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),                      # without this the two Linears collapse into one
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., in_dim) -> (..., out_dim)."""
        return self.net(x)

# PROVIDED — an embedding plus your FeedForward. That's the whole Bengio LM.
class FeedForwardLM(nn.Module):
    """Bengio-style feedforward language model over a fixed context window."""

    def __init__(self, vocab_size: int, context: int, n_embd: int = 32, hidden: int = 128):
        super().__init__()
        self.context = context
        self.emb = nn.Embedding(vocab_size, n_embd)
        self.ff = FeedForward(context * n_embd, hidden, vocab_size)   # your building block

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        e = self.emb(idx).view(idx.shape[0], -1)   # embed + concatenate the window
        return self.ff(e)                          # (B, vocab_size) logits

def softmax(scores: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically-stable softmax along `dim`. Output sums to 1 along `dim`."""
    # Implement the (numerically stable) softmax from the formula above.
    scores = scores - scores.max(dim=dim, keepdim=True).values
    e = torch.exp(scores)
    return e / e.sum(dim=dim, keepdim=True)

def attention_scores(q, k):
    """q, k: (B, T, head_size)  ->  (B, T, T) scaled dot-product scores."""
    d_k = q.shape[-1]
    return (q @ k.transpose(-2, -1)) / math.sqrt(d_k)

# PROVIDED — mask out the future before the softmax.
def apply_causal_mask(scores, tril):
    """scores: (B, T, T), tril: (T, T) lower-triangular of 1s.
    Return scores with the future positions (where tril == 0) set to -inf."""
    return scores.masked_fill(tril == 0, float("-inf"))

class Head(nn.Module):
    """A single causal self-attention head."""

    def __init__(self, n_embd: int, head_size: int, block_size: int):   # PROVIDED
        super().__init__()
        self.head_size = head_size
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, n_embd) -> (B, T, head_size). Assemble the steps above; store the
        attention weights on self.attn (the visualization reads them)."""
        B, T, C = x.shape
        q = self.query(x)                                        # (B, T, head_size)
        k = self.key(x)                                          # (B, T, head_size)
        v = self.value(x)                                        # (B, T, head_size)

        scores = attention_scores(q, k)                          # (B, T, T)
        scores = apply_causal_mask(scores, self.tril[:T, :T])    # slice tril to T, not block_size
        self.attn = softmax(scores, dim=-1)                      # (B, T, T), rows sum to 1

        return self.attn @ v                                     # (B, T, head_size)

class Block(nn.Module):
    """A Transformer decoder block: masked self-attention + feed-forward, each with
    a residual connection and pre-LayerNorm."""

    def __init__(self, n_embd: int, block_size: int):   # PROVIDED
        super().__init__()
        self.sa = Head(n_embd, n_embd, block_size)
        self.ff = FeedForward(n_embd, 4 * n_embd, n_embd)   # your Part 1 building block
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, n_embd) -> (B, T, n_embd). Attention then feed-forward, each with
        pre-norm and a residual connection (see the two equations above)."""
        x = x + self.sa(self.ln1(x))    # tokens communicate
        x = x + self.ff(self.ln2(x))    # each token computes, independently
        return x

class GPT(nn.Module):
    """A small decoder-only Transformer (GPT-style) language model."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int = 64, n_layer: int = 3):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, T) integer ids -> (B, T, vocab_size) logits."""
        B, T = idx.shape
        # Add token + positional embeddings, run the blocks, apply the final LayerNorm,
        # and project to vocab-sized logits (see the section above).
        # One gotcha: build the positions with torch.arange(T, device=idx.device) so they
        # sit on the same device (GPU/CPU) as the input.
        tok_emb = self.token_embedding(idx)                                    # (B, T, n_embd)
        pos = torch.arange(T, device=idx.device)                               # same device as input
        pos_emb = self.position_embedding(pos)                                 # (T, n_embd)
        x = tok_emb + pos_emb                                                  # broadcasts over the batch

        x = self.blocks(x)                                                     # (B, T, n_embd)
        x = self.ln_f(x)                                                       # final LayerNorm
        return self.lm_head(x)                                                 # (B, T, vocab_size)