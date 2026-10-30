"""TinyForgeLM: multi-head causal attention and a pre-LayerNorm block.

Run from the project root after placing this file inside tinyforgelm/:
    python -m tinyforgelm.transformer_blocks

This module extends the single-head experiment. It contains small synthetic
checks, not a trained language model or a next-token training loop.
Only ordinary PyTorch layers, tensor operations and autograd are used.
"""

import math

import torch
from torch import nn


class MultiHeadCausalAttention(nn.Module):
    """Input/output: (batch, tokens, embedding_dim).

    Returned attention weights: (batch, heads, query_tokens, key_tokens).
    A token can attend to itself and earlier tokens.
    """

    def __init__(self, embedding_dim, num_heads, dropout=0.0):
        super().__init__()
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer.")
        if type(num_heads) is not int or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer.")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.key = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)
        self.attention_dropout = nn.Dropout(dropout)

    def _split_heads(self, vectors):
        batch, length, _ = vectors.shape
        # (B, T, C) -> (B, T, H, D) -> (B, H, T, D)
        vectors = vectors.reshape(batch, length, self.num_heads, self.head_dim)
        return vectors.transpose(1, 2)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError("Expected x with shape (batch, tokens, embedding_dim).")
        batch, length, width = x.shape
        if batch == 0 or length == 0 or width != self.embedding_dim:
            raise ValueError("Input needs a non-empty batch/sequence and the configured width.")

        query = self._split_heads(self.query(x))
        key = self._split_heads(self.key(x))
        value = self._split_heads(self.value(x))

        # Each head has its own (T, T) attention score matrix.
        scores = query @ key.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        future_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(future_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        attended = self.attention_dropout(weights) @ value

        # Put the heads back beside each other: (B, H, T, D) -> (B, T, C).
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.reshape(batch, length, self.embedding_dim)
        output = self.output_projection(attended)
        # Return probabilities before dropout so rows sum to one for inspection.
        return output, weights


class TransformerBlock(nn.Module):
    """Pre-LayerNorm block: attention residual, then feed-forward residual."""

    def __init__(self, embedding_dim, num_heads, dropout=0.0):
        super().__init__()
        self.attention = MultiHeadCausalAttention(
            embedding_dim, num_heads, dropout=dropout
        )
        self.norm_attention = nn.LayerNorm(embedding_dim)
        self.norm_feed_forward = nn.LayerNorm(embedding_dim)
        self.residual_dropout = nn.Dropout(dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        attention_output, _ = self.attention(self.norm_attention(x))
        x = x + self.residual_dropout(attention_output)
        x = x + self.feed_forward(self.norm_feed_forward(x))
        return x


def run_checks():
    """Small deterministic CPU checks of shapes, causality and gradient flow."""
    torch.manual_seed(42)
    batch, length, width, heads = 2, 5, 32, 4
    x = torch.randn(batch, length, width)
    attention = MultiHeadCausalAttention(width, heads, dropout=0.0).eval()
    block = TransformerBlock(width, heads, dropout=0.0).eval()

    with torch.no_grad():
        attention_output, weights = attention(x)
        block_output = block(x)
        assert attention_output.shape == (batch, length, width)
        assert weights.shape == (batch, heads, length, length)
        assert block_output.shape == x.shape
        assert torch.isfinite(block_output).all()

        future_mask = torch.triu(torch.ones(length, length, dtype=torch.bool), 1)
        assert torch.all(weights.masked_select(future_mask) == 0)
        assert torch.allclose(weights.sum(-1), torch.ones(batch, heads, length))

        # Changing the final input must not affect earlier outputs.
        changed_x = x.clone()
        changed_x[:, -1, :] += 10.0
        changed_attention, _ = attention(changed_x)
        changed_block = block(changed_x)
        assert torch.allclose(
            attention_output[:, :-1], changed_attention[:, :-1], atol=1e-6
        )
        assert torch.allclose(block_output[:, :-1], changed_block[:, :-1], atol=1e-6)

        # With both residual branches zeroed, the block must preserve its input.
        identity_block = TransformerBlock(width, heads, dropout=0.0).eval()
        identity_block.attention.output_projection.weight.zero_()
        identity_block.attention.output_projection.bias.zero_()
        identity_block.feed_forward[2].weight.zero_()
        identity_block.feed_forward[2].bias.zero_()
        assert torch.equal(identity_block(x), x)

    # This synthetic scalar only checks autograd; it is not next-token loss.
    block.train()
    block.zero_grad(set_to_none=True)
    gradient_check_loss = block(x).square().mean()
    gradient_check_loss.backward()
    for name, parameter in block.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all(), f"Invalid gradient: {name}"

    print("Input shape:", tuple(x.shape))
    print("Attention weights shape:", tuple(weights.shape))
    print("Transformer block output:", tuple(block_output.shape))
    print("Multi-head shapes, mask and probabilities: PASS")
    print("Block causality and residual connections: PASS")
    print("Backward gradient flow: PASS")
    print("Module checks completed; language-model training is a later step.")


if __name__ == "__main__":
    run_checks()
