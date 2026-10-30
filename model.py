"""TinyForgeLM: a small decoder-only language model, implemented in PyTorch.

Run from the project root:
    python -m tinyforgelm.model

The demo reads the saved teaching tokenizer and checks a forward pass,
next-token loss, gradient flow and full-model causality on one toy text.
It does not perform optimizer updates or report a held-out research result.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .transformer_blocks import TransformerBlock


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context_length: int = 32
    embedding_dim: int = 32
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.0

    def __post_init__(self):
        for name in (
            "vocab_size", "context_length", "embedding_dim", "num_heads", "num_layers"
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")


class TinyForgeLM(nn.Module):
    """Token IDs (B, T) -> unnormalized next-token scores (B, T, V)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size, config.embedding_dim
        )
        self.position_embedding = nn.Embedding(
            config.context_length, config.embedding_dim
        )
        self.embedding_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                config.embedding_dim,
                config.num_heads,
                dropout=config.dropout,
            )
            for _ in range(config.num_layers)
        ])

        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.lm_head = nn.Linear(
            config.embedding_dim, config.vocab_size, bias=False
        )
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, token_ids):
        if token_ids.ndim != 2 or token_ids.dtype != torch.long:
            raise ValueError("Expected integer token IDs with shape (batch, tokens).")
        batch, length = token_ids.shape
        if batch == 0 or length == 0:
            raise ValueError("The input batch and sequence must be non-empty.")
        if length > self.config.context_length:
            raise ValueError("Input is longer than the configured context length.")

        positions = torch.arange(length, device=token_ids.device).unsqueeze(0)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        # Cross-entropy takes logits directly; no softmax is needed here.
        return self.lm_head(x)


def next_token_loss(logits, targets):
    """Compare logits at position t with the token that follows input position t.

    The caller shifts the data: inputs = ids[:-1], targets = ids[1:].
    No padding is used in the current teaching example.
    """
    if logits.ndim != 3 or targets.shape != logits.shape[:2]:
        raise ValueError("Expected logits (B, T, V) and targets (B, T).")
    if targets.dtype != torch.long:
        raise ValueError("Targets must be integer token IDs.")
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
    )


def run_checks():
    from .tokenizer import ByteBPETokenizer

    torch.manual_seed(42)
    tokenizer_path = Path("runs/tokenizer_demo/tokenizer.json")
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    config = ModelConfig(vocab_size=tokenizer.vocab_size)
    model = TinyForgeLM(config)

    text = "The little cat found a red ball."
    ids = tokenizer.encode(text, add_eos=True)
    if len(ids) < 3:
        raise ValueError("This debug example needs at least three token IDs.")
    ids = ids[:config.context_length + 1]
    sequence = torch.tensor([ids], dtype=torch.long)

    # One-position shift: each input token is paired with the following token.
    inputs = sequence[:, :-1]
    targets = sequence[:, 1:]
    logits = model(inputs)
    loss = next_token_loss(logits, targets)

    assert logits.shape == (*inputs.shape, config.vocab_size)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all(), f"Invalid gradient: {name}"

    # Check causality after embeddings, all blocks and the language-model head.
    model.eval()
    with torch.no_grad():
        original_logits = model(inputs)
        changed_inputs = inputs.clone()
        changed_inputs[:, -1] = (changed_inputs[:, -1] + 1) % config.vocab_size
        changed_logits = model(changed_inputs)
        assert torch.allclose(
            original_logits[:, :-1], changed_logits[:, :-1], atol=1e-6
        )

    print("Toy text:", text)
    print("Input IDs:", inputs[0].tolist())
    print("Target IDs:", targets[0].tolist())
    print("Input shape:", tuple(inputs.shape))
    print("Logits shape:", tuple(logits.shape))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Debug loss on toy text BEFORE training:", round(loss.item(), 4))
    print("Forward shapes and finite next-token loss: PASS")
    print("Full-model causal masking: PASS")
    print("Backward gradient flow: PASS")
    print("No optimizer updates or held-out evaluation have been run by this demo.")


if __name__ == "__main__":
    run_checks()
