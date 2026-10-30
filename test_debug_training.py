"""Meaningful training invariants; no dataset downloads or long training runs."""

import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from scripts.prepare_debug_data import leakage_safe_split
from scripts.train_debug import (
    evaluate, generate, make_optimizer, restore_checkpoint, save_checkpoint, update_once,
)
from tinyforgelm import ByteBPETokenizer
from tinyforgelm.model import ModelConfig, TinyForgeLM


class DebugTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        self.config = {
            "learning_rate": 0.001, "weight_decay": 0.01, "max_grad_norm": 1.0,
            "batch_size": 2, "context_length": 8,
        }
        self.model = TinyForgeLM(ModelConfig(
            vocab_size=32, context_length=8, embedding_dim=16,
            num_heads=4, num_layers=1, dropout=0.2,
        ))
        self.optimizer = make_optimizer(self.model, self.config)
        self.generator = torch.Generator().manual_seed(99)
        self.tokens = torch.arange(160, dtype=torch.long) % 32
        self.fingerprints = {"fixture": "synthetic-stream-v1"}

    def _save(self, path):
        save_checkpoint(
            path, self.model, self.optimizer, self.generator,
            self.config, self.fingerprints, update=1, consumed_tokens=16,
            training_seconds=0.0, initial_validation={"unit_test_fixture": True},
        )

    def test_resume_reproduces_next_update_including_dropout_and_adamw(self):
        update_once(self.model, self.optimizer, self.tokens, self.generator, self.config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            self._save(path)
            expected_loss, expected_targets = update_once(
                self.model, self.optimizer, self.tokens, self.generator, self.config
            )
            expected_weights = {name: value.clone() for name, value in self.model.state_dict().items()}
            restored, optimizer, generator, payload = restore_checkpoint(
                path, self.config, self.fingerprints
            )
            actual_loss, actual_targets = update_once(
                restored, optimizer, self.tokens, generator, self.config
            )
            self.assertEqual(payload["consumed_target_tokens"], 16)
            self.assertEqual(expected_targets, actual_targets)
            self.assertEqual(expected_loss, actual_loss)
            for name, value in restored.state_dict().items():
                self.assertTrue(torch.equal(value, expected_weights[name]), name)
            self.assertTrue(torch.equal(generator.get_state(), self.generator.get_state()))

    def test_checkpoint_rejects_changed_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            self._save(path)
            with self.assertRaises(ValueError):
                restore_checkpoint(path, self.config, {"fixture": "changed"})

    def test_validation_weights_all_targets_including_short_final_chunk(self):
        class ConstantLogits(nn.Module):
            def forward(self, token_ids):
                logits = torch.zeros(*token_ids.shape, 5)
                logits[..., 0] = 1.0
                return logits

        result = evaluate(ConstantLogits(), torch.tensor([1, 1, 1, 1, 0]), 3)
        self.assertEqual(result["target_count"], 4)
        self.assertAlmostEqual(result["loss"], math.log(math.e + 4) - 0.25, places=6)

    def test_perplexity_overflow_is_explicit(self):
        class ExtremeLogits(nn.Module):
            def forward(self, token_ids):
                logits = torch.zeros(*token_ids.shape, 2)
                logits[..., 0] = 1000.0
                return logits

        result = evaluate(ExtremeLogits(), torch.tensor([1, 1, 1]), 2)
        self.assertTrue(math.isfinite(result["loss"]))
        self.assertIsNone(result["perplexity"])

    def test_transitive_leakage_groups_preserve_within_training_duplicates(self):
        first = "one two three four five six seven eight nine ten"
        middle = first + " extra"
        last = "extra " + middle
        unique = "A completely different story about a purple moon and quiet ocean."
        train = [
            {"id": "t0", "text": first}, {"id": "t1", "text": middle},
            {"id": "t2", "text": unique}, {"id": "t3", "text": unique},
        ]
        validation = [{"id": "v0", "text": last}, {"id": "v1", "text": last.upper()}]
        kept_train, kept_validation = leakage_safe_split(train, validation, 0.8)
        self.assertEqual([record["id"] for record in kept_train], ["t2", "t3"])
        self.assertEqual([record["id"] for record in kept_validation], ["v0"])

    def test_top_k_one_is_seed_independent(self):
        tokenizer = ByteBPETokenizer()
        model = TinyForgeLM(ModelConfig(
            vocab_size=tokenizer.vocab_size, context_length=8,
            embedding_dim=16, num_heads=4, num_layers=1,
        ))
        first = generate(model, tokenizer, "x", seed=1, max_new_tokens=3, top_k=1)
        second = generate(model, tokenizer, "x", seed=99, max_new_tokens=3, top_k=1)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
