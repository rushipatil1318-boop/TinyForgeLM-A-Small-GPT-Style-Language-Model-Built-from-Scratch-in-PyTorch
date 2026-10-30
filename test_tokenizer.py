import json
import random
import tempfile
import unittest
from pathlib import Path

from tinyforgelm import ByteBPETokenizer
from tinyforgelm.tokenizer import count_pairs, merge_pair


class TokenizerTests(unittest.TestCase):
    def test_pair_count_includes_overlaps(self):
        self.assertEqual(count_pairs([7, 7, 7, 7]), {(7, 7): 3})
        self.assertEqual(count_pairs([1, 2, 1, 2]), {(1, 2): 2, (2, 1): 1})

    def test_pair_count_short_inputs(self):
        self.assertEqual(count_pairs([]), {})
        self.assertEqual(count_pairs([8]), {})

    def test_merge_does_not_overlap_or_mutate_input(self):
        original = [97, 97, 97]
        self.assertEqual(merge_pair(original, (97, 97), 257), [257, 97])
        self.assertEqual(original, [97, 97, 97])
        self.assertEqual(merge_pair([], (97, 97), 257), [])

    def test_first_merge_and_tie_rule(self):
        tokenizer = ByteBPETokenizer.train(["banana"], vocab_size=258)
        self.assertEqual(tokenizer.merges, [(97, 110)])
        self.assertEqual(tokenizer.encode("banana"), [98, 257, 257, 97])
        self.assertEqual(tokenizer.decode([98, 257, 257, 97]), "banana")

    def test_multiple_merge_ranks_have_expected_encoding(self):
        tokenizer = ByteBPETokenizer([(97, 98), (257, 97)])
        self.assertEqual(tokenizer.encode("aba"), [258])
        # Ranked pair merging is different from greedy longest-token matching.
        self.assertEqual(tokenizer.encode("ababa"), [257, 258])
        self.assertEqual(tokenizer.decode([257, 258]), "ababa")

    def test_utf8_bytes_are_decoded_together(self):
        tokenizer = ByteBPETokenizer()
        self.assertEqual(tokenizer.decode([195, 169]), "é")
        with self.assertRaises(UnicodeDecodeError):
            tokenizer.decode([195])
        self.assertEqual(tokenizer.decode([195], errors="replace"), "\ufffd")

    def test_merge_container_validation(self):
        for merges in ["not a merge list", 12, {"pair": [97, 98]}, ((97, 98),)]:
            with self.subTest(merges=merges):
                with self.assertRaises(ValueError):
                    ByteBPETokenizer(merges)

    def test_encode_argument_validation(self):
        tokenizer = ByteBPETokenizer()
        for text in [None, 42, b"cat"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    tokenizer.encode(text)
        for add_eos in ["false", 1, None]:
            with self.subTest(add_eos=add_eos):
                with self.assertRaises(ValueError):
                    tokenizer.encode("cat", add_eos=add_eos)

    def test_untrained_byte_fallback(self):
        tokenizer = ByteBPETokenizer()
        self.assertEqual(tokenizer.encode("cat"), [99, 97, 116])
        self.assertEqual(tokenizer.vocab_size, 257)

    def test_multilingual_and_empty_round_trips(self):
        tokenizer = ByteBPETokenizer.train(["banana banana", "cat cat"], 270)
        for text in ["", "नमस्कार 🌍", "café", "e\u0301", "x\r\ny", "<eos>"]:
            with self.subTest(text=text):
                self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_seeded_varied_round_trips(self):
        rng = random.Random(42)
        tokenizer = ByteBPETokenizer.train(["banana banana", "cat cat"], 270)
        alphabet = "ab XY\n\tअé🌍"
        for _ in range(40):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(40)))
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_eos_is_explicit_and_separate_from_text(self):
        tokenizer = ByteBPETokenizer()
        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.encode("", add_eos=True), [256])
        self.assertEqual(tokenizer.decode(tokenizer.encode("cat", True)), "cat")
        self.assertNotIn(256, tokenizer.encode("<eos>"))

    def test_document_boundaries_do_not_create_pairs(self):
        tokenizer = ByteBPETokenizer.train(["a", "b"], 260, min_frequency=1)
        self.assertEqual(tokenizer.merges, [])

    def test_training_can_stop_before_requested_vocabulary_size(self):
        tokenizer = ByteBPETokenizer.train(["ab"], 300, min_frequency=2)
        self.assertEqual(tokenizer.vocab_size, 257)

    def test_repeated_text_can_use_fewer_ids(self):
        text = "banana banana"
        tokenizer = ByteBPETokenizer.train([text], 270)
        self.assertLess(len(tokenizer.encode(text)), len(text.encode("utf-8")))
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_deterministic_training_and_reload(self):
        texts = ["banana banana", "a cat and a cat"]
        first = ByteBPETokenizer.train(texts, 280)
        second = ByteBPETokenizer.train(texts, 280)
        self.assertEqual(first.merges, second.merges)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "subdir" / "tokenizer.json"
            first.save(path)
            restored = ByteBPETokenizer.load(path)
            probe = "banana, cat, नमस्कार 🌍"
            self.assertEqual(restored.encode(probe, True), first.encode(probe, True))
            self.assertEqual(restored.decode(restored.encode(probe, True)), probe)
            other_path = Path(directory) / "other.json"
            second.save(other_path)
            self.assertEqual(path.read_bytes(), other_path.read_bytes())

    def test_invalid_training_arguments(self):
        for texts, size, frequency in [([], 270, 2), ([""], 270, 2), (["a"], 256, 2),
                                       (["a"], 270, 0), (["a"], True, 2),
                                       ([123], 270, 2), ("abc", 270, 2)]:
            with self.subTest(texts=texts, size=size, frequency=frequency):
                with self.assertRaises(ValueError):
                    ByteBPETokenizer.train(texts, size, frequency)

    def test_invalid_ids_and_merge_references(self):
        for merges in [[(0, 257)], [(256, 0)], [(True, 0)], [(1,)], [(1, 2), (1, 2)]]:
            with self.subTest(merges=merges):
                with self.assertRaises(ValueError):
                    ByteBPETokenizer(merges)
        for ids in [[999], [-1], [True], [1.5]]:
            with self.subTest(ids=ids):
                with self.assertRaises(ValueError):
                    ByteBPETokenizer().decode(ids)

    def test_bad_saved_format_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for payload in [[], {}, {"format_version": 2, "encoding": "utf-8",
                                    "eos_id": 256, "merges": []}]:
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    ByteBPETokenizer.load(path)


if __name__ == "__main__":
    unittest.main()
