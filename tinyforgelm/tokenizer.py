"""A small, readable byte-level BPE implementation, with no tokenizer library.

IDs 0..255 are bytes, 256 is EOS, and 257 onward are learned merges.
Training deliberately favors clarity over speed. Use small corpora for now.
"""

import json
from pathlib import Path


def count_pairs(token_ids: list[int]) -> dict[tuple[int, int], int]:
    """Count adjacent pairs, including overlapping occurrences."""
    counts = {}
    for index in range(len(token_ids) - 1):
        pair = (token_ids[index], token_ids[index + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge_pair(
    token_ids: list[int], pair: tuple[int, int], new_id: int
) -> list[int]:
    """Replace a pair from left to right, without overlapping replacements."""
    result = []
    index = 0
    while index < len(token_ids):
        if (
            index + 1 < len(token_ids)
            and (token_ids[index], token_ids[index + 1]) == pair
        ):
            result.append(new_id)
            index += 2
        else:
            result.append(token_ids[index])
            index += 1
    return result


class ByteBPETokenizer:
    EOS_ID = 256
    BASE_VOCAB_SIZE = 257
    FORMAT_VERSION = 1

    def __init__(self, merges: list[tuple[int, int]] | None = None):
        if merges is not None and not isinstance(merges, list):
            raise ValueError("merges must be a list of token-ID pairs or None.")
        self.merges = []
        self.vocab = {number: bytes([number]) for number in range(256)}
        # EOS is a control token, not a byte sequence in the input text.
        self.vocab[self.EOS_ID] = b""
        for supplied_pair in merges if merges is not None else []:
            new_id = len(self.vocab)
            if not isinstance(supplied_pair, (tuple, list)) or len(supplied_pair) != 2:
                raise ValueError("Each merge must contain two existing token IDs.")
            pair = tuple(supplied_pair)
            if any(
                type(token_id) is not int
                or not 0 <= token_id < new_id
                or token_id == self.EOS_ID
                for token_id in pair
            ):
                raise ValueError("Merge references an invalid, future, or EOS token.")
            if pair in self.merges:
                raise ValueError("A merge pair cannot be repeated.")
            self.merges.append(pair)
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(
        cls, texts: list[str], vocab_size: int = 512, min_frequency: int = 2
    ) -> "ByteBPETokenizer":
        """Learn merges on training texts only; keep document boundaries."""
        if type(vocab_size) is not int or vocab_size < cls.BASE_VOCAB_SIZE:
            raise ValueError("vocab_size must be an integer of at least 257.")
        if type(min_frequency) is not int or min_frequency < 1:
            raise ValueError("min_frequency must be a positive integer.")
        if not isinstance(texts, list) or any(not isinstance(t, str) for t in texts):
            raise ValueError("texts must be a list of strings.")
        documents = [list(text.encode("utf-8")) for text in texts]
        if not any(documents):
            raise ValueError("Provide at least one non-empty training text.")
        learned_merges = []
        while cls.BASE_VOCAB_SIZE + len(learned_merges) < vocab_size:
            counts = {}
            for document in documents:
                for pair, frequency in count_pairs(document).items():
                    counts[pair] = counts.get(pair, 0) + frequency
            if not counts:
                break
            # Most frequent pair wins; ties use token IDs, not dictionary order.
            best_pair = min(counts, key=lambda pair: (-counts[pair], pair))
            if counts[best_pair] < min_frequency:
                break
            new_id = cls.BASE_VOCAB_SIZE + len(learned_merges)
            documents = [merge_pair(doc, best_pair, new_id) for doc in documents]
            learned_merges.append(best_pair)
        return cls(learned_merges)

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise ValueError("text must be a string.")
        if type(add_eos) is not bool:
            raise ValueError("add_eos must be True or False.")
        token_ids = list(text.encode("utf-8"))
        # Apply the learned merge rules in their original rank order.
        for rank, pair in enumerate(self.merges):
            token_ids = merge_pair(token_ids, pair, self.BASE_VOCAB_SIZE + rank)
        if add_eos:
            token_ids.append(self.EOS_ID)
        return token_ids

    def decode(self, token_ids: list[int], errors: str = "strict") -> str:
        chunks = []
        for token_id in token_ids:
            if type(token_id) is not int or token_id not in self.vocab:
                raise ValueError(f"Unknown token ID: {token_id!r}")
            if token_id != self.EOS_ID:
                chunks.append(self.vocab[token_id])
        # Decode after joining: an individual byte token can split a UTF-8 character.
        # Future generation may use errors='replace' for invalid sampled byte runs.
        return b"".join(chunks).decode("utf-8", errors=errors)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "encoding": "utf-8",
            "eos_id": self.EOS_ID,
            "merges": [list(pair) for pair in self.merges],
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or type(payload.get("format_version")) is not int
            or payload["format_version"] != cls.FORMAT_VERSION
            or payload.get("encoding") != "utf-8"
            or type(payload.get("eos_id")) is not int
            or payload["eos_id"] != cls.EOS_ID
            or not isinstance(payload.get("merges"), list)
        ):
            raise ValueError("Unsupported or malformed tokenizer format.")
        return cls(payload["merges"])
