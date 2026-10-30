"""Prepare a bounded, pinned TinyStories subset using the standard library.

The first N records are a deterministic debug sample, not a representative
sample of the full dataset. Within-training duplicates are retained. Exact
and word-5-gram near-duplicate clusters cannot cross the selected splits.
"""

import codecs
import hashlib
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

from tinyforgelm import ByteBPETokenizer


DATA_KEYS = (
    "repo_id", "revision", "train_file", "validation_file",
    "train_documents", "validation_documents", "near_duplicate_threshold",
    "tokenizer_vocab_size", "tokenizer_max_bytes",
)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_bytes(text.encode("utf-8"))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def word_shingles(text, size=5):
    words = re.findall(r"\w+", normalized_text(text))
    if not words:
        return set()
    if len(words) < size:
        return {tuple(words)}
    return {tuple(words[index:index + size]) for index in range(len(words) - size + 1)}


def leakage_safe_split(train, validation, threshold):
    """Cluster all selected records, purge train/eval overlap, deduplicate eval."""
    records = train + validation
    parents = list(range(len(records)))
    normalized = [normalized_text(record["text"]) for record in records]
    shingles = [word_shingles(record["text"]) for record in records]

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left in range(len(records)):
        for right in range(left):
            duplicate = normalized[left] == normalized[right]
            if not duplicate and shingles[left] and shingles[right]:
                shared = len(shingles[left] & shingles[right])
                union = len(shingles[left]) + len(shingles[right]) - shared
                duplicate = shared / union >= threshold
            if duplicate:
                first, second = find(left), find(right)
                parents[max(first, second)] = min(first, second)

    clusters = [find(index) for index in range(len(records))]
    eval_clusters = set(clusters[len(train):])
    kept_train = [record for index, record in enumerate(train)
                  if clusters[index] not in eval_clusters]
    kept_validation = []
    seen = set()
    for index, record in enumerate(validation, start=len(train)):
        if clusters[index] not in seen:
            kept_validation.append(record)
            seen.add(clusters[index])
    if not kept_train or not kept_validation:
        raise ValueError("No usable data remains after cross-split leakage removal.")
    train_hashes = {normalized_text(record["text"]) for record in kept_train}
    val_hashes = {normalized_text(record["text"]) for record in kept_validation}
    assert train_hashes.isdisjoint(val_hashes)
    return kept_train, kept_validation


def fetch_stories(config, split, count):
    name = config["train_file"] if split == "train" else config["validation_file"]
    quoted = urllib.parse.quote(name, safe="/")
    url = (f"https://huggingface.co/datasets/{config['repo_id']}/resolve/"
           f"{config['revision']}/{quoted}")
    request = urllib.request.Request(url, headers={
        "User-Agent": "TinyForgeLM-learning/0.1", "Accept-Encoding": "identity"
    })
    records, buffer, total_bytes, ordinal = [], "", 0, 0
    decoder = codecs.getincrementaldecoder("utf-8")()
    marker = "<|endoftext|>"
    byte_limit = 4 * 1024 * 1024
    print(f"Reading {count} {split} stories from pinned TinyStories...", flush=True)
    with urllib.request.urlopen(request, timeout=45) as response:
        while len(records) < count:
            remaining = byte_limit - total_bytes
            if remaining <= 0:
                raise ValueError("Debug download byte limit reached before enough stories.")
            chunk = response.read(min(65536, remaining))
            if not chunk:
                raise ValueError("Source ended before enough complete stories were read.")
            total_bytes += len(chunk)
            buffer += decoder.decode(chunk)
            while marker in buffer and len(records) < count:
                text, buffer = buffer.split(marker, 1)
                text = text.strip()
                if text:
                    records.append({"id": f"{split}:{ordinal}", "text": text})
                ordinal += 1
    return records, total_bytes


def bounded_tokenizer_corpus(records, byte_budget):
    texts, remaining = [], byte_budget
    for record in records:
        raw = record["text"].encode("utf-8")[:remaining]
        text = raw.decode("utf-8", errors="ignore")
        if text:
            texts.append(text)
        remaining -= len(raw)
        if remaining <= 0:
            break
    return texts


def prepare_data(config):
    directory = Path(config["output_dir"]) / "data"
    manifest_path = directory / "manifest.json"
    requested = {name: config[name] for name in DATA_KEYS}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["data_config"] != requested:
            raise ValueError("Cached data config differs; choose a new output_dir.")
        for name, digest in manifest["files_sha256"].items():
            if file_hash(directory / name) != digest:
                raise ValueError(f"Cached data changed: {name}")
        print("Using verified cached data and frozen tokenizer.", flush=True)
        return directory, manifest

    start = time.perf_counter()
    train, train_bytes = fetch_stories(config, "train", config["train_documents"])
    validation, val_bytes = fetch_stories(
        config, "validation", config["validation_documents"]
    )
    train, validation = leakage_safe_split(
        train, validation, config["near_duplicate_threshold"]
    )
    print("Fitting our BPE on a bounded TRAIN-ONLY sample...", flush=True)
    tokenizer_texts = bounded_tokenizer_corpus(train, config["tokenizer_max_bytes"])
    tokenizer = ByteBPETokenizer.train(
        tokenizer_texts, vocab_size=config["tokenizer_vocab_size"]
    )
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save(directory / "tokenizer.json")
    # Normalize JSON bytes for stable hashes across Windows and Linux.
    payload = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
    write_json(directory / "tokenizer.json", payload)

    token_streams = {}
    for split, records in [("train", train), ("validation", validation)]:
        token_streams[split] = [token_id for record in records
                               for token_id in tokenizer.encode(record["text"], add_eos=True)]
        write_json(directory / f"{split}_tokens.json", token_streams[split])

    def record_metadata(record):
        return {
            "id": record["id"],
            "text_sha256": hashlib.sha256(record["text"].encode("utf-8")).hexdigest(),
            "normalized_sha256": hashlib.sha256(
                normalized_text(record["text"]).encode("utf-8")
            ).hexdigest(),
        }

    manifest = {
        "data_config": requested,
        "dataset_license": "cdla-sharing-1.0",
        "sampling": "first N complete stories in each official split; debug only",
        "leakage_policy": "NFKC/casefold/whitespace exact matching plus word-5-gram "
                          "Jaccard connected components; purge train clusters touching validation",
        "near_duplicate_limit": "a documented heuristic; not a semantic-duplicate guarantee",
        "packing": "stories concatenated with EOS; contexts may cross story boundaries",
        "train_documents": len(train),
        "validation_documents": len(validation),
        "train_tokens": len(token_streams["train"]),
        "validation_tokens": len(token_streams["validation"]),
        "actual_vocab_size": tokenizer.vocab_size,
        "tokenizer_fit_bytes": sum(len(text.encode("utf-8")) for text in tokenizer_texts),
        "response_bytes_read": {"train": train_bytes, "validation": val_bytes},
        "preparation_seconds": time.perf_counter() - start,
        "train_records": [record_metadata(record) for record in train],
        "validation_records": [record_metadata(record) for record in validation],
        "files_sha256": {name: file_hash(directory / name) for name in (
            "tokenizer.json", "train_tokens.json", "validation_tokens.json"
        )},
    }
    write_json(manifest_path, manifest)
    print(f"Prepared {len(train)} train / {len(validation)} validation stories; "
          f"vocabulary={tokenizer.vocab_size}.", flush=True)
    return directory, manifest
