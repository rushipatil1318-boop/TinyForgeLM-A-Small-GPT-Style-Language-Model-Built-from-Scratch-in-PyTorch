"""Train on a tiny teaching corpus, check round trips, and save/reload BPE."""

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from tinyforgelm import ByteBPETokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tokenizer_demo.json")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    corpus_path = Path(config["corpus_path"])
    texts = json.loads(corpus_path.read_text(encoding="utf-8"))
    tokenizer = ByteBPETokenizer.train(
        texts,
        vocab_size=config["vocab_size"],
        min_frequency=config["min_frequency"],
    )
    output_dir = Path(config["output_dir"])
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    reloaded = ByteBPETokenizer.load(tokenizer_path)
    examples = []
    for text in texts + ["नमस्कार 🌍", "Unseen text: café!"]:
        token_ids = tokenizer.encode(text, add_eos=config["add_eos"])
        if reloaded.encode(text, add_eos=config["add_eos"]) != token_ids:
            raise RuntimeError("Tokenizer changed after reloading.")
        decoded = reloaded.decode(token_ids)
        if decoded != text:
            raise RuntimeError("Text did not survive an encode/decode round trip.")
        examples.append({"text": text, "ids": token_ids, "decoded": decoded})
    results = {
        "status": "toy tokenizer demonstration only; no language model trained",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "config": config,
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "vocab_size": tokenizer.vocab_size,
        "learned_merges": len(tokenizer.merges),
        "round_trips_ok": True,
        "reload_ok": True,
        "examples": examples,
    }
    (output_dir / "demo_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Documents: {len(texts)} (handwritten toy data, not TinyStories)")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Learned merges: {len(tokenizer.merges)}")
    print("Round trips: PASS; tokenizer save/reload: PASS")
    print(f"Files saved to: {output_dir}")
    print("No Transformer training or held-out loss has been run.")


if __name__ == "__main__":
    main()
