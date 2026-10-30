"""TinyStories CPU training, validation, checkpointing and explicit resuming."""

import argparse
import json
import math
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch

from scripts.prepare_debug_data import prepare_data, write_json
from tinyforgelm import ByteBPETokenizer
from tinyforgelm.model import ModelConfig, TinyForgeLM, next_token_loss


def make_optimizer(model, config):
    return torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )


def make_batch(tokens, batch_size, context_length, generator):
    if len(tokens) <= context_length:
        raise ValueError("The token stream is too short for this context length.")
    starts = torch.randint(len(tokens) - context_length, (batch_size,), generator=generator)
    sequences = torch.stack([tokens[int(start):int(start) + context_length + 1]
                             for start in starts])
    return sequences[:, :-1], sequences[:, 1:]


def update_once(model, optimizer, tokens, generator, config):
    model.train()
    inputs, targets = make_batch(
        tokens, config["batch_size"], config["context_length"], generator
    )
    optimizer.zero_grad(set_to_none=True)
    loss = next_token_loss(model(inputs), targets)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss.")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
    optimizer.step()
    return loss.item(), targets.numel()


@torch.no_grad()
def evaluate(model, tokens, context_length):
    was_training = model.training
    model.eval()
    nll_sum, target_count = 0.0, 0
    for start in range(0, len(tokens) - 1, context_length):
        sequence = tokens[start:start + context_length + 1].unsqueeze(0)
        inputs, targets = sequence[:, :-1], sequence[:, 1:]
        loss = next_token_loss(model(inputs), targets)
        nll_sum += loss.item() * targets.numel()
        target_count += targets.numel()
    model.train(was_training)
    if target_count == 0:
        raise ValueError("No validation targets.")
    mean_loss = nll_sum / target_count
    if not math.isfinite(mean_loss):
        raise ValueError("Non-finite validation loss.")
    return {"loss": mean_loss, "perplexity": math.exp(mean_loss) if mean_loss < 700 else None,
            "target_count": target_count}


def save_checkpoint(path, model, optimizer, generator, config, fingerprints,
                    update, consumed_tokens, training_seconds, initial_validation):
    payload = {
        "model_config": asdict(model.config), "run_config": config,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(), "sampler_rng": generator.get_state(),
        "fingerprints": fingerprints, "update": update,
        "consumed_target_tokens": consumed_tokens, "training_seconds": training_seconds,
        "initial_validation": initial_validation,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_checkpoint(path, config, fingerprints):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["run_config"] != config or payload["fingerprints"] != fingerprints:
        raise ValueError("Checkpoint config or data/tokenizer fingerprints differ.")
    model = TinyForgeLM(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model"])
    optimizer = make_optimizer(model, config)
    optimizer.load_state_dict(payload["optimizer"])
    generator = torch.Generator()
    generator.set_state(payload["sampler_rng"])
    # Restore after construction, which itself consumes random numbers.
    torch.set_rng_state(payload["torch_rng"])
    return model, optimizer, generator, payload


@torch.no_grad()
def generate(model, tokenizer, prompt, seed, max_new_tokens=40, temperature=0.8, top_k=20):
    if temperature <= 0 or top_k < 1:
        raise ValueError("Use positive temperature and top_k.")
    model.eval()
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("Provide a non-empty generation prompt.")
    generator = torch.Generator().manual_seed(seed)
    for _ in range(max_new_tokens):
        context = torch.tensor([ids[-model.config.context_length:]], dtype=torch.long)
        logits = model(context)[:, -1, :] / temperature
        values, indices = torch.topk(logits, min(top_k, logits.shape[-1]))
        selected = torch.full_like(logits, float("-inf"))
        selected.scatter_(1, indices, values)
        probabilities = torch.softmax(selected, dim=-1)
        token_id = int(torch.multinomial(probabilities, 1, generator=generator).item())
        ids.append(token_id)
        if token_id == tokenizer.EOS_ID:
            break
    return tokenizer.decode(ids, errors="replace")


def peak_worker_rss_mib():
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 ** 2 if platform.system() == "Darwin" else 1024)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_debug.json")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config["seed"])
    directory, manifest = prepare_data(config)
    fingerprints = manifest["files_sha256"]
    train_tokens = torch.tensor(json.loads((directory / "train_tokens.json").read_text()),
                                dtype=torch.long)
    val_tokens = torch.tensor(json.loads((directory / "validation_tokens.json").read_text()),
                              dtype=torch.long)
    output = Path(config["output_dir"])
    checkpoint = output / "checkpoint.pt"
    per_update = config["batch_size"] * config["context_length"]
    budget = config["training_target_tokens"]
    if budget <= 0 or budget % per_update:
        raise ValueError("The target-token budget must be a positive multiple of batch*context.")
    total_updates = budget // per_update
    stop_after = min(args.stop_after or total_updates, total_updates)
    if args.resume:
        model, optimizer, generator, state = restore_checkpoint(checkpoint, config, fingerprints)
        completed, consumed = state["update"], state["consumed_target_tokens"]
        training_seconds = state["training_seconds"]
        initial_validation = state["initial_validation"]
        print(f"RESUMED at update {completed}; targets={consumed}.", flush=True)
    else:
        if checkpoint.exists():
            raise FileExistsError("Checkpoint exists. Use --resume or a new output_dir.")
        model = TinyForgeLM(ModelConfig(
            vocab_size=manifest["actual_vocab_size"], context_length=config["context_length"],
            embedding_dim=config["embedding_dim"], num_heads=config["num_heads"],
            num_layers=config["num_layers"], dropout=config["dropout"],
        ))
        optimizer = make_optimizer(model, config)
        generator = torch.Generator().manual_seed(config["seed"] + 1)
        completed, consumed, training_seconds = 0, 0, 0.0
        initial_validation = evaluate(model, val_tokens, config["context_length"])
        write_json(output / "run_config.json", config)
        print("Parameters:", sum(p.numel() for p in model.parameters()), flush=True)
        print(f"Initial held-out loss={initial_validation['loss']:.4f}", flush=True)

    if consumed != completed * per_update or completed > total_updates:
        raise ValueError("Checkpoint target-token accounting is inconsistent.")
    log_path = output / "training_log.jsonl"
    latest_validation = evaluate(model, val_tokens, config["context_length"])
    for update in range(completed + 1, stop_after + 1):
        start = time.perf_counter()
        train_loss, targets = update_once(model, optimizer, train_tokens, generator, config)
        training_seconds += time.perf_counter() - start
        consumed += targets
        completed = update
        if update % config["eval_every_updates"] == 0 or update == stop_after:
            latest_validation = evaluate(model, val_tokens, config["context_length"])
            record = {"update": update, "consumed_target_tokens": consumed,
                      "training_batch_loss": train_loss, "validation": latest_validation,
                      "training_step_seconds_total": training_seconds}
            with log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, allow_nan=False) + "\n")
            save_checkpoint(checkpoint, model, optimizer, generator, config, fingerprints,
                            completed, consumed, training_seconds, initial_validation)
            print(f"update={update}/{total_updates} targets={consumed} "
                  f"train={train_loss:.4f} val={latest_validation['loss']:.4f}", flush=True)

    # Always save at the requested stopping point.
    save_checkpoint(checkpoint, model, optimizer, generator, config, fingerprints,
                    completed, consumed, training_seconds, initial_validation)
    model.eval()
    probe = val_tokens[:config["context_length"]].unsqueeze(0)
    with torch.no_grad():
        expected = model(probe)
    restored, _, restored_generator, _ = restore_checkpoint(checkpoint, config, fingerprints)
    restored.eval()
    with torch.no_grad():
        assert torch.allclose(expected, restored(probe), atol=1e-7)
    assert torch.equal(generator.get_state(), restored_generator.get_state())
    print("Checkpoint reload logits and sampler state: PASS", flush=True)

    summary = {
        "status": "completed debug budget" if consumed == budget else "paused debug run",
        "seed": config["seed"], "updates": completed, "consumed_target_tokens": consumed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "initial_validation": initial_validation, "final_validation": latest_validation,
        "training_step_seconds": training_seconds,
        "training_target_tokens_per_second": consumed / training_seconds if training_seconds else None,
        "training_worker_peak_rss_mib": peak_worker_rss_mib(),
        "memory_scope": "peak RSS of this worker; unavailable via resource on Windows",
        "checkpoint_reload": "passed", "torch_version": str(torch.__version__),
        "python_version": platform.python_version(), "os": platform.system(),
        "limitations": "one seed; prefix debug subset; no A/B/C or size ablation; no coherence claim",
    }
    if consumed == budget:
        tokenizer = ByteBPETokenizer.load(directory / "tokenizer.json")
        summary["generation"] = {
            "prompt": "Once upon a time", "temperature": 0.8, "top_k": 20,
            "seed": config["seed"] + 100,
            "text": generate(restored, tokenizer, "Once upon a time", config["seed"] + 100),
        }
        perplexity = latest_validation["perplexity"]
        perplexity_text = f"{perplexity:.4f}" if perplexity is not None else "overflow"
        print(f"Final held-out loss={latest_validation['loss']:.4f}; "
              f"perplexity={perplexity_text}", flush=True)
        print("Generated debug sample:", json.dumps(summary["generation"]["text"]), flush=True)
    write_json(output / f"summary_{completed}.json", summary)


if __name__ == "__main__":
    main()
