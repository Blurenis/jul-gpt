"""Shared fixed-budget training, validation, checkpointing and inference loading."""

import json
import math
import os
import platform
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml
from filelock import FileLock

from .model import GPT, GPTConfig, summed_nll
from .tokenization import Tokenizer, file_hash
from .windows import LineContinuationIndex, SongIndex, fixed_probe, padded_batch, score_songs, training_batches


@dataclass(frozen=True)
class TrainConfig:
    steps: int
    batch_size: int
    learning_rate: float
    accumulate: int = 1
    warmup: int = 0
    schedule: str = "cosine"
    weight_decay: float = 0.1
    clip: float = 1.0
    eval_every: int = 50
    validation_songs: int = 16
    patience: int = 0
    amp: bool = True
    cpu_threads: int = 4
    prefix_probability: float = 0.0
    prefix_seed: int = 55321
    objective: str = "uniform"

    def __post_init__(self):
        counts = (self.steps, self.batch_size, self.accumulate, self.eval_every,
                  self.validation_songs, self.cpu_threads)
        if min(counts) < 1 or not 0 <= self.warmup < self.steps or self.patience < 0:
            raise ValueError("Check positive budgets, validation interval, warmup and patience.")
        if self.learning_rate <= 0 or self.clip <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimizer configuration.")
        if not 0 <= self.prefix_probability <= 1 or type(self.prefix_seed) is not int:
            raise ValueError("Check prefix probability in [0, 1] and integer seed.")
        if self.objective not in {"uniform", "line_continuation", "line_stop"}:
            raise ValueError("Unknown training objective.")
        if self.objective != "uniform" and self.prefix_probability:
            raise ValueError("Line prompts and forced song beginnings are separate modes.")
        if self.schedule not in {"cosine", "constant"}:
            raise ValueError("Schedule must be cosine or constant.")

    def lr(self, step: int) -> float:
        """One-based step. Warm up linearly, then optionally decay to 10% peak."""
        if step <= self.warmup:
            return self.learning_rate * step / self.warmup
        if self.schedule == "constant":
            return self.learning_rate
        progress = (step - self.warmup - 1) / max(1, self.steps - self.warmup - 1)
        return self.learning_rate * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def training_config(path: Path, stage: str, vocabulary: int):
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    phase = "pretrain" if stage in {"pretrain", "matched"} else "artist"
    training = {**settings["training"], **settings["phases"][phase]}
    return GPTConfig(vocab_size=vocabulary, **settings["model"]), TrainConfig(**training)


def load_model(path, tokenizer_path, device="cpu"):
    """Load a trusted local checkpoint and verify the exact tokenizer file."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = dict(state["metadata"])
    if meta["tokenizer_sha256"] != file_hash(Path(tokenizer_path)):
        raise ValueError("Tokenizer differs from checkpoint.")
    model = GPT(GPTConfig(**meta["model_config"]))
    model.load_state_dict(state["model"])
    meta["checkpoint_cost"] = path_cost(meta, state["progress"])
    return model.to(device).eval(), meta


def path_cost(metadata, progress):
    """Cost through this checkpoint, including any initialization checkpoint's path."""
    h = metadata["train_config"]
    targets = progress["step"] * metadata["model_config"]["context_length"] * h["batch_size"] * h["accumulate"]
    cost = {"supervised_tokens": targets, **{k: progress[k] for k in
            ("dense_positions", "update_seconds", "elapsed_seconds")}}
    return {k: v + metadata["parent_cost"][k] for k, v in cost.items()}


def initialize_runtime(seed: int, device: torch.device, threads: int):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(threads)
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def atomic_json(path: Path, value, *, lines=False):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if lines:
        body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in value)
    else:
        body = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(path)


def atomic_checkpoint(path: Path, state: dict):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def validation(model, tokenizer, songs, batch_size) -> dict:
    scores = score_songs(model, tokenizer, songs, batch_size)
    tokens = sum(row["tokens"] for row in scores)
    nll = sum(row["nll"] for row in scores)
    loss = nll / tokens
    return dict(songs=len(scores), tokens=tokens, nll=nll, loss=loss, perplexity=math.exp(loss))


def new_optimizer(model, config):
    # AdamW decays matrix parameters only; a tied embedding is counted once.
    params = list(model.parameters())
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": config.weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.learning_rate, betas=(0.9, 0.95))


def attempt_update(model, optimizer, scaler, rng, index, config, device, dtype, step):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"] = config.lr(step)
    context = model.config.context_length
    budget = context * config.batch_size * config.accumulate
    update_nll = torch.zeros((), device=device)
    dense_positions = 0
    for examples in training_batches(index, rng, context, config.batch_size, config.accumulate):
        ids, labels = padded_batch(examples, index.tokenizer.pad_id, device)
        dense_positions += ids.numel()
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            loss_sum = summed_nll(model(ids), labels)
        scaler.scale(loss_sum / budget).backward()
        update_nll += loss_sum.detach()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip, error_if_nonfinite=not scaler.is_enabled())
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    skipped = scaler.get_scale() < old_scale
    return float(update_nll.item()), dense_positions, skipped


def train_update(model, optimizer, scaler, rng, index, config, device, dtype, step):
    # A reduced FP16 scale means GradScaler skipped the update. Replay its actual
    # windows and dropout masks, and account for the additional forward/backward work.
    if scaler.is_enabled():
        sampler_state, cpu_state = rng.getstate(), torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(device)
        prefix_state = index.prefix_rng.getstate() if index.prefix_rng is not None else None
    dense_total = 0
    for _ in range(16):
        nll, dense, skipped = attempt_update(model, optimizer, scaler, rng, index, config, device, dtype, step)
        dense_total += dense
        if not skipped:
            return nll, dense_total
        rng.setstate(sampler_state)
        if index.prefix_rng is not None:
            index.prefix_rng.setstate(prefix_state)
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state(cuda_state, device)
    raise FloatingPointError("FP16 gradient overflow persisted after reducing the scale.")


def train(**settings) -> dict:
    """Train one stage, granting at most one process access to an output directory."""
    out = Path(settings["out"])
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / ".train.lock", timeout=0):
        return _train(**settings)


def _train(*, stage: str, data, tokenizer_path, config_path, out, seed: int,
          device_name: str = "auto", init=None, resume: bool = False,
          train_fraction: float = 1.0, subset_seed: int = 42):
    """Train one stage. Resume restores the last complete validation-boundary snapshot."""
    if stage not in {"artist", "matched", "pretrain", "finetune"}:
        raise ValueError("Unknown training stage.")
    if (init is not None) != (stage == "finetune"):
        raise ValueError("Supply a parent checkpoint for the finetune stage only.")
    if not 0 < train_fraction <= 1:
        raise ValueError("The training fraction must be in (0, 1].")
    data, out, tokenizer_path = Path(data), Path(out), Path(tokenizer_path)
    if resume != (out / "last.pt").is_file():
        raise ValueError("Use --resume only with an existing run, or choose a fresh output directory.")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.load(tokenizer_path)
    fit = tokenizer.metadata
    fit_split = fit.get("fit_split")
    if fit_split not in {"target_train", "broad_train"}:
        raise ValueError("Tokenizer requires training-split provenance.")
    if (fit.get("dataset_fingerprint") != manifest["fingerprint"] or
            fit.get("source_sha256") != manifest["splits"][fit_split]["sha256"]):
        raise ValueError("Tokenizer provenance differs from the prepared dataset.")
    architecture, config = training_config(Path(config_path), stage, tokenizer.vocab_size)
    if config.objective != "uniform":
        if stage not in {"artist", "finetune"} or (data / "target_test.jsonl").exists():
            raise ValueError("Line continuation requires artist train/validation only, with no test present.")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    initialize_runtime(seed, device, config.cpu_threads)
    amp_enabled = config.amp and device.type == "cuda"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if amp_enabled else None
    split = "broad" if stage == "pretrain" else "target"
    train_split, val_split = split + "_train", split + "_val"
    phase_seed = seed if stage in {"pretrain", "matched"} else seed + 1_000_003
    rng = random.Random(phase_seed)
    model = GPT(architecture)
    initial_sha = None
    lineage = []
    parent_cost = dict(supervised_tokens=0, dense_positions=0, elapsed_seconds=0.0, update_seconds=0.0)
    if init is not None:
        parent_model, parent = load_model(init, tokenizer_path)
        if (parent["stage"] not in {"pretrain", "matched"} or parent["seed"] != seed or
                parent["dataset_fingerprint"] != manifest["fingerprint"] or
                parent["model_config"] != asdict(architecture)):
            raise ValueError("Parent stage, dataset, architecture or paired seed differs.")
        model = parent_model
        initial_sha = file_hash(Path(init))
        lineage = parent["lineage"] + [parent["stage"]]
        parent_cost = parent["checkpoint_cost"]
    model.to(device)
    # Align dropout streams across arms irrespective of construction/loading calls.
    torch.manual_seed(phase_seed)
    optimizer = new_optimizer(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    recorded_config = asdict(config)
    if config.objective == "uniform":
        recorded_config.pop("objective")  # preserve old uniform checkpoint compatibility
    if not config.prefix_probability:
        # Keep resume compatible with existing uniform checkpoints.
        for key in ("prefix_probability", "prefix_seed"):
            recorded_config.pop(key)
    metadata = dict(
        stage=stage, seed=seed, lineage=lineage, parent_sha256=initial_sha,
        parent_cost=parent_cost, sampler_seed=phase_seed, dropout_seed=phase_seed,
        dataset_fingerprint=manifest["fingerprint"], tokenizer_sha256=file_hash(tokenizer_path),
        tokenizer_kind=tokenizer.kind, tokenizer_fit_split=fit_split,
        model_config=asdict(architecture), train_config=recorded_config,
        train_split=train_split, validation_split=val_split, train_fraction=train_fraction,
        subset_seed=subset_seed, device=str(device), amp_dtype=str(dtype),
        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        torch_version=str(torch.__version__), python_version=platform.python_version(),
        parameter_count=model.parameter_count,
    )
    val_songs = fixed_probe(data / f"{val_split}.jsonl", config.validation_songs,
                            manifest["splits"][val_split]["sha256"])
    index_args = (data / f"{train_split}.jsonl", tokenizer, train_fraction,
                  subset_seed, manifest["splits"][train_split]["sha256"])
    if config.objective != "uniform":
        index = LineContinuationIndex(*index_args, stop_at_line=config.objective == "line_stop")
        metadata["training_songs"] = len(index.line_songs)
    else:
        index = SongIndex(*index_args, prefix_probability=config.prefix_probability, prefix_seed=config.prefix_seed)
        metadata["training_songs"] = len(index.offsets)
    state = dict(step=0, best_step=0, history=[], dense_positions=0, elapsed_seconds=0.0,
                 update_seconds=0.0, bad_intervals=0, peak_cuda_allocated_bytes=0)
    try:
        if resume:
            checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
            if checkpoint["metadata"] != metadata:
                raise ValueError("Resume requires identical experiment configuration and provenance.")
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint["scaler"])
            rng.setstate(checkpoint["sampler_rng"])
            if index.prefix_rng is not None:
                index.prefix_rng.setstate(checkpoint["prefix_rng"])
            torch.set_rng_state(checkpoint["torch_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
            state = checkpoint["progress"]
            del checkpoint
        run_updates(model, optimizer, scaler, rng, index, config, device, dtype, state,
                    metadata, val_songs, out)
        # A broad-domain validation probe estimates forgetting on exactly the pre-training probe.
        foreign = None
        if stage == "finetune" and lineage[-1] == "pretrain":
            broad_val = fixed_probe(data / "broad_val.jsonl", config.validation_songs,
                                    manifest["splits"]["broad_val"]["sha256"])
            foreign = validation(model, tokenizer, broad_val, config.batch_size)
        metrics = {**metadata, **{k: v for k, v in state.items() if k != "history"},
                   "supervised_tokens": state["step"] * architecture.context_length * config.batch_size * config.accumulate,
                   "training_path_cost": path_cost(metadata, state),
                   "final_validation": state["history"][-1], "broad_validation_after_transfer": foreign}
        atomic_json(out / "metrics.json", metrics)
        atomic_json(out / "history.jsonl", state["history"], lines=True)
        return metrics
    finally:
        index.close()


def run_updates(model, optimizer, scaler, rng, index, config, device, dtype, state,
                metadata, probe, out):
    start = time.perf_counter()
    previous_elapsed = state["elapsed_seconds"]
    budget = model.config.context_length * config.batch_size * config.accumulate
    interval_nll = interval_tokens = 0
    for step in range(state["step"] + 1, config.steps + 1):
        if config.patience and state["bad_intervals"] >= config.patience:
            break
        before_update = time.perf_counter()
        nll, dense = train_update(model, optimizer, scaler, rng, index, config, device, dtype, step)
        # train_update reads a device scalar, synchronizing completed CUDA kernels.
        state["update_seconds"] += time.perf_counter() - before_update
        state["dense_positions"] += dense
        interval_nll += nll
        interval_tokens += budget
        if step % config.eval_every and step != config.steps:
            continue
        val = validation(model, index.tokenizer, probe, config.batch_size)
        improved = not state["history"] or val["loss"] < min(row["val_loss"] for row in state["history"])
        state["bad_intervals"] = 0 if improved else state["bad_intervals"] + 1
        if improved:
            state["best_step"] = step
        state["step"] = step
        state["elapsed_seconds"] = previous_elapsed + time.perf_counter() - start
        if device.type == "cuda":
            state["peak_cuda_allocated_bytes"] = max(state["peak_cuda_allocated_bytes"],
                                                     torch.cuda.max_memory_allocated(device))
        event = dict(step=step, tokens=step * budget, lr=config.lr(step),
                     train_loss=interval_nll / interval_tokens,
                     train_perplexity=math.exp(interval_nll / interval_tokens),
                     val_loss=val["loss"], val_perplexity=val["perplexity"],
                     val_tokens=val["tokens"], val_songs=val["songs"], seconds=state["elapsed_seconds"])
        state["history"].append(event)
        interval_nll = interval_tokens = 0
        checkpoint = dict(metadata=metadata, model=model.state_dict(), optimizer=optimizer.state_dict(),
                          scaler=scaler.state_dict(), progress=state, sampler_rng=rng.getstate(),
                          torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        if index.prefix_rng is not None:
            checkpoint["prefix_rng"] = index.prefix_rng.getstate()
        if improved:
            atomic_checkpoint(out / "best.pt", checkpoint)
        atomic_checkpoint(out / "last.pt", checkpoint)
        atomic_json(out / "history.jsonl", state["history"], lines=True)
        print(f"{metadata['stage']} step {step}/{config.steps}: loss {event['train_loss']:.4f}, "
              f"validation {event['val_loss']:.4f}", flush=True)
