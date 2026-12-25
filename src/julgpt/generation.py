"""Seeded continuation sampling from a trained decoder."""

import math

import torch

from .model import GPT


@torch.inference_mode()
def generate(
    model: GPT, tokenizer, prompt: str = "", *, max_new_tokens: int = 80,
    temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
    repetition_penalty: float = 1.0, greedy: bool = False, seed: int = 11,
    telemetry: dict | None = None,
) -> str:
    """Return decoded continuation only. EOS is a stop decision and is never rendered."""
    if max_new_tokens < 0 or top_k < 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Need nonnegative length/top-k and a finite positive temperature.")
    if not 0 < top_p <= 1 or not math.isfinite(repetition_penalty) or repetition_penalty < 1:
        raise ValueError("Need top_p in (0, 1] and a finite repetition penalty >= 1.")
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    history = [tokenizer.bos_id, *tokenizer.encode(prompt)]
    continuation = []
    stop_reason = "limit"
    model.eval()
    for _ in range(max_new_tokens):
        visible = history[-model.config.context_length:]
        ids = torch.tensor([visible], dtype=torch.long, device=device)
        logits = model(ids)[0, -1].float()
        logits[[tokenizer.pad_id, tokenizer.bos_id, tokenizer.unk_id]] = -float("inf")
        if repetition_penalty != 1:
            seen = torch.unique(ids)
            previous = logits[seen]
            logits[seen] = torch.where(previous < 0, previous * repetition_penalty, previous / repetition_penalty)
        if greedy:
            token = int(logits.argmax())
        else:
            logits /= temperature
            if top_k:
                values, indices = logits.topk(min(top_k, logits.numel()))
                logits = torch.full_like(logits, -float("inf")).scatter_(0, indices, values)
            if top_p < 1:
                values, indices = logits.sort(descending=True)
                probabilities = values.softmax(dim=0)
                values[(probabilities.cumsum(0) - probabilities) >= top_p] = -float("inf")
                logits = torch.full_like(logits, -float("inf")).scatter_(0, indices, values)
            token = int(torch.multinomial(logits.softmax(dim=0), 1, generator=rng))
        if token == tokenizer.eos_id:
            stop_reason = "eos"
            break
        continuation.append(token)
        history.append(token)
    if telemetry is not None:
        telemetry.update(stop_reason=stop_reason, generated_tokens=len(continuation))
    return tokenizer.decode(continuation)
