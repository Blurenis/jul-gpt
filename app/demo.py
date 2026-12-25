"""Private, localhost-only comparison of trusted Jul-GPT evaluation checkpoints."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.baseline import BOS, EOS, CharacterNGram
from julgpt.generation import generate
from julgpt.tokenization import Tokenizer
from julgpt.training import load_model

HERE = Path(__file__).resolve().parent
PROMPTS = ("Le tram traverse la ville", "Au bout du quai, je regarde", "Je repars sous la pluie")
LABELS = {"A": "N-gramme", "B-matched": "GPT JuL seul", "C": "GPT rap FR puis JuL"}


def visible(fragment: str) -> str:
    return fragment.replace(" ", "␣").replace("\n", "↵").replace("\t", "⇥")


def inputs(value: object) -> tuple[str, int, float]:
    if not isinstance(value, dict):
        raise ValueError("Requête invalide.")
    prompt, seed, temperature = value.get("prompt"), value.get("seed", 101), value.get("temperature", 0.9)
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 160:
        raise ValueError("Saisis une amorce de 1 à 160 caractères.")
    prompt.encode("utf-8", errors="strict")
    if type(seed) is not int or seed not in (101, 137, 202):
        raise ValueError("Graine de génération non disponible.")
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or not .6 <= temperature <= 1.2:
        raise ValueError("La température doit être comprise entre 0,6 et 1,2.")
    return prompt, seed, float(temperature)


class Demo:
    def __init__(self, runs: Path, tokenizer_path: Path, training_seed: int):
        torch.set_num_threads(2)
        self.tokenizer = Tokenizer.load(tokenizer_path)
        self.baseline = CharacterNGram.load(runs / "A" / "model.json.gz")
        self.models = {}
        provenance = self.tokenizer.metadata.get("dataset_fingerprint")
        if not provenance or self.baseline.metadata.get("dataset_fingerprint") != provenance:
            raise ValueError("Le tokenizer et le n-gramme ne proviennent pas du même corpus.")
        for arm, expected in (("B-matched", ["matched"]), ("C", ["pretrain"])):
            model, meta = load_model(runs / str(training_seed) / arm / "last.pt", tokenizer_path)
            if (meta["lineage"] != expected or meta["seed"] != training_seed
                    or meta["dataset_fingerprint"] != provenance):
                raise ValueError(f"Provenance du checkpoint {arm} incompatible.")
            self.models[arm] = model
        if self.models["B-matched"].config != self.models["C"].config:
            raise ValueError("Les deux GPT doivent partager la même architecture.")
        self.training_seed = training_seed

    def _baseline_next(self, prompt):
        history = BOS * (self.baseline.order - 1) + prompt
        options = sorted(self.baseline.counts[""])
        scored = sorted(((self.baseline.probability(c, history), c) for c in options), reverse=True)[:5]
        return [{"label": "Fin" if c == EOS else visible(c), "p": float(p)} for p, c in scored]

    @torch.inference_mode()
    def _gpt_next(self, model, prompt):
        t = self.tokenizer
        ids = [t.bos_id, *t.encode(prompt)][-model.config.context_length:]
        logits = model(torch.tensor([ids], dtype=torch.long))[0, -1].float()
        logits[[t.pad_id, t.bos_id, t.unk_id]] = -float("inf")
        values, tokens = logits.softmax(dim=0).topk(5)
        return [{"label": "Fin" if i == t.eos_id else visible(t.decode([i])), "p": float(p)}
                for p, i in zip(values.tolist(), tokens.tolist())]

    def predict(self, value):
        prompt, seed, temperature = inputs(value)
        result = []
        sampling = dict(seed=seed, temperature=temperature, top_p=.95, max_new_tokens=32)
        for arm, label in LABELS.items():
            start = time.perf_counter()
            if arm == "A":
                terms = self._baseline_next(prompt)
                continuation = self.baseline.generate(prompt, **sampling)
            else:
                model = self.models[arm]
                terms = self._gpt_next(model, prompt)
                continuation = generate(model, self.tokenizer, prompt, **sampling)
            result.append(dict(id=arm, model=label, unit="Caractère" if arm == "A" else "Token BPE",
                               predictions=terms, continuation=continuation,
                               elapsed_ms=round(1000 * (time.perf_counter() - start), 1)))
        return dict(prompt=prompt, training_seed=self.training_seed, seed=seed, temperature=temperature, models=result)


def handler(demo: Demo, guided=None):
    ui = (HERE / "index.html").read_text(encoding="utf-8")
    if guided is not None:
        ui = ui.replace("<!-- optional studio -->",
                        '<p><a style="color:var(--lime)" href="/studio">Ouvrir le studio guidé (modèle externe)</a></p>')
    ui = ui.encode("utf-8")
    studio = (HERE / "studio.html").read_bytes() if guided is not None else None
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # The demo does not retain prompts or generations.

        def send(self, body, mime, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def json(self, payload, status=200):
            self.send(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(),
                      "application/json; charset=utf-8", status)

        def do_GET(self):
            if self.path == "/":
                self.send(ui, "text/html; charset=utf-8")
            elif self.path == "/studio" and studio is not None:
                self.send(studio, "text/html; charset=utf-8")
            elif self.path == "/health":
                self.json({"ready": True, "guided": guided is not None})
            else:
                self.json({"error": "Page introuvable."}, 404)

        def do_POST(self):
            if self.path not in {"/api/predict", "/api/guided"}:
                return self.json({"error": "Page introuvable."}, 404)
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                return self.json({"error": "Origine non autorisée."}, 403)
            if self.headers.get_content_type() != "application/json":
                return self.json({"error": "Format de requête invalide."}, 415)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Requête trop grande ou vide.")
                raw = self.rfile.read(size).decode("utf-8")
                value = json.loads(raw)
                prompt, seed, _ = inputs(value)
            except (ValueError, UnicodeError) as e:
                return self.json({"error": str(e)}, 400)
            try:
                if self.path == "/api/guided":
                    if guided is None:
                        return self.json({"error": "Le studio externe n’est pas chargé."}, 503)
                    payload = guided.predict(prompt, seed)
                else:
                    payload = demo.predict(value)
            except (ValueError, RuntimeError):
                return self.json({"error": "La prédiction a échoué."}, 500)
            self.json(payload)
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True, help="Local trusted checkpoints")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--training-seed", type=int, default=11, choices=[11, 23, 37])
    p.add_argument("--guided-checkpoint", type=Path,
                   help="Optional trusted local Qwen2.5-1.5B-Instruct safetensors directory")
    a = p.parse_args()
    demo = Demo(a.runs, a.tokenizer, a.training_seed)
    guided = None
    if a.guided_checkpoint is not None:
        from guided import Guided
        guided = Guided(a.guided_checkpoint)
    with HTTPServer(("127.0.0.1", a.port), handler(demo, guided)) as http:
        print(f"Jul-GPT : http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    main()
