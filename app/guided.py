"""Optional local external reference, deliberately separate from the Jul-GPT models."""
import time

import torch

SYSTEM = (
    "Tu écris en français courant au rythme parlé. Termine la phrase en cours sans changer de sujet. "
    "Au besoin, ajoute une seule ligne courte qui prolonge la scène, puis arrête-toi. "
    "Pas d'explication, pas de guillemets, pas d'imitation d'artiste."
)
DEMOS = [
    {"role": "user", "content": "Amorce : Je regarde le ciel et je"},
    {"role": "assistant", "content": "Je regarde le ciel et je compte les secondes avant la pluie."},
    {"role": "user", "content": "Amorce : Ils refont le monde dans la cuisine, pendant que"},
    {"role": "assistant", "content": "Ils refont le monde dans la cuisine, pendant que le café refroidit."},
]


class Guided:
    def __init__(self, path):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        if config.model_type != "qwen2" or config.hidden_size != 1536:
            raise ValueError("Le studio attend les poids vérifiés de Qwen2.5-1.5B-Instruct.")
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        bf16 = getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            torch_dtype=torch.bfloat16 if bf16 else torch.float32,
            attn_implementation="eager",
        ).eval()

    @torch.inference_mode()
    def predict(self, prompt, seed):
        torch.manual_seed(seed)
        unf = prompt.rstrip()
        template = self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, *DEMOS,
             {"role": "user", "content": "Amorce : " + unf}],
            tokenize=False, add_generation_prompt=True,
        ) + unf
        encoded = self.tok(template, return_tensors="pt")
        start = time.perf_counter()
        out = self.model.generate(
            **encoded, max_new_tokens=32, do_sample=True, temperature=.45, top_p=.85,
            repetition_penalty=1.05, pad_token_id=self.tok.eos_token_id,
        )
        result = self.tok.decode(out[0, encoded.input_ids.shape[-1]:], skip_special_tokens=True)
        return {"prompt": unf, "continuation": "\n".join(result.splitlines()[:2]).rstrip(),
                "engine": "Qwen2.5-1.5B-Instruct · référence externe",
                "elapsed_ms": round(1000 * (time.perf_counter() - start), 1)}
