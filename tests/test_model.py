import json
import random
from pathlib import Path

import pytest
import torch

from julgpt import training
from julgpt.generation import generate
from julgpt.model import GPT, GPTConfig, summed_nll
from julgpt.tokenization import Tokenizer, file_hash, fit_split
from julgpt.windows import SongIndex, padded_batch, score_songs, scoring_windows, training_batches


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mini_data(tmp_path):
    songs = {
        "target_train": ["à la gare\nun carnet bleu", "un tram au matin"],
        "target_val": ["la pluie et la rue"],
        "broad_train": ["un autre quartier", "un long trajet vers le parc"],
        "broad_val": ["les pas du soir"],
    }
    manifest = {"fingerprint": "synthetic-fixture", "splits": {}}
    for split, documents in songs.items():
        path = tmp_path / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for i, text in enumerate(documents):
                row = dict(id=f"{split}-{i}", group=f"{split}-{i}", text=text)
                stream.write(json.dumps(row) + "\n")
        manifest["splits"][split] = {"sha256": file_hash(path)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    fit_split(tmp_path, "target_train", "char", 128).save(tokenizer_path)
    return tmp_path, tokenizer_path


def small_model(vocab=32):
    return GPT(GPTConfig(vocab, context_length=8, d_model=16, n_heads=4, n_layers=2,
                         dropout=0.0, tie_weights=True))


def test_causal_mask_shape_parameters_gradients():
    torch.manual_seed(7)
    model = small_model()
    ids = torch.tensor([[1, 4, 5, 6, 7, 8]])
    changed = ids.clone()
    changed[0, 3:] = 9
    logits = model(ids)
    assert tuple(logits.shape) == (1, 6, 32)
    torch.testing.assert_close(logits[:, :3], model(changed)[:, :3], rtol=0, atol=0)
    assert model.output.weight is model.tokens.weight
    assert model.parameter_count == 32 * 16 + 8 * 16 + 2 * (12 * 16**2 + 13 * 16) + 2 * 16
    loss = summed_nll(logits[:, :-1], ids[:, 1:])
    manual = sum(-logits[0, t].log_softmax(0)[ids[0, t+1]] for t in range(5))
    torch.testing.assert_close(loss, manual)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.blocks[0].attention.qkv.weight.grad.abs().sum() > 0


def test_scoring_counts_all_tokens_once_and_padding_is_ignored():
    torch.manual_seed(9)
    tokenizer = Tokenizer.fit("char", ["abcd"])
    model = small_model(tokenizer.vocab_size)
    docs = [{"id": "a", "text": "a"}, {"id": "b", "text": "abcda" * 7}, {"id": "c", "text": ""}]
    batched = score_songs(model, tokenizer, docs, batch_size=3)
    single = score_songs(model, tokenizer, docs, batch_size=1)
    for sample, other, doc in zip(batched, single, docs):
        assert sample["tokens"] == len(doc["text"]) + 1
        assert sample["nll"] == pytest.approx(other["nll"], rel=1e-6)
        ids = [tokenizer.bos_id, *tokenizer.encode(doc["text"]), tokenizer.eos_id]
        recovered = [token for _, labels in scoring_windows(ids, 8) for token in labels if token != -100]
        assert recovered == ids[1:]
    ids, labels = padded_batch([([1, 4, 6], [4, 6, 2]), ([1], [2])], 0, "cpu")
    with torch.no_grad():
        loss = summed_nll(model(ids), labels)
        direct = summed_nll(model(ids[:1]), labels[:1]) + summed_nll(model(ids[1:, :1]), labels[1:, :1])
    torch.testing.assert_close(loss, direct)


def test_seeded_generation_and_stop():
    tokenizer = Tokenizer.fit("char", ["abcd"])
    model = small_model(tokenizer.vocab_size)
    settings = dict(temperature=0.8, top_k=3, top_p=0.95, repetition_penalty=1.2, seed=10)
    a = generate(model, tokenizer, "a", max_new_tokens=18, **settings)
    assert a == generate(model, tokenizer, "a", max_new_tokens=18, **settings)
    assert set(a) <= set("abcd") and len(a) <= 18
    # All allowed logits tie. Greedy takes the first allowed id (EOS).
    for p in model.parameters():
        p.data.zero_()
    assert generate(model, tokenizer, "a", max_new_tokens=4, greedy=True) == ""


def test_windows_are_song_local_and_budget_is_exact(mini_data):
    data, tokpath = mini_data
    path = data / "target_train.jsonl"
    index = SongIndex(path, Tokenizer.load(tokpath), 1.0, 42, file_hash(path))
    try:
        songs = [index.song(i) for i in range(len(index.offsets))]
        batches = list(training_batches(index, random.Random(12), 32, 4, 2))
        assert sum(len(y) for batch in batches for _, y in batch) == 256
        for batch in batches:
            for x, y in batch:
                seq = x + y[-1:]
                assert x[1:] == y[:-1]
                assert any(seq == song[:len(seq)] for song in songs)
    finally:
        index.close()


def test_prefix_override_does_not_change_base_rng_draws(mini_data):
    data, tokpath = mini_data
    path = data / "target_train.jsonl"
    tokenizer = Tokenizer.load(tokpath)
    args = (path, tokenizer, 1.0, 42, file_hash(path))
    uniform = SongIndex(*args)
    prefix = SongIndex(*args, prefix_probability=1.0)
    a, b = random.Random(12), random.Random(12)
    try:
        regular = [uniform.window(a, 3) for _ in range(20)]
        forced = [prefix.window(b, 3) for _ in range(20)]
        assert a.getstate() == b.getstate()
        assert any(w[0] != tokenizer.bos_id for w in regular)
        assert all(w[0] == tokenizer.bos_id for w in forced)
    finally:
        uniform.close()
        prefix.close()


@pytest.mark.parametrize("prefix_probability", [0.0, 0.25])
def test_interrupted_training_resume_and_transfer(mini_data, monkeypatch, prefix_probability):
    data, tokpath = mini_data
    path = data / "resume-config.yaml"
    import yaml
    settings = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
    settings["training"]["prefix_probability"] = prefix_probability
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    kw = dict(data=data, tokenizer_path=tokpath, config_path=path,
              seed=11, device_name="cpu")
    original = training.atomic_checkpoint
    complete = data / "complete"
    resumed = data / "resumed"
    before = training.train(stage="pretrain", out=complete, **kw)

    def interrupt(path, state):
        original(path, state)
        if path.name == "last.pt" and state["progress"]["step"] == 1:
            raise RuntimeError("simulated interrupt")

    with monkeypatch.context() as patch:
        patch.setattr(training, "atomic_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="simulated interrupt"):
            training.train(stage="pretrain", out=resumed, **kw)
    after = training.train(stage="pretrain", out=resumed, resume=True, **kw)
    assert before["supervised_tokens"] == after["supervised_tokens"] == 64
    full, _ = training.load_model(complete / "last.pt", tokpath)
    restored, _ = training.load_model(resumed / "last.pt", tokpath)
    for x, y in zip(full.parameters(), restored.parameters()):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    transfer = training.train(stage="finetune", init=complete / "last.pt", out=data / "ft", **kw)
    assert transfer["lineage"] == ["pretrain"]
    assert transfer["broad_validation_after_transfer"]["songs"] == 1
    with pytest.raises(ValueError, match="paired seed"):
        training.train(stage="finetune", init=complete / "last.pt", out=data / "bad",
                       **{**kw, "seed": 12})
    tokpath.write_text(tokpath.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Tokenizer differs"):
        training.load_model(complete / "last.pt", tokpath)


def test_line_objective_masks_prefix_and_matches_label_budget(tmp_path):
    from julgpt.windows import LineContinuationIndex, line_cuts, line_example
    text = "Un carnet bleu repose sur une vieille chaise.\nLe jour se lève et la rue reprend vie."
    tok = Tokenizer.fit("char", [text])
    expected_prefix = "Un carnet bleu"
    expected_tail = " repose"
    start, boundary = next(line_cuts(text))
    assert text[start:boundary] == expected_prefix
    xs, ys = line_example(text, (start, boundary), tok, 64, len(expected_tail))
    assert xs == [tok.bos_id, *tok.encode(expected_prefix), *tok.encode(expected_tail[:-1])]
    assert ys == [-100] * len(expected_prefix) + tok.encode(expected_tail)
    path = tmp_path / "local.jsonl"
    path.write_text(json.dumps({"id": "1", "group": "g1", "text": text}), encoding="utf-8")
    index = LineContinuationIndex(path, tok, 1, 42, file_hash(path))
    try:
        batches = list(training_batches(index, random.Random(42), 64, 3, 2))
        assert sum(y != -100 for batch in batches for _, labels in batch for y in labels) == 384
        assert all(xs[0] == tok.bos_id and ys[0] == -100 for batch in batches for xs, ys in batch)
        assert all(len(xs) == len(ys) <= 64 for batch in batches for xs, ys in batch)
    finally:
        index.close()


def test_line_objective_resume_is_deterministic(mini_data, monkeypatch):
    import yaml
    data, tokpath = mini_data
    path = data / "target_train.jsonl"
    row = {"id": "l1", "group": "g1", "text": "un joli petit chat marche sur la route"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["splits"]["target_train"]["sha256"] = file_hash(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    fit_split(data, "target_train", "char", 128).save(tokpath)
    cfg = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
    cfg["phases"]["artist"]["objective"] = "line_continuation"
    config_path = data / "line.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    opts = dict(stage="artist", data=data, tokenizer_path=tokpath, config_path=config_path,
                seed=11, device_name="cpu")
    full, interrupted = data / "full", data / "interrupted"
    expected = training.train(out=full, **opts)
    original = training.atomic_checkpoint

    def stop_after_first(path, state):
        original(path, state)
        if path.name == "last.pt" and state["progress"]["step"] == 1:
            raise RuntimeError("interrupt once")

    with monkeypatch.context() as patch:
        patch.setattr(training, "atomic_checkpoint", stop_after_first)
        with pytest.raises(RuntimeError, match="interrupt once"):
            training.train(out=interrupted, **opts)
    actual = training.train(out=interrupted, resume=True, **opts)
    assert expected["supervised_tokens"] == actual["supervised_tokens"] == 64
    a, _ = training.load_model(full / "last.pt", tokpath)
    b, _ = training.load_model(interrupted / "last.pt", tokpath)
    for left, right in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_line_stop_labels_actual_boundary_and_does_not_invent_eos():
    from julgpt.windows import line_cuts, line_example
    text = "Un carnet bleu repose sur une table. \r\nAutre ligne à ne pas superviser."
    tok = Tokenizer.fit("char", [text])
    cut = next(line_cuts(text))
    head = tok.encode("Un carnet bleu")
    tail = tok.encode(" repose sur une table.")
    x, y = line_example(text, cut, tok, 64, 64, stop_at_line=True)
    assert x == [tok.bos_id, *head, *tail]
    assert y == [-100] * len(head) + tail + [tok.eos_id]
    _, y = line_example(text, cut, tok, 64, 4, stop_at_line=True)
    assert y == [-100] * len(head) + tail[:4]
    _, y = line_example(text, cut, tok, len(head) + 4, 64, stop_at_line=True)
    assert y == [-100] * len(head) + tail[:4]


def test_generation_telemetry_separates_eos_from_hitting_the_limit():
    tokenizer = Tokenizer.fit("char", ["abcd"])
    model = small_model(tokenizer.vocab_size)
    for p in model.parameters():
        p.data.zero_()
    stats = {}
    assert generate(model, tokenizer, "a", max_new_tokens=4, greedy=True, telemetry=stats) == ""
    assert stats == {"generated_tokens": 0, "stop_reason": "eos"}
    assert generate(model, tokenizer, "a", max_new_tokens=0, greedy=True, telemetry=stats) == ""
    assert stats == {"generated_tokens": 0, "stop_reason": "limit"}
