import csv
import json
import math
import random
from pathlib import Path

import pytest

from julgpt.baseline import BOS, EOS, SCALARS, CharacterNGram
from julgpt.evaluation import describe, fit_idf, js_divergence, paired_uncertainty, style_scores, summarize_lm
from julgpt.human import DIMENSIONS, packet, quadratic_kappa, review
from julgpt.overlap import SubstringIndex, audit_outputs


def test_ngram_normalization_unknowns_song_boundaries_and_restoration(tmp_path):
    model = CharacterNGram(order=3, strength=1).fit(["aa", "ab", "été"])
    explicit = set("abét") | {EOS}
    for history in ["", BOS * 2, "a", "🌙", "aa"]:
        mass = sum(model.probability(c, history) for c in explicit)
        mass += (SCALARS + 1 - len(explicit)) * model.probability("🌙", history)
        assert mass == pytest.approx(1)
    assert model.counts[BOS * 2]["a"] == 2
    assert model.counts["b"] == {EOS: 1}
    heldout = dict(id="x", text="é🌙")
    score = model.score_song(heldout)
    assert score["bytes"] == 6 and score["tokens"] == 3 and math.isfinite(score["nll"])
    assert model.generate("a", seed=1, top_k=1) == model.generate("a", greedy=True)
    for seed in range(5):
        opts = dict(seed=seed, max_new_tokens=25, temperature=1.5, repetition_penalty=1.1)
        assert model.generate("été", **opts) == model.generate("été", **opts)
    path = tmp_path / "baseline.json.gz"
    model.save(path)
    assert CharacterNGram.load(path).score_song(heldout) == score


def test_substring_index_matches_exhaustive_search_without_crossing_songs():
    rng = random.Random(511)
    for _ in range(35):
        docs = ["".join(rng.choices(" abc", k=rng.randrange(1, 16))) for _ in range(4)]
        outputs = ["".join(rng.choices(" abc", k=rng.randrange(0, 15))) for _ in range(6)]
        index = SubstringIndex(outputs)
        for i, doc in enumerate(docs):
            index.scan(doc, i)
        for output, (found, start, source) in zip(outputs, index.longest()):
            expected = max([0] + [j - i for i in range(len(output)) for j in range(i + 1, len(output) + 1)
                                  if any(output[i:j] in doc for doc in docs)])
            assert found == expected
            if found:
                assert output[start:start + found] in docs[source]
    index = SubstringIndex(["abcd"])
    index.scan("ab", "a")
    index.scan("cd", "b")
    assert index.longest()[0][0] == 2


def test_style_and_originality_counts():
    text = "Le quai dort\nle vent sort\nLe quai dort"
    desc, vocab, _ = describe([text])
    assert desc["words"] == 9
    assert desc["nonempty_lines"] == 3
    assert desc["rhyme_suffix_rate"] == pytest.approx(1)
    assert desc["repeated_line_fraction"] == pytest.approx(1 / 3)
    assert js_divergence(vocab, vocab) == pytest.approx(0)
    assert js_divergence(vocab, {}) is None
    idf = fit_idf(["le quai", "la craie"])
    assert "vent" not in idf
    assert style_scores([text], [text], idf)["tfidf_centroid_cosine"] == pytest.approx(1)
    rows, scanned = audit_outputs([text, "x", ""], [{"id": "T", "text": text}])
    assert scanned == 1
    assert rows[0]["longest_normalized_words"] == 9
    assert rows[0]["unique_word5_overlap"] == 1 and rows[0]["near_duplicate"]
    assert rows[0]["exact_continuation"] and rows[0]["character_source_id"] == "T"
    assert not rows[2]["exact_continuation"]


def test_aggregation_and_paired_song_bootstrap():
    rows = [dict(id="a", tokens=3, nll=2 * math.log(2), bytes=1, unk_tokens=0),
            dict(id="b", tokens=4, nll=8 * math.log(2), bytes=4, unk_tokens=0)]
    assert summarize_lm(rows, True)["bits_per_byte"] == pytest.approx(2)
    assert summarize_lm(rows, False)["bits_per_byte"] is None
    twice = [dict(s, nll=s["nll"] * 2) for s in reversed(rows)]
    ci = paired_uncertainty([rows, rows], [twice, twice], 120, 11)
    assert ci["ci95_low"] == pytest.approx(2) and ci["ci95_high"] == pytest.approx(2)
    with pytest.raises(ValueError):
        paired_uncertainty([rows], [twice[:1]], 100, 11)


def test_blind_packet_is_balanced_and_agreement_is_measured(tmp_path: Path):
    specifications = []
    for condition in ["A", "B"]:
        run = tmp_path / condition
        run.mkdir()
        (run / "summary.json").write_text(json.dumps(dict(dataset_fingerprint="fixture", generation={})))
        rows = [dict(prompt="Matin", prompt_id=0, generation_seed=i, text=f"Texte {i}",
                     overlap={"target_train": dict(screening_flag=(i == 0 and condition == "B"))}) for i in range(4)]
        (run / "samples.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        specifications.append(f"{condition}={run}")
    folder = tmp_path / "packet"
    assert packet(specifications, folder, 2, 31)["items"] == 6
    sheets = []
    for path in sorted(folder.glob("rater_*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        assert "condition" not in rows[0]
        sheets.append([r["item_id"] for r in rows])
        for row in rows:
            for dim in DIMENSIONS:
                row[dim] = str(1 + int(row["synthetic_continuation"].split()[1]))
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    assert set(sheets[0]) == set(sheets[1]) and sheets[0] != sheets[1]
    result = review(folder)
    assert all(r["quadratic_weighted_kappa"] == 1 for r in result["agreement"])
    assert quadratic_kappa([(2, 2)]) is None
    with pytest.raises(ValueError):
        packet(specifications, folder, 2, 31)
