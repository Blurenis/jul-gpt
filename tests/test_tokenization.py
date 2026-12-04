import pytest

from julgpt.tokenization import Tokenizer, fit_split


@pytest.mark.parametrize("kind", ["char", "bpe", "byte_bpe"])
def test_round_trip_and_serialization(kind, tmp_path):
    song = "Oh, l'été !\n\nça va ?\t  <unk>"
    tok = Tokenizer.fit(kind, [song] * 2, 300)
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    other = Tokenizer.load(path)
    encoded = other.encode(song)
    assert min(encoded) >= 4
    assert max(encoded) < other.vocab_size
    assert other.decode([other.bos_id, *encoded, other.eos_id]) == song
    if kind == "byte_bpe":
        assert other.decode(other.encode("🪁\nà")) == "🪁\nà"
    else:
        assert other.unk_id in other.encode("🪁")


def test_rejects_non_training_split(tmp_path):
    with pytest.raises(ValueError):
        fit_split(tmp_path, "target_test", "byte_bpe", 1024)
