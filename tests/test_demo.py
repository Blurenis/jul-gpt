import math

import pytest

from app.demo import inputs, visible


def test_prompt_keeps_whitespace_and_accepts_defaults():
    assert inputs({"prompt": " Je regarde "}) == (" Je regarde ", 101, 0.9)
    assert visible(" a\nb\t") == "␣a↵b⇥"


@pytest.mark.parametrize("payload", [
    None, {"prompt": "  "}, {"prompt": "x"*161}, {"prompt": "Salut", "seed": True},
    {"prompt": "Salut", "temperature": math.nan}, {"prompt": "Salut", "temperature": 2},
])
def test_bad_inputs_are_rejected(payload):
    with pytest.raises(ValueError):
        inputs(payload)
