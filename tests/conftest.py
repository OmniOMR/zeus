"""Fixtures shared by more than one test module."""

import xml.etree.ElementTree as ET
from collections.abc import Iterator

import pytest

UNDECODABLE_LMX = "measure C9 D9 E9"


@pytest.fixture
def undecodable_lmx(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """An LMX string the `lmx` decoder raises on, and no other is affected.

    The decoder no longer has a known input that crashes it, but nothing makes
    that a promise, and Zeus's handling of a crash still has to be tested. So the
    crash is faked: the decoder raises for exactly this string, with an
    exception type Zeus has no reason to expect.
    """
    from lmx.tokenization.Decoder import Decoder

    original = Decoder.process_text

    def process_text(self: Decoder, text: str) -> ET.Element:
        if text == UNDECODABLE_LMX:
            raise AttributeError("'str' object has no attribute 'terminal'")
        return original(self, text)

    monkeypatch.setattr(Decoder, "process_text", process_text)
    yield UNDECODABLE_LMX
