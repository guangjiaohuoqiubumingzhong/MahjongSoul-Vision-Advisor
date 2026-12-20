"""Offline tests for the table OCR fast path. No model weights required."""
from collections import OrderedDict
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest

from app.vision.text import TextReader
from app.vision.recognizer import StaticRecognizer


def reader(size=4):
    instance = TextReader.__new__(TextReader)
    instance.cache_size = size
    instance._read_cache = OrderedDict()
    instance._glyph_cache = OrderedDict()
    instance._glyph_lock = Lock()
    instance.calls = []

    def infer(pixels):
        number = int(pixels[0, 0, 0])
        instance.calls.append(number)
        return str(number), .95

    instance._run_model = infer
    return instance


def crop(value):
    return np.full((12, 32, 3), value, dtype=np.uint8)[:, ::2]


def test_prefetch_keeps_order_and_reuses_only_identical_fields():
    ocr = reader(3)
    inputs = [(crop(i), "remaining", .9) for i in [1, 2, 1, 3]]
    ocr.prefetch(inputs)
    assert sorted(ocr.calls) == [1, 2, 3]
    actual = [ocr.read(*args) for args in inputs]
    baseline = reader(0)
    assert actual == [baseline.read(*args) for args in inputs]
    actual[0]["variants"].clear()
    assert ocr.read(*inputs[0])["variants"] == [{"text": "1", "score": .95}]

    # Keep one hit while replacing two other entries of a full cache.
    batch = [(crop(i), "remaining", .9) for i in [4, 1, 5]]
    ocr.prefetch(batch)
    assert [ocr.read(*args)["value"] for args in batch] == [4, 1, 5]
    assert sorted(ocr.calls) == [1, 2, 3, 4, 5]
    assert len(ocr._read_cache) == len(ocr._glyph_cache) == 3


def test_direct_glyph_cache_uses_every_pixel_and_is_instance_local():
    ocr = reader(2)
    x = crop(7)
    assert ocr._infer(x) == ocr._infer(x.copy()) == ("7", .95)
    assert ocr.calls == [7]
    x[-1, -1, -1] += 1
    ocr._infer(x)
    ocr._infer(x.copy().reshape(16, 12, 3))
    ocr._infer(crop(7))
    assert ocr.calls == [7] * 4
    other = reader()
    other._infer(x)
    assert other.calls == [7]


@pytest.mark.parametrize("size", [0, 1])
def test_small_caches_do_not_run_speculative_ocr(size):
    ocr = reader(size)
    inputs = [(crop(i), "honba", .9) for i in [2, 3]]
    ocr.prefetch(inputs)
    assert not ocr.calls
    assert [ocr.read(*args)["value"] for args in inputs] == [2, 3]
    assert ocr.calls == [2, 3]
    assert len(ocr._read_cache) == len(ocr._glyph_cache) == size


def test_raw_reading_cannot_bypass_field_validation_or_threshold():
    ocr = reader()
    # Even the padded fallback crops must return the same out-of-range number.
    ocr._run_model = lambda pixels: ("75", .95)
    inputs = [(crop(75), "honba", .9), (crop(75), "remaining", .9),
              (crop(75), "honba", .99)]
    ocr.prefetch(inputs)
    assert [ocr.read(*args)["value"] for args in inputs] == [75, None, None]


def test_failed_prefetch_does_not_publish_partial_field_results():
    ocr = reader()

    def infer(pixels):
        if pixels[0, 0, 0] == 2:
            raise RuntimeError("OCR failure")
        return "1", .99

    ocr._run_model = infer
    with pytest.raises(RuntimeError, match="OCR failure"):
        ocr.prefetch([(crop(i), "honba", .9) for i in [1, 2]])
    assert not ocr._read_cache


def test_rotated_fields_match_sequential_recognition_and_recheck_changes():
    config = {
        "version": "test", "client_size": [128, 64], "calibrated": True,
        "seat_mapping": {"self": 0, "right": 1, "top": 2, "left": 3},
        "thresholds": {"tile": .9, "button": .94, "margin": .04, "ocr": .9},
        "regions": {
            "honba": {"kind": "text", "field": "honba", "rect": [0, 0, .5, 1], "rotation": 90},
            "kyotaku": {"kind": "text", "field": "kyotaku", "rect": [.5, 0, .5, 1], "rotation": 270},
        },
    }
    pixels = np.zeros((64, 128, 3), np.uint8)
    pixels[0, 63] = 1
    pixels[-1, 64] = 2
    bank = SimpleNamespace(text_match=lambda *args: {"value": None})
    sequential = StaticRecognizer(config, bank, reader(0))
    parallel = StaticRecognizer(config, bank, reader())
    for number in (1, 1, 3):
        pixels[0, 63] = number
        original = sequential.recognize(pixels)
        result = parallel.recognize(pixels)
        assert original["regions"] == result["regions"]
        assert result["regions"]["honba"]["text"]["value"] == number
        assert result["regions"]["kyotaku"]["text"]["value"] == 2
    assert sorted(parallel.text_reader.calls) == [1, 2, 3]
