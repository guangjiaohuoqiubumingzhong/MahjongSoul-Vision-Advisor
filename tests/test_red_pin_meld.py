"""Synthetic side-view melds. No game screenshots or model weights needed."""
from copy import deepcopy

import cv2
import numpy as np
import pytest

from app.vision.recognizer import _recheck_red_pin_meld, group_melds


def touching_melds():
    region = {"chi_source_by_called_position": {"0": 0},
              "pon_source_by_called_position": {"2": 2}}
    items = []
    x = 0
    for label, sideways in [("4p", True), ("3p", False), ("?", None),
                            ("C", False), ("C", False), ("C", True)]:
        w, h = (94, 64) if sideways else (64, 94)
        items.append({"label": label, "canonical_bbox": [x, 94-h, w, h],
                      "horizontal": sideways, "orientation_confirmed": sideways is not None})
        x += w
    items[2].update(reason="pjura_low_confidence", best_label="5p", score=.42, margin=.35,
                    pjura_evidence={"face_fitted": True, "face_tint": {"neutral": True}},
                    legacy_evidence={"label": "?", "best_label": "5pr"})
    crop = np.full((94, x, 3), 225, np.uint8)
    start = items[2]["canonical_bbox"][0]
    face = crop[:, start:start+64]
    for centre in [(16, 20), (48, 20), (32, 47), (16, 74), (48, 74)]:
        cv2.circle(face, centre, 10, (0, 0, 180), -1)
    groups = group_melds(items, region)
    assert len(groups) == 1 and groups[0]["status"] == "needs_confirmation"
    return {"items": items, "groups": groups}, crop, face, region


@pytest.mark.parametrize("second_choice", [False, True])
def test_red_pin_resolves_touching_chi_and_pon(second_choice):
    output, crop, _, region = touching_melds()
    if second_choice:
        output["items"][2]["legacy_evidence"].update(
            best_label="5sr", alternatives=[{"label": "5sr"}, {"label": "5pr"}])
    _recheck_red_pin_meld(output, crop, region)
    chi, pon = output["groups"]
    assert chi["type"] == "chi" and chi["labels"] == ["4p", "3p", "5pr"]
    assert chi["target"] == 0 and chi["called_positions"] == [0]
    assert pon["type"] == "pon" and pon["target"] == 2
    assert all(g["status"] == "confirmed" for g in output["groups"])
    tile = output["items"][2]
    assert tile["score"] == .42 and tile["horizontal"] is False
    assert len(tile["red_pin_evidence"]["pips"]["centres"]) == 5


@pytest.mark.parametrize("problem", [
    "ordinary_five", "missing_pip", "extra_pip", "wrong_pattern", "tint", "conflict",
    "unrelated", "boundary", "two_unknown", "duplicate_red", "wrong_sequence",
    "sideways", "unconfirmed_neighbour", "missing_called", "no_source",
])
def test_insufficient_evidence_preserves_original_meld(problem):
    output, crop, face, region = touching_melds()
    items = output["items"]
    tile = items[2]
    if problem == "ordinary_five":
        for centre in [(16, 20), (48, 20), (16, 74), (48, 74)]:
            cv2.circle(face, centre, 10, (0, 0, 0), -1)
    elif problem == "missing_pip":
        cv2.circle(face, (16, 20), 11, (225, 225, 225), -1)
    elif problem == "extra_pip":
        cv2.circle(face, (10, 47), 9, (0, 0, 180), -1)
    elif problem == "wrong_pattern":
        cv2.circle(face, (32, 47), 11, (225, 225, 225), -1)
        cv2.circle(face, (13, 47), 10, (0, 0, 180), -1)
    elif problem == "tint": tile["pjura_evidence"]["face_tint"]["neutral"] = False
    elif problem == "conflict": tile["legacy_evidence"]["label"] = "5sr"
    elif problem == "unrelated": tile["legacy_evidence"]["best_label"] = "3m"
    elif problem == "boundary": output["boundary_fragments"] = [{}]
    elif problem == "two_unknown": items[1]["label"] = "?"
    elif problem == "duplicate_red": items[3]["label"] = "5pr"
    elif problem == "wrong_sequence": items[1]["label"] = "8s"
    elif problem == "sideways": tile["horizontal"] = True
    elif problem == "unconfirmed_neighbour": items[1]["horizontal"] = None
    elif problem == "missing_called": items[0]["horizontal"] = False
    elif problem == "no_source": region["chi_source_by_called_position"] = {}
    before = deepcopy(output)
    _recheck_red_pin_meld(output, crop, region)
    assert output == before
