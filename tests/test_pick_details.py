"""Decision logic of pick_details, with hand-made unit vectors (no model needed)."""

import numpy as np

from listright.pick_details import choose, prompts


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


VALUES = ["Black", "White", "Brown"]
VALUE_VECS = np.stack([unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)])


def test_clear_winner_is_picked():
    p = choose(unit(0.9, 0.1, 0.1), VALUE_VECS, VALUES, min_margin=0.05)
    assert p.value == "Black" and p.runner_up in ("White", "Brown")


def test_close_call_says_not_sure():
    p = choose(unit(1, 1, 0), VALUE_VECS, VALUES, min_margin=0.05)  # Black and White tie
    assert p.value is None and p.margin < 0.05 and p.guess is not None


def test_output_is_always_an_allowed_value_or_none():
    rng = np.random.default_rng(1)
    for _ in range(200):
        p = choose(unit(*rng.normal(size=3)), VALUE_VECS, VALUES, min_margin=0.02)
        assert p.value in VALUES + [None]


def test_single_value_is_returned():
    assert choose(unit(0, 1, 0), VALUE_VECS[:1], ["Black"]).value == "Black"


def test_prompts_use_aspect_template():
    assert prompts("Color", ["Black"], "chair") == ["a photo of a black chair"]
    assert prompts("Material", ["Wood"], "table") == ["a photo of a table made of wood"]
    assert prompts("Style", ["Modern"], "lamp") == ["a photo of a lamp, modern"]


def fake_pickers(monkeypatch, threshold=0.8, q=0.9, likely=None):
    import listright.pick_details as pd
    settings = {"color_values": np.array(VALUES), "color_w": np.zeros((3, 3), np.float32),
                "color_zs_temperature": np.float64(10.0), "color_temperature": np.float64(1.0),
                "color_threshold": np.float64(threshold), "color_q": np.float64(q)}
    if likely is not None:
        settings["color_threshold_likely"] = np.float64(likely)
    monkeypatch.setattr(pd, "_pickers", lambda: settings)
    return pd.choose_trained


def test_trained_answers_when_probability_clears_threshold(monkeypatch):
    choose_trained = fake_pickers(monkeypatch)
    p = choose_trained(unit(1, 0, 0), VALUE_VECS, VALUES, "color")
    assert p.value == "Black" and p.score > 0.8 and p.options[0] == "Black"


def test_trained_offers_short_list_when_unsure(monkeypatch):
    choose_trained = fake_pickers(monkeypatch)
    p = choose_trained(unit(1, 1, 0), VALUE_VECS, VALUES, "color")  # Black/White tie, Brown far behind
    assert p.value is None
    assert set(p.options) == {"Black", "White"}  # Brown's probability is too low to join the set


def test_trained_falls_back_when_values_differ(monkeypatch):
    choose_trained = fake_pickers(monkeypatch)
    assert choose_trained(unit(1, 0, 0), VALUE_VECS[:2], ["Black", "White"], "color") is None
    assert choose_trained(unit(1, 0, 0), VALUE_VECS, VALUES, "category") is None


def test_between_the_two_cut_offs_is_likely_not_sure():
    p = choose(unit(1, 0.9, 0), VALUE_VECS, VALUES, min_margin=0.2, likely_margin=0.05)  # margin ~0.07
    assert p.value is None and p.likely == "Black"
    assert choose(unit(1, 1, 0), VALUE_VECS, VALUES, min_margin=0.2, likely_margin=0.05).likely is None  # a tie


def test_trained_likely_band(monkeypatch):
    choose_trained = fake_pickers(monkeypatch, threshold=0.8, likely=0.4)
    p = choose_trained(unit(1, 0.9, 0), VALUE_VECS, VALUES, "color")  # top probability ~0.68
    assert p.value is None and p.likely == "Black"
    assert choose_trained(unit(1, 0, 0), VALUE_VECS, VALUES, "color").likely is None  # sure: value, not likely


def test_never_sure_turns_a_sure_answer_into_likely(monkeypatch):
    choose_trained = fake_pickers(monkeypatch)
    p = choose_trained(unit(1, 0, 0), VALUE_VECS, VALUES, "color", never_sure=True)
    assert p.value is None and p.likely == "Black"
