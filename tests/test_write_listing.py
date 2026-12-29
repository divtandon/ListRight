"""Writer logic with a fake LLM (the real one is measured in the eval)."""

import json

from listright.retrieve import Match
from listright.write_listing import (
    TITLE_MAX, build_prompt, clip_title, fallback, parse_json, wording_only, write,
)

VOCAB = {"Black", "Red", "Leather", "Faux Leather", "Modern", "Mid-Century"}
CONFIRMED = {"Type": "Office Chair", "Color": "Black", "Material": "Faux Leather"}
EX = [Match("X1", "CHAIR", "Modern Ergonomic Office Chair", "Gray", "Mesh", "Modern", "Acme", "", "img", 0.9)]


def fake(*answers):
    it = iter(answers)
    return lambda prompt: next(it)


def j(desc="A black office chair."):
    return json.dumps({"description": desc})


def test_good_answer_is_used_under_the_formula_title():
    d = write(CONFIRMED, EX, VOCAB, llm=fake(j()))
    assert d.title == "Black Faux Leather Office Chair" and d.description == "A black office chair."
    assert not d.used_fallback


def test_a_title_from_the_llm_is_ignored():
    d = write(CONFIRMED, EX, VOCAB, llm=fake(json.dumps({"title": "Vintage Chair", "description": "A chair."})))
    assert d.title == "Black Faux Leather Office Chair"


def test_all_sentences_cut_triggers_retry_then_success():
    d = write(CONFIRMED, EX, VOCAB, llm=fake(j("A vintage chair."), j("A black office chair.")))
    assert d.description == "A black office chair." and [p.term for p in d.rejected] == ["vintage"]
    assert not d.used_fallback


def test_retry_prompt_names_what_was_cut():
    prompts = []
    answers = iter([j("A vintage chair."), j()])
    write(CONFIRMED, EX, VOCAB, llm=lambda p: prompts.append(p) or next(answers))
    assert "vintage" not in prompts[0].split("Your last answer")[0] and "vintage" in prompts[1]


def test_two_bad_answers_fall_back_to_template_description():
    d = write(CONFIRMED, EX, VOCAB, llm=fake(j("A durable chair."), "not json at all"))
    assert d.used_fallback and d.description == "Black Faux Leather Office Chair. See photos for details."


def test_suggestions_show_source_and_skip_confirmed():
    d = write(CONFIRMED, EX, VOCAB, llm=fake(j()))
    assert [(s.aspect, s.value, s.source_item) for s in d.suggestions] == [("Style", "Modern", "X1")]


def test_parse_json_strips_fences():
    assert parse_json('```json\n{"description": "D"}\n```') == {"description": "D"}
    assert parse_json('{"description": 1}') is None
    assert parse_json('[1]') is None


def test_clip_title_at_word_boundary():
    t = clip_title("word " * 30)
    assert len(t) <= TITLE_MAX and not t.endswith(" ")


def test_prompt_contains_title_facts_and_feedback():
    p = build_prompt(CONFIRMED, EX, avoid=["vintage"])
    assert "Color: Black" in p and "Modern Office Chair" in p and "vintage" in p
    assert "The title is fixed: Black Faux Leather Office Chair" in p
    assert "Ergonomic" not in p  # a claim word: removed from the examples so it isn't copied


def test_fallback_uses_only_confirmed():
    assert fallback(CONFIRMED)[0] == "Black Faux Leather Office Chair"


def test_fallback_uses_category_when_no_type():
    assert fallback({"Category": "Chair", "Color": "Black"})[0] == "Black Chair"


def test_suggestions_drop_values_that_are_not_allowed():
    ex = [Match("X2", "CHAIR", "Chair", "Gray", "Pu Leather / Pvc / Nylon Base", "", "", "", "img", 0.9)]
    d = write({"Category": "Chair"}, ex, {"Gray", "Leather"}, llm=fake(j("A chair.")))
    assert [(s.aspect, s.value) for s in d.suggestions] == [("Color", "Gray")]


def test_wording_only_strips_facts_from_examples():
    assert wording_only("Vintage Red Leather Office Chair, 300 lbs, 2-Pack", VOCAB) == "Office Chair"
    # parts and features after "with" were never confirmed: the model copied "with Headrest" (24 Dec)
    assert wording_only("Mesh Office Chair / Style - with Headrest and Armrest ( )", VOCAB) == "Mesh Office Chair Style"
    assert wording_only("Soft Throw Pillow 18 x 18 Inch, 2 Pack", VOCAB) == "Soft Throw Pillow"


def test_invented_sentence_is_cut_and_the_rest_kept():
    desc = "A black office chair. It is durable and high quality. Faux leather seat."
    d = write(CONFIRMED, EX, VOCAB, llm=fake(j(desc)))
    assert d.description == "A black office chair. Faux leather seat." and not d.used_fallback
    assert {r.term for r in d.rejected} == {"durable", "high quality"}


def test_a_repeated_sentence_is_kept_once_and_size_claims_are_cut():
    # The live writer said this exact sentence three times about a full-size gaming chair (27 Dec)
    s = "It is a compact and lightweight option that fits well in small rooms."
    d = write(CONFIRMED, EX, VOCAB, llm=fake(j(f"A black office chair. {s} {s} A black office chair.")))
    assert d.description == "A black office chair."
    assert {"compact", "lightweight", "small"} <= {r.term for r in d.rejected}


def test_the_sellers_words_name_the_item_in_the_title():
    assert fallback({"Item": "X-Wing Lamp", "Color": "Silver", "Type": "Desk Lamp"})[0] == "Silver X-Wing Lamp"


def test_a_sentence_that_adds_nothing_new_is_dropped():
    # Live, 28 Dec: the second sentence only swapped "This" for "The item".
    xwing = {"Item": "Model of a Fighter Jet"}
    d = write(xwing, [], VOCAB, llm=fake(j("This is a model of a fighter jet. The item is a model of a fighter jet.")))
    assert d.description == "This is a model of a fighter jet."
    d = write(xwing, [], VOCAB, llm=fake(j("This is a model of a fighter jet. It is a miniature replica of a real jet.")))
    assert d.description == "This is a model of a fighter jet. It is a miniature replica of a real jet."  # adds words


def test_phrases_copied_from_similar_products_are_cut():
    # Live sample, 28 Dec: "with a cut-out design and a swing arm" came from two neighbours' titles.
    lamps = [Match("L1", "LAMP", "Stone & Beam Modern Metal Cut-Out Living Room Standing Floor Lamp", "", "", "", "", "", "", 0.9),
             Match("L2", "LAMP", "Ravenna Home Single-Light Swing-Arm Floor Lamp with Beige Linen Shade", "", "", "", "", "", "", 0.9)]
    confirmed = {"Brand": "Unbranded", "Color": "Black", "Type": "Floor Lamp"}
    d = write(confirmed, lamps, VOCAB, llm=fake(j(
        "An unbranded black floor lamp with a cut-out design and a swing arm. It is finished in black.")))
    assert d.description == "It is finished in black."                 # "floor lamp" is confirmed, so it may stay
    assert {"cut out", "swing arm"} <= {r.term for r in d.rejected}
