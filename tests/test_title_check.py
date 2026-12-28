from listright.title_check import check

VOCAB = {"Black", "Gray", "Red", "Leather", "Faux Leather", "Wood", "Metal", "Mid-Century", "Modern"}
CONFIRMED = {"Type": "Office Chair", "Color": "Black", "Material": "Faux Leather"}


def terms(problems):
    return sorted(p.term for p in problems)


def test_clean_title_passes():
    assert check("Black Faux Leather Office Chair", "A black office chair.", CONFIRMED, VOCAB) == []


def test_invented_style_word_is_caught():
    # The real slip we saw from Qwen3.5-2B in timing tests.
    assert terms(check("Vintage Black Office Chair", "", CONFIRMED, VOCAB)) == ["vintage"]


def test_wrong_color_is_caught():
    assert terms(check("Red Office Chair", "", CONFIRMED, VOCAB)) == ["red"]


def test_longer_confirmed_phrase_backs_shorter_term():
    # "Faux Leather" is confirmed; the text saying "leather" alone is part of it.
    assert check("Black Leather Office Chair", "", CONFIRMED, VOCAB) == []


def test_invented_numbers_are_caught():
    p = check("Office Chair", "Holds up to 300 lbs, 2 year warranty.", CONFIRMED, VOCAB)
    assert terms(p) == ["2", "300", "warranty"] and {x.where for x in p} == {"description"}


def test_confirmed_number_passes():
    assert check("Set of 2 Chairs", "", {"Type": "Chair", "Quantity": "Set of 2"}, VOCAB) == []


def test_multiword_claim_counted_once():
    assert terms(check("Brand New Black Office Chair", "", CONFIRMED, VOCAB)) == ["brand new"]


def test_claim_at_end_of_sentence_is_caught():
    assert terms(check("", "This chair is vintage. Great shape.", CONFIRMED, VOCAB)) == ["vintage"]


def test_decimal_number_kept_whole():
    assert terms(check("", "Seat is 2.5 inches thick.", CONFIRMED, VOCAB)) == ["2.5"]


def test_wrong_object_noun_is_caught():
    assert terms(check("Black Office Desk", "", CONFIRMED, VOCAB)) == ["desk"]


def test_plural_object_noun_is_caught():
    assert terms(check("Two Office Desks", "", CONFIRMED, VOCAB)) == ["desk"]


def test_other_object_as_modifier_is_fine():
    assert check("Black Office Desk Chair", "Comfortable seat cushion.", CONFIRMED, VOCAB) == []


def test_other_object_after_the_item_is_caught_in_titles():
    # the writer's title on 24 Dec, built from a keyword-stuffed catalog name
    assert terms(check("Office Chair Essentials Desk", "", CONFIRMED, VOCAB)) == ["desk"]


def test_feature_claims_are_caught():
    # the 0.8B writer's description of a plain photo of a gaming chair, 22 Dec 2026
    desc = "The seat is adjustable height and tilt function. Made from durable materials."
    assert terms(check("Black Office Chair", desc, CONFIRMED, VOCAB)) == ["adjustable", "durable", "tilt"]


def test_confirmed_feature_passes():
    confirmed = CONFIRMED | {"Features": "Swivel"}
    assert check("Black Swivel Office Chair", "", confirmed, VOCAB) == []


def test_visible_parts_are_not_claims():
    assert check("Black Office Chair with Headrest and Armrests", "", CONFIRMED, VOCAB) == []


def test_use_claims_are_caught_unless_confirmed():
    from listright.title_check import check
    desc = "Perfect for your home office or gaming setup."
    assert [p.term for p in check("Office Chair - Black", desc, {"Type": "Office Chair", "Color": "Black"}, set())] == ["gaming"]
    assert check("Gaming Chair", "", {"Category": "Gaming Chair"}, set()) == []


def test_the_xwing_is_not_furniture():
    # 28 Dec, live: an X-wing lamp listed in "Desk & Shelf Models" was described as furniture.
    xwing = {"Item": "X-Wing Lamp", "Color": "Silver"}
    assert terms(check("", "It is a versatile piece of furniture for work and storage.", xwing, VOCAB)) == ["furniture"]
    assert check("", "A silver lamp shaped like a starfighter.", xwing, VOCAB) == []
