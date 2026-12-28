from scripts.label_photos import category_of, match_choice, to_original


def test_category_from_filename():
    assert category_of("rug_1.jpg") == "RUG"
    assert category_of("Wall_Art_12.JPG") == "WALL_ART"
    assert category_of("stool_3.jpeg") == "STOOL_SEATING"
    assert category_of("IMG_2041.jpg") is None
    assert category_of("rug.jpg") is None


def test_click_maps_back_to_original_pixels():
    # 4032 px photo shown at 900 px: a click at 450 is pixel 2016 in the original.
    assert to_original(450, 300, 900 / 4032) == (2016, 1344)


def test_answers_match_ebay_values_by_number_or_name():
    choices = ["Accent Chair", "Office Chair"]
    assert match_choice("2", choices) == "Office Chair"
    assert match_choice(" office chair ", choices) == "Office Chair"
    assert match_choice("", choices) == ""          # no clear answer
    assert match_choice("Gaming Chair", choices) is None
    assert match_choice("3", choices) is None
