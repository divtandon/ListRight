from listright.describe import item_words


def test_item_words_keep_the_item_and_drop_the_scene():
    assert item_words("A bathroom scale sitting on a tiled floor next to a shower.") == "bathroom scale"
    assert item_words("a lamp that is sitting on top of a rug") == "lamp"
    assert item_words("A model of a fighter jet sitting on top of a stand.") == "model of a fighter jet"
    assert item_words("a close up of a metal object on a white surface") == "metal object"
    assert item_words("A ceiling fan in a room with concrete walls.") == "ceiling fan"
    assert item_words("A black and white office chair in a room.") == "black and white office chair"


def test_item_words_fall_back_to_the_caption():
    assert item_words("x-wing lamp") == "x-wing lamp"
    assert item_words("On a table.") == "On a table."   # nothing before the scene words
