import pytest

from listright import pipeline

TABLE = {
    "_source": "test",
    "CHAIR": {"aspects": {
        "Color": {"values": ["Black", "Gray"]},
        "Brand": {"values": ["Durable", "Tilt"]},          # eBay's brand list has plain words
        "Energy Star": {"values": ["A"]},                  # too short to be a reliable fact word
    }},
    "WALL_ART": {"aspects": {"Subject": {"values": ["Design"]}}},
}


def test_fact_vocabulary_is_per_category_without_brand_lists(monkeypatch):
    rows = [{"brand": "Pinzon by Amazon", "color": "Hunter", "material": "Polyester", "style": "unknown"}]
    monkeypatch.setattr(pipeline, "load_catalog", lambda: (rows, None))
    vocab = pipeline.fact_vocabulary(TABLE["CHAIR"]["aspects"])
    assert {"Black", "Gray", "Hunter", "Polyester", "Pinzon", "Amazon"} <= vocab
    assert not vocab & {"Durable", "Tilt", "A", "Design", "unknown"}


def test_write_title_only_accepts_ebay_values(monkeypatch):
    import pytest
    monkeypatch.setattr(pipeline, "choices", lambda market=None: {"CHAIR": {"Color": ["Black", "White"]}})
    monkeypatch.setattr(pipeline, "fact_vocabulary", lambda aspects, rows=None: set())
    monkeypatch.setattr(pipeline.allowed_values, "load", lambda market: TABLE)
    monkeypatch.setattr(pipeline, "write", lambda confirmed, matches, vocab: confirmed)

    assert pipeline.write_title("CHAIR", {"Color": "Black"}, []) == {"Category": "Chair", "Color": "Black"}
    with pytest.raises(ValueError, match="Charcoal"):
        pipeline.write_title("CHAIR", {"Color": "Charcoal"}, [])
    with pytest.raises(ValueError, match="Material"):
        pipeline.write_title("CHAIR", {"Material": "Black"}, [])  # right value, wrong aspect
    with pytest.raises(ValueError, match="unknown category"):
        pipeline.write_title("BOAT", {}, [])


def test_fact_vocabulary_uses_given_rows_instead_of_files(monkeypatch):
    def no_files():
        raise AssertionError("must not read catalog.csv when rows are given")
    monkeypatch.setattr(pipeline, "load_catalog", no_files)
    rows = [{"brand": "Rivet", "color": "Teal", "material": "", "style": ""}]
    vocab = pipeline.fact_vocabulary(TABLE["CHAIR"]["aspects"], rows)
    assert {"Rivet", "Teal"} <= vocab


def test_proper_names_are_words_never_written_lowercase():
    rows = [{"item_id": "1", "item_name": "Decatur Wingback Chair", "bullets": "A wingback chair."},
            {"item_id": "2", "item_name": "Decatur Modern Sofa", "bullets": "Modern look, modern lines."}]
    names = pipeline.proper_names(rows)
    assert "decatur" in names                  # only ever capitalized: a product-line name
    assert not names & {"wingback", "modern", "chair"}  # also written lowercase: plain words


def stub_models(monkeypatch, img, category):
    import numpy as np
    from listright import ebay
    from listright.pick_details import Pick
    monkeypatch.setattr(pipeline, "cut_out_options",
                        lambda image, x, y, choice=None, more=(): (img, np.ones(img.shape[:2], bool), [(0, img)], choice or 0))
    monkeypatch.setattr(pipeline, "check_photo", lambda image, mask: [])
    monkeypatch.setattr(pipeline, "image_vector", lambda pil: np.zeros(768))
    monkeypatch.setattr(pipeline, "caption", lambda pil: "a lamp on a stand")
    asked = []
    monkeypatch.setattr(ebay, "suggest", lambda text: asked.append(text) or (
        {"id": "1", "name": "Lamps", "path": "Home > Lamps"}, {"id": "2", "name": "Models", "path": "Toys > Models"}))
    monkeypatch.setattr(pipeline, "pick_category", lambda vec: category)
    monkeypatch.setattr(pipeline, "pick_aspect", lambda vec, cat, aspect, values: Pick(None, 0.0, 0.0, None))
    return asked


def match(sim):
    from listright.retrieve import Match
    return lambda vec, k, category: [Match(*[""] * 9, similarity=sim)]


def test_run_times_every_step(monkeypatch):
    import numpy as np
    from listright.pick_details import Pick
    img = np.zeros((40, 40, 3), np.uint8)
    stub_models(monkeypatch, img, Pick(None, 0.0, 0.0, None))
    timings = {}
    pipeline.run(img, 1, 1, search=lambda vec, k, category: [], write_draft=False, timings=timings)
    assert set(timings) == {"cutout", "checks", "embed", "caption", "scope", "pick_category", "suggest", "search"}
    assert all(isinstance(v, int) and v >= 0 for v in timings.values())


def test_captions_become_ebay_suggestions_with_our_sure_category_first(monkeypatch):
    import numpy as np
    from listright.pick_details import Pick
    img = np.zeros((40, 40, 3), np.uint8)
    asked = stub_models(monkeypatch, img, Pick("CHAIR", 0.9, 0.5, "SOFA"))
    r = pipeline.run(img, 1, 1, search=match(pipeline.MIN_CATALOG_SIMILARITY + 0.01), write_draft=False)
    assert r.caption == "a lamp on a stand"
    assert asked == ["lamp", "lamp"]  # eBay gets the item's words, not the scene around it
    assert [c["id"] for c in r.suggestions] == [pipeline.ebay_id("CHAIR"), "1", "2"]  # duplicates dropped, 3 at most
    assert len(r.vector) == 768


def test_far_from_every_catalog_item_the_trained_category_is_not_put_first(monkeypatch):
    import numpy as np
    from listright.pick_details import Pick
    img = np.zeros((40, 40, 3), np.uint8)
    stub_models(monkeypatch, img, Pick("CHAIR", 0.9, 0.5, "SOFA"))
    far = pipeline.run(img, 1, 1, search=match(pipeline.MIN_CATALOG_SIMILARITY - 0.01), write_draft=False)
    assert far.problems == [] and far.category.value is None and far.details == {}
    assert [c["id"] for c in far.suggestions] == ["1", "2"]


LAMPS = "112581"  # one of our 10 (LAMP)
FAN = "176937"    # any other leaf category


def fake_aspects(category_id):
    return {"Brand": {"required": True, "values": ["Unbranded", "Durable"]},
            "Type": {"required": True, "values": ["Desk Lamp", "Floor Lamp"]},
            "Department": {"required": True, "values": ["Adults", "Kids"]},
            "Color": {"required": False, "values": ["Black", "Gray"]},
            "Lumens": {"required": False, "values": []}}


def test_write_for_any_category_checks_every_detail_against_ebay(monkeypatch):
    from listright import ebay
    monkeypatch.setattr(ebay, "aspects", fake_aspects)
    monkeypatch.setattr(ebay, "categories", lambda: {FAN: {"id": FAN, "name": "Ceiling Fans", "path": "Home > Ceiling Fans"},
                                                     LAMPS: {"id": LAMPS, "name": "Lamps", "path": "Home > Lamps"}})
    monkeypatch.setattr(pipeline, "fact_vocabulary", lambda aspects, rows=None: set())
    monkeypatch.setattr(pipeline, "write", lambda confirmed, examples, vocab: (confirmed, examples))
    from listright.retrieve import Match
    lamp = Match("B1", "LAMP", "Floor lamp", "", "", "", "", "", "", 0.9)

    confirmed, examples = pipeline.write_for(FAN, {"Brand": "Hunter", "Color": "Gray"}, [lamp])
    assert confirmed == {"Category": "Ceiling Fans", "Brand": "Hunter", "Color": "Gray"}  # Brand is typed
    assert examples == []                                                               # no furniture wording for a fan
    confirmed, examples = pipeline.write_for(LAMPS, {}, [lamp])
    assert confirmed == {"Category": "Lamp"} and examples == [lamp]
    # The seller's words say what it is outside our 10; our 10 keep the measured formula.
    confirmed, _ = pipeline.write_for(FAN, {"Color": "Gray"}, [], item="  hunter ceiling fan ")
    assert confirmed == {"Item": "Hunter Ceiling Fan", "Color": "Gray"}
    confirmed, _ = pipeline.write_for(LAMPS, {}, [lamp], item="x-wing lamp")
    assert confirmed == {"Category": "Lamp"}

    for bad in ({"Color": "Charcoal"}, {"Finish": "Matte"}):
        with pytest.raises(ValueError):
            pipeline.write_for(FAN, bad, [])
    with pytest.raises(ValueError):
        pipeline.write_for("999999999", {}, [])


def test_details_for_says_sure_only_where_it_was_measured(monkeypatch):
    import numpy as np
    from listright import ebay
    from listright.pick_details import Pick
    monkeypatch.setattr(ebay, "aspects", fake_aspects)
    monkeypatch.setattr(ebay, "categories", lambda: {FAN: {"id": FAN, "name": "Ceiling Fans", "path": "Home > Ceiling Fans"},
                                                     LAMPS: {"id": LAMPS, "name": "Lamps", "path": "Home > Lamps"}})
    monkeypatch.setattr(pipeline, "pick_aspect", lambda vec, cat, aspect, values: Pick(values[0], 0.9, 0.5, values[1],
                                                                                         values[0], values[:2]))
    fan = pipeline.details_for(FAN, np.zeros(768))
    rows = {r["name"]: r for r in fan["rows"]}
    assert list(rows) == ["Brand", "Type", "Department", "Color"]   # required first, then the shown ones
    assert rows["Brand"]["values"] == [] and rows["Brand"]["pick"] is None  # typed, never picked
    assert rows["Color"]["pick"].value is None and rows["Color"]["pick"].likely == "Black"  # not ours: Check at most
    assert rows["Type"]["pick"].value is None and rows["Type"]["pick"].likely is not None  # Type too
    assert rows["Department"]["pick"].value is None and rows["Department"]["pick"].likely is None
    assert rows["Department"]["pick"].options == ["Adults", "Kids"]
    assert fan["more"] == ["Lumens"]

    lamp = {r["name"]: r for r in pipeline.details_for(LAMPS, np.zeros(768))["rows"]}
    assert lamp["Color"]["pick"].value == "Black"  # our category: the calibrated answer stands
