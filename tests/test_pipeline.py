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
    vocab = pipeline.fact_vocabulary(TABLE, "CHAIR")
    assert {"Black", "Gray", "Hunter", "Polyester", "Pinzon", "Amazon"} <= vocab
    assert not vocab & {"Durable", "Tilt", "A", "Design", "unknown"}


def test_write_title_only_accepts_ebay_values(monkeypatch):
    import pytest
    monkeypatch.setattr(pipeline, "choices", lambda market=None: {"CHAIR": {"Color": ["Black", "White"]}})
    monkeypatch.setattr(pipeline, "fact_vocabulary", lambda table, category, rows=None: set())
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
    vocab = pipeline.fact_vocabulary(TABLE, "CHAIR", rows)
    assert {"Rivet", "Teal"} <= vocab


def test_proper_names_are_words_never_written_lowercase():
    rows = [{"item_id": "1", "item_name": "Decatur Wingback Chair", "bullets": "A wingback chair."},
            {"item_id": "2", "item_name": "Decatur Modern Sofa", "bullets": "Modern look, modern lines."}]
    names = pipeline.proper_names(rows)
    assert "decatur" in names                  # only ever capitalized: a product-line name
    assert not names & {"wingback", "modern", "chair"}  # also written lowercase: plain words


def test_run_times_every_step(monkeypatch):
    import numpy as np
    from listright.pick_details import Pick
    img = np.zeros((40, 40, 3), np.uint8)
    monkeypatch.setattr(pipeline, "cut_out", lambda image, x, y: (img, np.ones((40, 40), bool)))
    monkeypatch.setattr(pipeline, "check_photo", lambda image, mask: [])
    monkeypatch.setattr(pipeline, "image_vector", lambda pil: np.zeros(768))
    monkeypatch.setattr(pipeline, "pick_category", lambda vec: Pick(None, 0.0, 0.0, None))
    timings = {}
    pipeline.run(img, 1, 1, search=lambda vec, k, category: [], write_draft=False, timings=timings)
    assert set(timings) == {"cutout", "checks", "embed", "scope", "pick_category", "search"}  # not sure: no details
    assert all(isinstance(v, int) and v >= 0 for v in timings.values())


def test_a_photo_far_from_every_catalog_item_is_flagged_and_not_guessed(monkeypatch):
    import numpy as np
    from listright.pick_details import Pick
    from listright.retrieve import Match
    img = np.zeros((40, 40, 3), np.uint8)
    monkeypatch.setattr(pipeline, "cut_out", lambda image, x, y: (img, np.ones((40, 40), bool)))
    monkeypatch.setattr(pipeline, "check_photo", lambda image, mask: [])
    monkeypatch.setattr(pipeline, "image_vector", lambda pil: np.zeros(768))
    monkeypatch.setattr(pipeline, "pick_category", lambda vec: Pick("CHAIR", 0.9, 0.5, "SOFA"))
    monkeypatch.setattr(pipeline, "pick_aspect", lambda vec, cat, aspect, values: Pick(None, 0.0, 0.0, None))

    def search(sim):
        return lambda vec, k, category: [Match(*[""] * 9, similarity=sim)]

    far = pipeline.run(img, 1, 1, search=search(pipeline.MIN_CATALOG_SIMILARITY - 0.01), write_draft=False)
    assert [p.code for p in far.problems] == ["not_home_item"]
    assert far.category.value is None and far.category.guess is None and far.details == {}

    near = pipeline.run(img, 1, 1, search=search(pipeline.MIN_CATALOG_SIMILARITY + 0.01), write_draft=False)
    assert near.problems == [] and near.category.value == "CHAIR"
