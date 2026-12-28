import json

from listright.allowed_values import values
from scripts.fetch_ebay_aspects import simplify


def test_simplify_keeps_values_and_constraints():
    raw = [{"localizedAspectName": "Color",
            "aspectConstraint": {"aspectRequired": True, "aspectMode": "SELECTION_ONLY",
                                 "itemToAspectCardinality": "MULTI"},
            "aspectValues": [{"localizedValue": "Black"}, {"localizedValue": "Beige"}]},
           {"localizedAspectName": "Brand", "aspectConstraint": {"aspectMode": "FREE_TEXT"}}]
    out = simplify(raw)
    assert out["Color"] == {"required": True, "mode": "SELECTION_ONLY", "multi": True,
                            "values": ["Black", "Beige"]}
    assert out["Brand"]["values"] == []


def test_values_lookup(tmp_path):
    (tmp_path / "test_mkt.json").write_text(json.dumps(
        {"CHAIR": {"aspects": {"Color": {"values": ["Black", "Beige"]}}}}))
    assert values("CHAIR", "Color", "test_mkt", tmp_path) == ["Black", "Beige"]
    assert values("CHAIR", "Material", "test_mkt", tmp_path) == []
    assert values("SOFA", "Color", "test_mkt", tmp_path) == []
