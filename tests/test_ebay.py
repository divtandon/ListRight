import pytest

from listright import ebay


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    monkeypatch.delenv("EBAY_CLIENT_ID", raising=False)
    monkeypatch.delenv("EBAY_CLIENT_SECRET", raising=False)
    ebay.suggest.cache_clear()
    ebay.aspects.cache_clear()


def test_without_keys_suggestions_come_from_the_saved_category_names():
    names = [c["name"] for c in ebay.suggest("a microwave oven on a counter")]
    assert "Microwaves" in names
    assert ebay.suggest("   ") == ()


def test_our_ten_categories_need_no_keys():
    lamp_id = next(i for i, ours in ebay.ours().items() if ours == "LAMP")
    assert "Color" in ebay.aspects(lamp_id)


def test_other_categories_need_ebay(monkeypatch):
    with pytest.raises(ebay.Unavailable):
        ebay.aspects("112581" if "112581" not in ebay.ours() else "15709")


def test_suggestions_keep_only_leaf_categories(monkeypatch):
    monkeypatch.setattr(ebay, "token", lambda: "t")
    monkeypatch.setattr(ebay, "get", lambda url, token: {"categorySuggestions": [
        {"category": {"categoryId": "1", "categoryName": "Collectibles"}},  # a parent, not a leaf: dropped
        {"category": {"categoryId": "112581", "categoryName": "Lamps"}}]})
    assert [c["id"] for c in ebay.suggest("x-wing lamp")] == ["112581"]
