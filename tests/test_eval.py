from listright.eval import score


def test_score_counts_not_sure_as_unanswered():
    answered, total, acc = score([("CHAIR", "CHAIR"), (None, "SOFA"), ("RUG", "TABLE"), ("LAMP", "LAMP")])
    assert (answered, total) == (3, 4) and acc == 2 / 3


def test_score_all_not_sure():
    assert score([(None, "CHAIR")]) == (0, 1, 0.0)


def test_vlm_baseline_parse_reads_first_json_and_tolerates_junk():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from vlm_baseline import parse
    assert parse('Sure! {"category": "Chair", "color": "Charcoal Black"} hope that helps') == \
        {"category": "chair", "color": "Charcoal Black"}
    assert parse("no json here") == {"category": "", "color": ""}
    assert parse('{"category": "chair", "color": ') == {"category": "", "color": ""}


def test_ci_gate_allows_slack_and_catches_real_drops():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from ci_eval import regressions
    base = {"category_correct": 16, "mask_iou_median": 0.913}
    assert regressions({"category_correct": 15, "mask_iou_median": 0.90}, base) == []  # within slack
    bad = regressions({"category_correct": 14, "mask_iou_median": 0.83}, base)  # the 25 Dec cleanup bug
    assert len(bad) == 2 and bad[1].startswith("mask_iou_median")
