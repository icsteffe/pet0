import csv

import pytest

from sunnynui.data.label_visits import VisitStore


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "luma"
    for vid in ("a", "b"):
        (root / vid).mkdir(parents=True)
        (root / vid / "thumbnail.jpg").write_bytes(b"jpg")
    (root / "visits.csv").write_text(
        "visit_id,time_utc,luma_label,duration_s,thumbnail\n"
        "b,2026-12-02T00:00:00.000Z,nui,60,b/thumbnail.jpg\n"
        "a,2026-12-01T00:00:00.000Z,sunny,30,a/thumbnail.jpg\n"
        "c,2026-11-01T00:00:00.000Z,sunny,30,expired\n"
    )
    return VisitStore(root, tmp_path / "labels" / "visits.csv", "tester")


def test_only_visits_with_pictures_oldest_first(store):
    assert store.ids() == ["a", "b"]
    with pytest.raises(KeyError):
        store.image("c")


def test_labels_are_written_per_visit_and_can_be_cleared(store):
    store.set_label("a", "sunny")
    store.set_label("b", "unknown")
    store.set_label("a", "nui")  # relabel replaces, no duplicate row
    rows = list(csv.DictReader(store.labels_file.open(encoding="utf-8")))
    assert [(r["visit_id"], r["cat"], r["labelled_by"]) for r in rows] == [
        ("a", "nui", "tester"),
        ("b", "unknown", "tester"),
    ]
    store.set_label("b", None)
    assert set(store.labels()) == {"a"}
    snap = store.snapshot()
    assert snap["counts"] == {"sunny": 0, "nui": 1, "unknown": 0}
    assert snap["items"][0]["luma"] == "sunny"  # Luma's guess is shipped, the UI hides it


def test_rejects_unknown_labels_and_visits(store):
    with pytest.raises(ValueError):
        store.set_label("a", "together")
    with pytest.raises(KeyError):
        store.set_label("zzz", "sunny")
