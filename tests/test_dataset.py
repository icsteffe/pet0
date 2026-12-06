import shutil

from sunnynui.data import dataset


def test_scan_reads_class_folders_and_drops_conflicts(photo_root):
    shutil.copy(photo_root / "cat_sunny" / "01.jpg", photo_root / "cat_nui" / "dup.jpg")
    df = dataset.scan(photo_root)
    assert set(df["label"]) == {"sunny", "nui", "together"}
    assert not df["path"].str.endswith("cat_sunny/01.jpg").any()  # labelled twice -> dropped
    assert df["sha1"].is_unique


def test_near_duplicates_share_a_group(photo_root):
    df = dataset.scan(photo_root)
    key = df["path"].map(lambda p: "/".join(p.rsplit("/", 2)[-2:]))
    groups = dict(zip(key, dataset.assign_groups(df), strict=True))
    assert groups["cat_sunny/00.jpg"] == groups["cat_sunny/00_copy.jpg"]
    assert len(set(groups.values())) == len(groups) - 1


def test_splits_never_cut_a_group_and_are_deterministic(photo_root):
    df = dataset.scan(photo_root)
    a, b = dataset.make_splits(df), dataset.make_splits(df)
    assert a.equals(b)
    assert dataset.leak_report(a) == {"dev_test": 0, "folds": 0, "together": 0}
    assert set(a.loc[a["label"] == "together", "split"]) == {"together"}
    assert set(a.loc[a["split"] == "dev", "fold"]) == set(range(dataset.N_FOLDS))
    assert (a.loc[a["split"] != "dev", "fold"] == -1).all()


def test_embedding_links_join_same_session_photos(photo_root):
    import numpy as np

    df = dataset.scan(photo_root)
    rng = np.random.default_rng(1)
    emb = {p: rng.normal(size=16) for p in df["path"]}
    a, b = df["path"].iloc[3], df["path"].iloc[7]  # two different photos
    emb[b] = emb[a] + 0.01 * rng.normal(size=16)  # same session: nearly the same features
    without = dataset.assign_groups(df)
    linked = dataset.assign_groups(df, embeddings=emb, min_sim=0.9)
    assert without[3] != without[7] and linked[3] == linked[7]
    assert len(set(linked)) == len(set(without)) - 1
