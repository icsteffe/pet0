import pandas as pd

from sunnynui.data import luma
from sunnynui.experiments import run


def visits(n=40):
    t = pd.date_range("2026-11-01", periods=n, freq="7h", tz="UTC")
    times = [x.strftime("%Y-%m-%dT%H:%M:%S.000Z") for x in t]
    times[5] = (t[4] + pd.Timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S.000Z")  # quick return
    return pd.DataFrame(
        {
            "path": [f"data/raw/luma/v{i}/thumbnail.jpg" for i in range(n)],
            "label": ["sunny" if i % 3 else "nui" for i in range(n)],
            "visit_id": [f"v{i}" for i in range(n)],
            "time_utc": times,
            "luma": ["nui"] * n,
        }
    )


def test_quick_returns_share_a_group():
    g = luma.time_groups(visits()["time_utc"])
    assert g[4] == g[5] and g[5] != g[6]


def test_test_split_is_the_most_recent_and_groups_never_cross():
    s = luma.make_splits(visits(), test_share=0.2, n_folds=3)
    test, dev = s[s["split"] == "test"], s[s["split"] == "dev"]
    assert len(test) == 8 and test["time_utc"].min() > dev["time_utc"].max()
    assert set(dev["fold"]) == {0, 1, 2} and (test["fold"] == -1).all()
    assert s.groupby("group")["split"].nunique().max() == 1
    assert dev.groupby("group")["fold"].nunique().max() == 1


def test_luma_metrics_score_the_luma_guess():
    rows = pd.DataFrame(
        {"label": ["sunny", "sunny", "nui", "nui"], "luma": ["nui", "sunny", "nui", "nui"]}
    )
    m = run.luma_metrics(rows)
    assert m["luma_acc"] == 0.75 and m["luma_recall_sunny"] == 0.5 and m["luma_recall_nui"] == 1.0
    assert run.luma_metrics(rows.drop(columns="luma")) == {}


def test_training_set_modes(tmp_path):
    extra = tmp_path / "extra.csv"
    pd.DataFrame(
        {
            "path": ["p1", "p2", "p3"],
            "label": ["sunny", "nui", "together"],
            "split": ["dev", "dev", "together"],
        }
    ).to_csv(extra, index=False)
    own = pd.DataFrame({"path": ["l1"], "label": ["nui"]})
    conf = {"data": {"extra_train": str(extra)}}
    assert run.training_set(conf, own)[0] == ["l1"]
    conf["data"]["train_on"] = "both"
    assert run.training_set(conf, own)[0] == ["l1", "p1", "p2"]
    conf["data"]["train_on"] = "extra"
    paths, labels = run.training_set(conf, own)
    assert paths == ["p1", "p2"] and list(labels) == ["sunny", "nui"]
    conf["data"]["splits"] = "data/splits/luma_v1.csv"
    assert run.name_for({"id": "b06", "method": "embedding", "params": {}, **conf}).startswith(
        "b06-embedding-lumav1-trainextra"
    )
