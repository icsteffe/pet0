import yaml

from sunnynui.data import dataset
from sunnynui.experiments import methods, run


def test_config_overrides_parse_as_yaml(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"id": "a01", "method": "color_hist", "params": {"C": 1.0}}))
    conf = run.load_config(cfg, ["C=10", "bins=[4,4,4]", "space=lab"])
    assert conf["params"] == {"C": 10, "bins": [4, 4, 4], "space": "lab"}
    assert run.name_for(conf) == "a01-color-hist-C10-bins4x4x4-spacelab"


def test_end_to_end_cv_and_final_on_fake_photos(photo_root, tmp_path, monkeypatch):
    monkeypatch.setattr(methods, "CACHE", tmp_path / "cache")
    splits = dataset.make_splits(dataset.scan(photo_root))
    conf = {"id": "a01", "method": "color_hist", "params": {"bins": [4, 4, 4]}}
    per_fold, oof = run.cross_validate(conf, splits, log=lambda *a: None)
    assert len(per_fold) == dataset.N_FOLDS
    assert len(oof) == (splits["split"] == "dev").sum()
    assert oof["p_sunny"].between(0, 1).all()
    assert list((tmp_path / "cache").glob("*.npz"))  # features were cached
    test_m, _ = run.final_test(conf, splits)
    assert test_m["acc"] >= 0.5  # the fake cats differ clearly in colour


def test_unknown_method_is_an_error():
    try:
        methods.build("nope", {})
    except ValueError as e:
        assert "known" in str(e)
    else:
        raise AssertionError


def test_embedding_method_runs_offline(photo_root, tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("timm")
    monkeypatch.setattr(methods, "CACHE", tmp_path / "cache")
    monkeypatch.setenv("PETS_DEVICE", "cpu")
    splits = dataset.make_splits(dataset.scan(photo_root))
    params = {"backbone": "resnet18", "pretrained": False, "max_side": 64}
    conf = {"id": "b01", "method": "embedding", "params": params}
    per_fold, oof = run.cross_validate(conf, splits, log=lambda *a: None)
    assert len(per_fold) == dataset.N_FOLDS and oof["p_sunny"].between(0, 1).all()


def test_sift_bovw_learns_vocabulary_per_fold(photo_root, tmp_path, monkeypatch):
    monkeypatch.setattr(methods, "CACHE", tmp_path / "cache")
    splits = dataset.make_splits(dataset.scan(photo_root))
    params = {"detector": "dense", "step": 8, "k": 8, "max_side": 64}
    conf = {"id": "a02", "method": "sift_bovw", "params": params}
    per_fold, oof = run.cross_validate(conf, splits, log=lambda *a: None)
    assert len(per_fold) == dataset.N_FOLDS and oof["p_sunny"].between(0, 1).all()
    assert list((tmp_path / "cache").glob("sift-*.pkl"))
