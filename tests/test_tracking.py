from sunnynui import tracking


def test_run_name_formats_params():
    name = tracking.run_name("a02", "sift-bovw", params=[("k", 256), ("C", 1.0), ("lr", 0.0001)])
    assert name == "a02-sift-bovw-k256-C1.00-lr1.00e-04"


def test_settings_map_project_keys_from_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("WANDB_API=secret\nWANDB_TEAM=team\nWANDB_PROJECT=proj\nWANDB_NAME=me\n")
    s = tracking.settings(env, environ={})
    assert s == {"api_key": "secret", "entity": "team", "project": "proj"}


def test_exported_variables_take_precedence(tmp_path):
    env = tmp_path / ".env"
    env.write_text("WANDB_API=file\nWANDB_TEAM=file-team\n")
    s = tracking.settings(env, environ={"WANDB_API_KEY": "exp", "WANDB_ENTITY": "exp-team"})
    assert s["api_key"] == "exp" and s["entity"] == "exp-team"


def test_init_never_puts_the_key_in_the_config(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("WANDB_API=supersecret\nWANDB_TEAM=t\nWANDB_PROJECT=p\n")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_NAME", raising=False)
    run = tracking.init("a01", {"x": 1}, name="n", mode="disabled", env_file=env)
    assert "supersecret" not in repr(dict(run.config))
    run.finish()
