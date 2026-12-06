"""Petlibro client tests. Every request goes to a mock transport; nothing hits the real API."""

import json

import httpx
import pytest

from sunnynui.petlibro import client as pl


def mock_api(calls: list):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        calls.append((request.url.path, dict(request.headers), body))
        if request.url.path == "/member/auth/login":
            return httpx.Response(200, json={"code": 0, "data": {"token": "T0KEN"}})
        if request.headers.get("token") != "T0KEN":
            return httpx.Response(200, json={"code": 1009, "msg": "NOT_YET_LOGIN"})
        if request.url.path == "/device/device/list":
            return httpx.Response(
                200, json={"code": 0, "data": [{"productIdentifier": "PLLB001", "deviceSn": "X"}]}
            )
        return httpx.Response(200, json={"code": 1, "msg": "unknown"})

    return httpx.MockTransport(handler)


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch):
    monkeypatch.setattr(pl, "MIN_INTERVAL", 0.0)


def test_login_sends_md5_password_and_uses_the_token():
    calls = []
    c = pl.Client("me@example.com", "secret", region="EU", transport=mock_api(calls))
    c.login()
    devices = c.devices()
    assert devices[0]["productIdentifier"] == "PLLB001"
    path, headers, body = calls[0]
    assert path == "/member/auth/login"
    assert body["password"] == pl.hash_password("secret") != "secret"
    assert body["country"] == "EU" and headers["source"] == "ANDROID"
    assert calls[1][1]["token"] == "T0KEN"


def test_expired_token_triggers_one_relogin():
    calls = []
    c = pl.Client("me@example.com", "secret", transport=mock_api(calls))
    assert c.devices()[0]["productIdentifier"] == "PLLB001"  # 1009 -> login -> retry
    assert [p for p, _, _ in calls] == [
        "/device/device/list",
        "/member/auth/login",
        "/device/device/list",
    ]


def test_api_error_raises():
    c = pl.Client("me@example.com", "secret", transport=mock_api([]))
    c.login()
    with pytest.raises(pl.PetlibroError):
        c.pets()


def test_redact_hides_secrets_ids_and_url_queries():
    payload = {
        "deviceSn": "SN1",
        "cameraId": "CAM",
        "cameraAuthInfo": "AUTH",
        "accessToken": "T",
        "name": "Luma",
        "records": [{"imageUrl": "https://oss.example.com/a.jpg?Expires=1&Signature=s"}],
    }
    out = pl.redact(payload)
    assert out["name"] == "Luma"
    for k in ("deviceSn", "cameraId", "cameraAuthInfo", "accessToken"):
        assert out[k] == "<redacted>"
    assert out["records"][0]["imageUrl"] == "https://oss.example.com/a.jpg?<redacted>"
    assert payload["deviceSn"] == "SN1"  # input untouched


def potty(
    i: int, pet: str | None = "Sunny", url: str | None = "https://s3.example.com/t.jpg?sig=1"
):
    return {
        "id": f"v{i}",
        "type": "POTTY_RECORD",
        "recordTime": 1_765_000_000_000 + i,
        "petId": 7 if pet else None,
        "petName": pet,
        "duration": 60,
        "videoId": f"vid{i}",
        "thumbnailSignedUrl": url,
        "deviceSn": "SN",
    }


def test_visits_keep_only_potty_records():
    from sunnynui.petlibro.models import visits_from_work_records

    days = [
        {
            "recordTime": "2026-12-06",
            "workRecords": [potty(1), {"id": "x", "type": "CLEAN_RECORD"}],
        },
        {"recordTime": "2026-12-05", "workRecords": [potty(2, pet=None)]},
    ]
    visits = visits_from_work_records(days)
    assert [v.id for v in visits] == ["v1", "v2"]
    assert visits[0].pet_name == "Sunny" and visits[1].pet_id is None
    assert visits_from_work_records({"data": days})[0].id == "v1"


def test_sync_downloads_new_thumbnails_and_skips_known(tmp_path, monkeypatch):
    from sunnynui.data import sync as sync_mod
    from sunnynui.petlibro.models import visits_from_work_records

    class FakeClient:
        def login(self):
            pass

        def luma_sn(self):
            return "SN"

        def visits(self, sn, start, end):
            return visits_from_work_records([{"workRecords": [potty(1), potty(2, pet="Nui")]}])

    monkeypatch.setattr(sync_mod, "API_PAUSE", 0.0)
    monkeypatch.setattr(sync_mod.time, "sleep", lambda s: None)
    got = []

    def fake_download(url, dest):
        got.append(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if "v2" in str(dest):
            return "expired"
        dest.write_bytes(b"jpg")
        return "ok"

    monkeypatch.setattr(sync_mod, "download", fake_download)
    index = sync_mod.sync(1, root=tmp_path, client=FakeClient())
    assert sorted(index["luma_label"]) == ["nui", "sunny"]
    assert (tmp_path / "v1" / "thumbnail.jpg").exists() and len(got) == 2
    assert sorted(index["thumbnail"]) == ["expired", "v1/thumbnail.jpg"]
    sync_mod.sync(1, root=tmp_path, client=FakeClient())  # second run: nothing new, no retry
    assert len(got) == 2
    assert "SN" not in (tmp_path / "visits.csv").read_text()


def test_days_since_last_covers_the_newest_visit():
    import pandas as pd

    from sunnynui.data.sync import MAX_DAYS, days_since_last

    now = pd.Timestamp("2026-12-10T12:00:00Z").value // 1_000_000
    idx = pd.DataFrame({"time_utc": ["2026-12-01T08:00:00.000Z", "2026-12-06T07:17:00.123Z"]})
    assert days_since_last(idx, now) == 6  # 4 full days + 2 overlap
    assert days_since_last(pd.DataFrame(columns=["time_utc"]), now) == MAX_DAYS
