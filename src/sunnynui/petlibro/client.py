"""Read-only client for the unofficial Petlibro cloud API (phase 0).

The only place that knows the Petlibro API (CLAUDE.md rule 6). Reverse-engineered from the
Home Assistant integration https://github.com/jjjonesjr33/petlibro (``api.py`` on branch ``dev``).

Hard rules: no device commands, no settings changes. This module only *reads*; writing cat
reassignments will live in ``writer.py`` behind a dry-run flag. Never log tokens, emails or serials:
use ``redact()`` before printing any payload.

    uv run python -m sunnynui.petlibro.client      # login + list devices (redacted)
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx

BASE_URLS = {"US": "https://api.us.petlibro.com"}
# There is no EU server: EU accounts log in at the US host (community thread, see CLAUDE.md).
BASE_URLS["EU"] = BASE_URLS["US"]
APP_SN = "c35772530d1041699c87fe62348507a8"  # app id the official Android app sends
APP_VERSION = "1.3.45"
MIN_INTERVAL = 1.0  # seconds between requests: keep the load on Petlibro low

SECRET_KEYS = {
    "token",
    "refreshtoken",
    "email",
    "password",
    "phone",
    "mobile",
    "devicesn",
    "sn",
    "mac",
    "wifissid",
    "ssid",
    "ip",
    "userid",
    "memberid",
    "openid",
    "unionid",
    "nickname",
    "address",
    "tutkuid",
    "cameraid",
    "p2pid",
    "licenseid",
    "deviceid",
    "bindcode",
    "wifiname",
    "uid",
    "secret",
    "accesskey",
    "signature",
}


# Any key containing one of these is redacted too (cameraAuthInfo, p2pLicense, accessToken...).
SECRET_PARTS = (
    "token",
    "secret",
    "password",
    "auth",
    "licen",
    "key",
    "signature",
    "cameraid",
    "p2p",
    "uid",
    "email",
    "phone",
    "mac",
)


def is_secret(key: str) -> bool:
    k = key.lower().replace("_", "")
    return k in SECRET_KEYS or any(part in k for part in SECRET_PARTS)


class PetlibroError(RuntimeError):
    def __init__(self, path: str, code: Any, msg: Any):
        super().__init__(f"{path}: code {code} {msg}")
        self.code = code


def hash_password(password: str) -> str:
    return hashlib.md5(password.encode("utf-8")).hexdigest()  # noqa: S324 (the API wants MD5)


def redact(obj: Any) -> Any:
    """Copy of a payload with secrets, serials and personal fields replaced by ``"<redacted>"``.

    URLs keep host and path but lose their query string (signed URLs carry credentials there).
    """
    if isinstance(obj, dict):
        return {k: "<redacted>" if is_secret(k) else redact(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    if isinstance(obj, str) and obj.startswith(("http://", "https://")) and "?" in obj:
        return obj.split("?", 1)[0] + "?<redacted>"
    return obj


class Client:
    def __init__(
        self,
        email: str,
        password: str,
        region: str = "US",
        timezone: str = "Europe/Zurich",
        transport: httpx.BaseTransport | None = None,
    ):
        self._email = email
        self._password_md5 = hash_password(password)
        self._region = region.upper()
        self._timezone = timezone
        self._token: str | None = None
        self._last = 0.0
        self._http = httpx.Client(
            base_url=BASE_URLS[self._region],
            timeout=20,
            transport=transport,
            headers={
                "source": "ANDROID",
                "language": "EN",
                "timezone": timezone,
                "version": APP_VERSION,
                "Content-Type": "application/json",
            },
        )

    @classmethod
    def from_env(cls, env_file: Path = Path(".env"), **kwargs) -> Client:
        from dotenv import dotenv_values

        env = dotenv_values(env_file)
        missing = [k for k in ("PETLIBRO_EMAIL", "PETLIBRO_PASSWORD") if not env.get(k)]
        if missing:
            raise RuntimeError(f"missing in {env_file}: {', '.join(missing)}")
        return cls(
            env["PETLIBRO_EMAIL"],
            env["PETLIBRO_PASSWORD"],
            env.get("PETLIBRO_REGION") or "US",
            **kwargs,
        )

    def _post(
        self,
        path: str,
        body: dict | None = None,
        retry_login: bool = True,
        headers: dict | None = None,
    ) -> Any:
        wait = MIN_INTERVAL - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        extra = {**(headers or {}), **({"token": self._token} if self._token else {})}
        resp = self._http.post(path, json=body or {}, headers=extra)
        self._last = time.monotonic()
        resp.raise_for_status()
        data = resp.json()
        code = data.get("code")
        if code == 1009 and retry_login and path != "/member/auth/login":  # NOT_YET_LOGIN
            self.login()
            return self._post(path, body, retry_login=False, headers=headers)
        if code != 0:
            raise PetlibroError(path, code, data.get("msg"))
        return data.get("data")

    def login(self) -> None:
        data = self._post(
            "/member/auth/login",
            {
                "appId": 1,
                "appSn": APP_SN,
                "country": self._region,
                "email": self._email,
                "password": self._password_md5,
                "phoneBrand": "",
                "phoneSystemVersion": "",
                "timezone": self._timezone,
                "thirdId": None,
                "type": None,
            },
        )
        self._token = data["token"]

    # --- read-only endpoints ------------------------------------------------------------
    def devices(self) -> list[dict]:
        return self._post("/device/device/list", {}) or []

    def pets(self) -> list[dict]:
        data = self._post("/member/pet/list", {}) or {}
        return data.get("petList", data) if isinstance(data, dict) else data

    def device_events(self, device_id: str) -> Any:
        return self._post("/data/event/deviceEventsV2", {"id": device_id})

    def work_records(
        self, device_sn: str, start_ms: int, end_ms: int, size: int = 25, types: list | None = None
    ) -> Any:
        """Per-event work records (visits for the Luma?), grouped by day; may carry
        ``thumbnailSignedUrl``. Source: jls5177/petlibro branch wip/scout-vision."""
        body = {"deviceSn": device_sn, "startTime": start_ms, "endTime": end_ms, "size": size}
        if types:
            body["type"] = types
        return self._post("/device/workRecord/list", body)

    def luma_sn(self) -> str:
        """Serial of the (first) Luma litter box. Keep it out of logs."""
        from sunnynui.petlibro.models import LUMA

        for d in self.devices():
            if d.get("productIdentifier") == LUMA:
                return d["deviceSn"]
        raise RuntimeError("no Luma (PLLB001) on this account")

    def visits(self, device_sn: str, start_ms: int, end_ms: int) -> list:
        """Litter-box visits in a time window. The API returns only the newest 100 records
        (all types; its type filter is ignored), so keep windows short (one day)."""
        from sunnynui.petlibro.models import visits_from_work_records

        return visits_from_work_records(self.work_records(device_sn, start_ms, end_ms, size=100))

    def potty_today(self, device_sn: str) -> Any:
        return self._post("/data/pet/potty/today", {"deviceSn": device_sn})

    def bathroom_history(self, device_sn: str, pet_id: Any, start_ms: int, end_ms: int) -> Any:
        return self._post(
            "/data/petCare/bathroom/history",
            {
                "deviceSn": device_sn,
                "petId": pet_id,
                "startTime": start_ms,
                "endTime": end_ms,
                "dimensionParam": 1,
            },
            headers={"timezone": "UTC"},
        )

    def close(self) -> None:
        self._http.close()


def main() -> None:
    client = Client.from_env()
    try:
        client.login()
        print("login ok (token received, not shown)")
        devices = client.devices()
        print(f"{len(devices)} device(s):")
        for d in devices:
            print(
                f"  - productIdentifier={d.get('productIdentifier')} "
                f"productName={d.get('productName')!r} online={d.get('online')}"
            )
        out = Path("outputs/petlibro")
        out.mkdir(parents=True, exist_ok=True)
        (out / "devices_redacted.json").write_text(
            json.dumps(redact(devices), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"-> {out / 'devices_redacted.json'} (redacted)")
    finally:
        client.close()


if __name__ == "__main__":
    main()
