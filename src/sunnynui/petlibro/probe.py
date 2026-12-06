"""Phase-0 probe: call the read-only candidate endpoints once and describe what comes back.

    uv run python -m sunnynui.petlibro.probe

Prints only the *structure* of each reply (keys, types, list lengths, URL hosts), never values,
and saves redacted copies to ``outputs/petlibro/<name>.json`` (gitignored).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from sunnynui.petlibro.client import Client, PetlibroError, is_secret, redact

OUT = Path("outputs/petlibro")


def schema(obj: Any, indent: int = 0, max_depth: int = 6) -> list[str]:
    """Readable outline of a payload without its values (URLs show only host and path)."""
    pad = "  " * indent
    if indent > max_depth:
        return [f"{pad}..."]
    if isinstance(obj, dict):
        lines = []
        for k, v in obj.items():
            if is_secret(k):
                lines.append(f"{pad}{k}: <secret>")
            elif isinstance(v, (dict, list)):
                lines.append(f"{pad}{k}: {describe(v)}")
                lines += schema(v, indent + 1, max_depth)
            else:
                lines.append(f"{pad}{k}: {describe(v)}")
        return lines
    if isinstance(obj, list) and obj:
        return [f"{pad}[0]: {describe(obj[0])}", *schema(obj[0], indent + 1, max_depth)]
    return []


def describe(v: Any) -> str:
    if isinstance(v, dict):
        return f"dict({len(v)})"
    if isinstance(v, list):
        return f"list[{len(v)}]"
    if isinstance(v, str) and v.startswith(("http://", "https://")):
        u = urlparse(v)
        ext = Path(u.path).suffix or "-"
        return f"URL host={u.netloc} ext={ext} query={'yes' if u.query else 'no'}"
    if isinstance(v, str):
        return f"str({len(v)})"
    return type(v).__name__


def save(name: str, data: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(
        json.dumps(redact(data), indent=2, ensure_ascii=False), encoding="utf-8"
    )


def call(name: str, fn, *args) -> Any:
    print(f"\n=== {name}")
    try:
        data = fn(*args)
    except PetlibroError as e:
        print(f"error: code {e.code}")
        return None
    save(name, data)
    print(f"type: {describe(data)}")
    print("\n".join(schema(data)) or "(empty)")
    return data


def flatten(recs: Any) -> list[dict]:
    """Work records come grouped by day: [{..., "workRecords": [...]}, ...]."""
    if isinstance(recs, dict):
        recs = recs.get("data") or recs.get("list") or [recs]
    out = []
    for day in recs or []:
        out += day.get("workRecords", []) if isinstance(day, dict) else []
    return out


def summarize_records(recs: Any) -> None:
    rows = flatten(recs)
    print(f"\n{len(rows)} work records")
    print("types:", dict(Counter(r.get("type") for r in rows)))
    keys = Counter(k for r in rows for k in r)
    print("keys (count):", dict(keys))
    urls = Counter(
        (k, urlparse(v).netloc)
        for r in rows
        for k, v in r.items()
        if isinstance(v, str) and v.startswith("http")
    )
    print("url fields (key, host):", dict(urls))


def main() -> None:
    c = Client.from_env()
    try:
        c.login()
        luma = next(d for d in c.devices() if d.get("productIdentifier") == "PLLB001")
        sn = luma["deviceSn"]
        end = int(time.time() * 1000)
        start = end - 7 * 24 * 3600 * 1000
        if "--all" in sys.argv:
            pets = call("pets", c.pets) or []
            call("potty_today", c.potty_today, sn)
            call("device_events", c.device_events, sn)
            for i, pet in enumerate(pets if isinstance(pets, list) else []):
                call(f"bathroom_history_pet{i}", c.bathroom_history, sn, pet.get("id"), start, end)
        recs = call("work_records", c.work_records, sn, start, end)
        summarize_records(recs)
    finally:
        c.close()


if __name__ == "__main__":
    main()
