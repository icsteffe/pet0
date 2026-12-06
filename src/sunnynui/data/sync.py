"""Pull Luma visits and their thumbnails (read-only).

    uv run python -m sunnynui.data.sync                  # everything new since the last run
    uv run python -m sunnynui.data.sync --since 7d       # fixed window
    uv run python -m sunnynui.data.sync --since 110d     # full backfill

Walks backwards one day at a time (the API returns at most the newest 100 records per request),
downloads each new visit's thumbnail to ``data/raw/luma/<visit_id>/thumbnail.jpg`` and keeps an
index ``data/raw/luma/visits.csv``. ``luma_label`` is the Luma's own recognition: untrusted, never
ground truth. Visits already in the index are skipped. Signed links expire, so images are fetched
right away. The cloud deletes pictures about 30 days after a visit (S3 ``NoSuchKey``), while
the records stay for about 100 days: run this at least every two weeks. Expired pictures are
marked ``expired`` and not requested again.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import httpx
import pandas as pd

from sunnynui.petlibro.client import Client

ROOT = Path("data/raw/luma")
INDEX = ROOT / "visits.csv"
DAY_MS = 86_400_000
API_PAUSE = 2.0  # seconds between API requests (on top of the client's own throttle)
COLUMNS = [
    "visit_id",
    "time_utc",
    "luma_pet_id",
    "luma_label",
    "duration_s",
    "video_id",
    "video_state",
    "thumbnail",
]


def parse_since(text: str) -> int:
    if not text.endswith("d") or not text[:-1].isdigit():
        raise argparse.ArgumentTypeError("use <days>d, e.g. 7d")
    return int(text[:-1])


MAX_DAYS = 110  # visit records reach back about this far


def days_since_last(index: pd.DataFrame, now_ms: int | None = None) -> int:
    """Days to walk back so the newest known visit is covered again (+1 day overlap)."""
    if index.empty:
        return MAX_DAYS
    now = (
        pd.Timestamp.now(tz="UTC") if now_ms is None else pd.Timestamp(now_ms, unit="ms", tz="UTC")
    )
    newest = pd.to_datetime(index["time_utc"], format="ISO8601", utc=True).max()
    return int(min(MAX_DAYS, max(1, (now - newest).days + 2)))


def load_index(path: Path = INDEX) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, dtype={"visit_id": str, "video_id": str})
    return pd.DataFrame(columns=COLUMNS)


def download(url: str, dest: Path) -> str:
    """``"ok"``, ``"expired"`` (S3 deleted the picture, ~30 days after the visit) or ``"error"``."""
    try:
        r = httpx.get(url, timeout=30, follow_redirects=False)
    except httpx.HTTPError as e:
        print(f"  thumbnail failed ({type(e).__name__}); will retry on the next run")
        return "error"
    if r.status_code == 404 and b"NoSuchKey" in r.content:
        return "expired"
    if r.status_code != 200:
        print(f"  thumbnail failed (HTTP {r.status_code}); will retry on the next run")
        return "error"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    return "ok"


def sync(days: int, root: Path = ROOT, client: Client | None = None) -> pd.DataFrame:
    index_path = root / "visits.csv"
    index = load_index(index_path)
    have = set(index.loc[index["thumbnail"].fillna("") != "", "visit_id"])  # file or "expired"
    own = client is None
    client = client or Client.from_env()
    rows = []
    try:
        client.login()
        sn = client.luma_sn()
        end = int(time.time() * 1000)
        for d in range(days):
            hi = end - d * DAY_MS
            visits = client.visits(sn, hi - DAY_MS, hi)
            new = [v for v in visits if v.id not in have]
            for v in new:
                thumb = ""
                if v.thumbnail_url:
                    status = download(v.thumbnail_url, root / v.id / "thumbnail.jpg")
                    thumb = {"ok": f"{v.id}/thumbnail.jpg", "expired": "expired"}.get(status, "")
                    time.sleep(0.3)
                rows.append(
                    {
                        "visit_id": v.id,
                        "time_utc": v.time.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
                        "luma_pet_id": v.pet_id,
                        "luma_label": (v.pet_name or "").lower() or "none",
                        "duration_s": v.duration,
                        "video_id": v.video_id,
                        "video_state": v.video_state,
                        "thumbnail": thumb,
                    }
                )
            print(f"day -{d}: {len(visits)} visits, {len(new)} new")
            time.sleep(API_PAUSE)
    finally:
        if own:
            client.close()
    if rows:
        new = pd.DataFrame(rows, columns=COLUMNS)
        index = pd.concat([index[~index["visit_id"].isin(new["visit_id"])], new])
        index = index.sort_values("time_utc").reset_index(drop=True)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index.to_csv(index_path, index=False)
    return index


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--since",
        type=parse_since,
        default=None,
        help="how far back, e.g. 7d (default: since last run)",
    )
    args = ap.parse_args(argv)
    days = args.since or days_since_last(load_index())
    if days > 30:
        print(f"looking back {days} days: pictures older than ~30 days are already gone")
    print(f"checking the last {days} day(s) for new visits ...")
    index = sync(days)
    print(f"{len(index)} visits in {INDEX}")
    print(index["luma_label"].value_counts().to_string())
    thumbs = index["thumbnail"].fillna("")
    print(
        f"thumbnails: {(thumbs.str.endswith('.jpg')).sum()} saved, "
        f"{(thumbs == 'expired').sum()} expired in the cloud, {(thumbs == '').sum()} to retry"
    )


if __name__ == "__main__":
    main()
