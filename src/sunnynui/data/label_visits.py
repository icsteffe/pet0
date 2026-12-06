"""Label Luma visits by keyboard (same procedure as e01, ``label_photos.py``).

    uv run python -m sunnynui.data.label_visits

Shows the thumbnail of every synced visit (``data/raw/luma/visits.csv``) oldest first. Press
``s`` Sunny, ``n`` Nui, ``x`` unknown (both cats, no cat, cat not recognisable), ``u`` to clear.
Labels are written immediately to ``data/labels/visits.csv``
(``visit_id, cat, labelled_by, date``), one row per visit (CLAUDE.md: label per visit). The
Luma's own guess is hidden by default so it does not bias the ground truth; ``l`` shows it.

The server binds to 127.0.0.1 only; nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import webbrowser
from dataclasses import dataclass, field
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

LABELS = ("sunny", "nui", "unknown")
FIELDS = ["visit_id", "cat", "labelled_by", "date"]
DEFAULT_ROOT = Path("data/raw/luma")
DEFAULT_LABELS = Path("data/labels/visits.csv")
UI_FILE = Path(__file__).with_name("label_visits.html")


@dataclass
class VisitStore:
    root: Path
    labels_file: Path
    labelled_by: str = "user"
    _visits: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        index = self.root / "visits.csv"
        with index.open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("thumbnail", "").endswith(".jpg")]
        self._visits = sorted(rows, key=lambda r: r["time_utc"])

    def ids(self) -> list[str]:
        return [v["visit_id"] for v in self._visits]

    def image(self, visit_id: str) -> Path:
        """Thumbnail of a known visit; anything not in the index is rejected."""
        for v in self._visits:
            if v["visit_id"] == visit_id:
                return self.root / v["thumbnail"]
        raise KeyError(visit_id)

    def labels(self) -> dict[str, dict]:
        if not self.labels_file.exists():
            return {}
        with self.labels_file.open(encoding="utf-8", newline="") as f:
            return {r["visit_id"]: r for r in csv.DictReader(f)}

    def set_label(self, visit_id: str, cat: str | None) -> None:
        if cat is not None and cat not in LABELS:
            raise ValueError(f"unknown label {cat!r}")
        self.image(visit_id)  # must be a known visit
        rows = self.labels()
        if cat is None:
            rows.pop(visit_id, None)
        else:
            rows[visit_id] = {
                "visit_id": visit_id,
                "cat": cat,
                "labelled_by": self.labelled_by,
                "date": date.today().isoformat(),
            }
        self.labels_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.labels_file.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(sorted(rows.values(), key=lambda r: r["visit_id"]))
        tmp.replace(self.labels_file)  # atomic: a crash never leaves a half-written file

    def snapshot(self) -> dict:
        labels = self.labels()
        items = [
            {
                "id": v["visit_id"],
                "time": v["time_utc"],
                "duration": v.get("duration_s"),
                "luma": v.get("luma_label"),
                "label": labels.get(v["visit_id"], {}).get("cat"),
            }
            for v in self._visits
        ]
        counts = {c: sum(i["label"] == c for i in items) for c in LABELS}
        return {"items": items, "counts": counts}


def make_handler(store: VisitStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(HTTPStatus.OK, UI_FILE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._json(store.snapshot())
            elif path.startswith("/img/"):
                try:
                    file = store.image(unquote(path[len("/img/") :]))
                except KeyError:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send(HTTPStatus.OK, file.read_bytes(), "image/jpeg")
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/label":
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                store.set_label(body["id"], body.get("label"))
            except KeyError:
                self._json({"error": "unknown visit"}, HTTPStatus.NOT_FOUND)
                return
            except (ValueError, TypeError) as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            label = store.labels().get(body["id"], {}).get("cat")
            self._json({"id": body["id"], "label": label})

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="synced visits")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--by", default=getpass.getuser(), help="labelled_by value")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    if not (args.root / "visits.csv").exists():
        parser.exit(1, f"{args.root / 'visits.csv'} missing: run python -m sunnynui.data.sync\n")
    store = VisitStore(args.root, args.labels, args.by)
    if not store.ids():
        parser.exit(1, "no visits with a thumbnail yet\n")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store))
    url = f"http://127.0.0.1:{args.port}/"
    done = len(store.labels())
    print(f"Labelling {len(store.ids())} visits ({done} already labelled) -> {args.labels}")
    print(f"Open {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
