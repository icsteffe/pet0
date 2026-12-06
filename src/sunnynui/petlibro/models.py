"""Typed views of Petlibro payloads. Field names of the unofficial API live only here."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

LUMA = "PLLB001"
POTTY = "POTTY_RECORD"


class Visit(BaseModel):
    """One litter-box visit (a ``POTTY_RECORD`` from ``/device/workRecord/list``).

    ``pet_id`` / ``pet_name`` are the Luma's own recognition: untrusted predictions.
    ``thumbnail_url`` is a signed S3 link that expires, so download it right away.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    id: str
    record_time: int = Field(alias="recordTime")  # epoch ms
    pet_id: int | None = Field(None, alias="petId")
    pet_name: str | None = Field(None, alias="petName")
    duration: int | None = None  # seconds
    video_id: str | None = Field(None, alias="videoId")
    video_state: int | None = Field(None, alias="videoState")
    image_id: str | None = Field(None, alias="imageId")
    thumbnail_url: str | None = Field(None, alias="thumbnailSignedUrl")
    scene_summary: str | None = Field(None, alias="sceneSummary")

    @property
    def time(self) -> datetime:
        return datetime.fromtimestamp(self.record_time / 1000, tz=UTC)


def visits_from_work_records(data) -> list[Visit]:
    """Work records come grouped by day: ``[{recordTime, workRecords: [...]}, ...]``."""
    days = data
    if isinstance(data, dict):
        days = data.get("data") or data.get("list") or [data]
    out = []
    for day in days or []:
        for rec in day.get("workRecords", []) if isinstance(day, dict) else []:
            if rec.get("type") == POTTY:
                out.append(Visit.model_validate(rec))
    return out
