# Petlibro API findings (phase 0)

Unofficial, reverse-engineered API. All knowledge goes in `src/sunnynui/petlibro/`. Payloads
here are **redacted** (no tokens, emails, serials or camera credentials).

## Checklist
- [x] Login via the community client, list devices: is the Luma (`PLLB001`) present? **Yes** (2026-12-06).
- [x] Endpoint that lists litter-box visits/events: **`/device/workRecord/list`**, `POTTY_RECORD` entries
  with `petId` / `petName` (the Luma's recognition). **No confidence** field.
- [x] Downloadable snapshot per visit: **yes**, one 1920×1080 JPEG thumbnail (signed S3 URL). Video:
  `videoId` per visit, but no known endpoint to fetch it yet.
- [ ] Request the app sends when a visit is reassigned (mitmproxy on own phone, replay once).
- [ ] Token lifetime, rate limits, dependence on the Video Cloud AI subscription.

## Findings

### Login (2026-12-06)
- `POST https://api.us.petlibro.com/member/auth/login` with email, **MD5 hex of the password**,
  `appId: 1`, `appSn`, `country`, `timezone`. Headers: `source: ANDROID`, `language`, `timezone`,
  `version: 1.3.45`. The token is in `data.token` and is sent as the `token` header afterwards. Code
  `1009` means not logged in or expired: log in again and retry once.
- **There is no EU server.** The account (region EU in `.env`) logs in at the US host with
  `country: "EU"`. That works.
- The old app version header `1.3.45` is accepted, although the device reports `minAppVersion: 1.7.10`.
- Source: Home Assistant integration `jjjonesjr33/petlibro`, branch `dev`, `api.py`.
- **This is the main account.** Creating a sub-account was not possible (deviation from CLAUDE.md
  rule 3). Reading is fine. Writing later (reassignments) needs extra care: dry-run by default, log
  old and new value, test once on one verified visit.

### Device list — `POST /device/device/list`
Two devices: `PLAF203` Granary Smart Camera Feeder and **`PLLB001` Luma Smart Litter Box** (online,
firmware 1.0.21, hardware 0.9). Luma fields relevant to us:

| Field | Value | Meaning (guess) |
|---|---|---|
| `cameraSwitch` | true | camera on |
| `p2pType` | TUTK | live video over TUTK/Kalay P2P (not used: rule 1) |
| `cameraId`, `cameraAuthInfo` | redacted | **P2P camera credentials**. Never log them. |
| `deviceAICloudStorageState` | 1 | AI cloud storage (Video Cloud AI subscription) active? |
| `deviceCloudStorageState` | present | cloud video storage state |
| `deviceShareState` | 3 | device shared with / from another account? |

There is no image or video URL in the device list. The only URL is the product icon on
`oss.us.petlibro.com` (Alibaba OSS). Event media will likely be served from there too.

### Visits with thumbnails — `POST /device/workRecord/list` (2026-12-06)
Found in the fork `jls5177/petlibro`, branch `wip/scout-vision` (`api.py`, `devices/worklog.py`).
- Body: `{deviceSn, startTime, endTime, size}` (epoch ms). It returns **at most `size` (≤ 100 tested)
  records, the newest in the window**, grouped by day: `[{recordTime: "YYYY-MM-DD", dayOfWeek,
  workRecords: [...]}]`. The `type` filter is **ignored**: all record types come back, so filter
  locally. No page or cursor parameter, so the sync walks back **one day per request**.
- Record types seen: `POTTY_RECORD` (visit), `CLEAN_RECORD`, `AIR_PURIFY_RECORD`, `RECOVERY_RECORD`,
  `LB_ACTION_ERROR_RECORD`.
- `POTTY_RECORD` fields: `id` (32 hex, the visit id), `eventType: PET_POTTY_RECORD_EVENT`,
  `recordTime`, `videoStartTime`, `endTime`, `duration` (s), `petId`, `petName` (Luma's guess; can be
  missing), `thumbnailSignedUrl`, `videoId`, `videoState`, `imageId`, `sceneSummary`,
  `highlightContent`, `waitForFecesRes`, and `pottyInfo` (`pottyType(s)`, `pottyStatus`,
  `abnormalStatus(List)`, `excretaImageSignedUrl(List)`: a picture of the litter, not the cat).
- **Thumbnail:** `https://prod-pllb001-cloud-storage.s3.us-east-1.amazonaws.com/...jpg?<signature>`,
  1920×1080 RGB, about 200 KB. No token is needed, but the link is signed and expires. It shows the
  camera view from above as the cat enters (often head and shoulders only), in day, lamp-light and
  dark scenes. Sometimes the cat is outside the box at the edge of the frame (e.g. during cleaning).
- **History:** visit records go back to **2026-08-26** (backfill on 2026-12-06: 393 visits, about
  3.9 per day; Luma labels Nui 207, Sunny 178, "Unknown pet" 8).
- **Picture retention about 30 days.** Old records still carry a freshly signed `thumbnailSignedUrl`,
  but S3 answers `404 NoSuchKey` for every visit before 2026-11-05. Only **174 of 393** thumbnails
  could be saved. Consequence: `sunnynui.data.sync` has to run **at least every two weeks** (daily is
  better). It marks dead links `expired` and does not request them again.
- Not tested yet: fetching the video for `videoId`; whether thumbnails depend on the cloud
  subscription (`deviceAICloudStorageState: 1` = active).

### Other read-only endpoints (called once, 2026-12-06)
- `/member/pet/list`: 2 pets (`id`, `name`, `avatar`, `breedId`, ...; `memberId` is secret).
- `/data/pet/potty/today` `{deviceSn}`: totals per pet today (`times`, `peeTimes`, `poopTimes`,
  `duration`, `sampleState`, `addSampleState`: probably the recognition samples).
- `/data/event/deviceEventsV2` `{id: deviceSn}`: device notices only (e.g. filter reminder). Not visits.
- `/data/petCare/bathroom/history`: **works for the main account**. Daily aggregates per pet only
  (`xdate`, `ydata[{times, peeTimes, poopTimes}]`, averages). No individual visits.

### Candidates found earlier (HA integration)
From the HA integration source, never used by it for the Luma:
- `/data/event/deviceEventsV2` `{"id": <device id>}`: device event list.
- `/data/petCare/bathroom/history` `{deviceSn, petId, startTime, endTime, dimensionParam: 1}`, header
  `timezone: UTC`. Per the integration's docstring it returns **empty data for shared accounts**.
- `/data/pet/potty/today` `{deviceSn}`: daily totals per pet only (no individual visits).
- No public project exposes Luma pictures, and none reassigns a visit to a pet.

### Incident: camera credentials in a transcript (2026-12-06)
The first redaction list matched exact key names only. `cameraId` and `cameraAuthInfo` were printed once
during exploration, in the local terminal or session, and in a gitignored file that was overwritten
right after. Fix: `redact()` now also matches key fragments (`auth`, `token`, `key`, `p2p`,
`cameraid`, ...), and scripts print only chosen fields, never whole payloads.
