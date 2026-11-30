# Real-video validation — 0.6.0–0.6.1

Primary source: *How to be confident (even if you're not)*, Montana von Fliss,
TEDxBellevueWomen. 1920×1080, 24 fps, 16:07, local file. The full-video pass used
Whisper `tiny` on CPU (209 segments, 2,215 words); ASR choice does not affect the
layout and caption behavior below.

## Full-video run

`analyze` produced 10 candidates. `render --top 2 --layout auto --reframe track
--hook-from-title` produced two 1080×1920 crop clips:

| Clip | Time | Duration | Score | Layout |
|---|---|---|---:|---|
| `clip_001` | 52–84 s | 31.6 s | 83.2 | crop |
| `clip_002` | 90–123 s | 32.5 s | 80.7 | crop |

The talk is single-speaker, so split-screen was not eligible. Both ASS tracks
kept the crop caption style: `y=1450`, 82 px. No regression from per-layout
captions.

## Per-layout captions

The talk cannot exercise split-screen, so a two-face composite was built from the
same footage: a 9:16 region around the speaker (60–100 s) duplicated side by
side into a 16:9 frame. Captions and reframing are still driven by real detector
output on real TEDx frames, but the two “people” are the same speaker.

`render --layout auto --reframe track` produced one 9.6 s per-shot clip:

| Shot | Layout | Reason |
|---|---|---|
| 0.0–4.447 s | blur | separated faces without a split decision |
| 4.447–9.56 s | split | pair tracks 0/1, 100% co-visibility |

The ASS used 11 events at `y=1450`, 82 px before the switch and 18 events at
`y=1600`, 72 px after it. Frames at 2 s and 6 s were inspected: the split caption
sits below the lower panel's face.

## Soft-cut acceptance

An 11 s 16:9 composite was built from the same video: 4 s single shot
(74–78 s) → 1 s `xfade` → an 8 s still two-shot frame made from the duplicated
composite at 20 s. Audio was crossfaded from the matching TEDx windows.

- `features.json` recorded `soft_cuts: [4.0]` — the end of the dissolve.
- Per-shot render: crop 0.0–3.92 s, then split 3.92–10.92 s. The split shot had
  a 100% co-visible pair.
- A frame at 3.7 s is a crop with no panel while the dissolve is still mixing;
  4.5 s is a clean split. The renderer switched at the end of the transition.

This test exposed a real defect: `detect_soft_cuts` stored the activity-run
midpoint, so the layout switch landed halfway through the dissolve and a split
panel showed a half-mixed frame. Commit `93962fe` stores the run end instead and
bumps the features cache key.

## Manual pair check (0.6.1)

A 7.3 s two-face excerpt from the composite (source 15–23 s) is the first case
where the automatic pair gate rejected the best pair: the two tracks were
co-visible for 58%, below the 70% floor, so auto layout produced a single crop.

`render --pair 6,7` forced the split with the ids from the whole-clip tracking
pass. The sidecar recorded `pair_track_ids: [7, 6]`, 960 px separation, 58%
co-visibility, and a note that the manual pair bypassed the automatic gate. The
output is 1080×1920 with the hook “Two speakers, one frame”, and all 23 caption
events use the split position (`y=1600`, 72 px). `--pair 0,999` failed with the
available ids `4, 5, 6, 7`, as intended.

## Remaining validation

- The FO588 pair check (Raj + Vinh, never two Vinh tracks) is still owed; the
  source was not available in this environment.
- True active-speaker/diarization validation needs real two-person footage. The
  duplicated composite cannot check which face is speaking.
- The top hook banner overlaps the upper panel's face in split-screen. This is a
  pre-existing banner-placement issue, not part of per-layout captions.

Workspaces and frames live outside the repo under `/content/tedx.clipkit`,
`/content/twoshot.clipkit`, and `/content/softcut5.clipkit`.
