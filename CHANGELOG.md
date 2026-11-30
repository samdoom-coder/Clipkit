# Changelog

## 0.6.1 — manual split-pair override

- **Manual split-pair override:** `clipkit render` / `clipkit auto` accept
  `--pair LEFT_ID,RIGHT_ID`, and the MCP `clipkit_render` tool accepts
  `panel_pair="7,8"`. The ids come from a whole-clip
  `clips/clip_00N.reframe.json`; the render forces a whole-clip split with
  exactly that pair, disables per-shot layout, and records the pair score plus
  any automatic gates it bypassed. Unknown ids fail with the available track
  ids instead of silently cropping.
- **Validation:** on a 7.3 s two-face excerpt from the TEDx composite, the
  automatic pair gate rejected the best pair at 58% co-visibility. `--pair 6,7`
  forced the split, recorded pair IDs `[7, 6]`, rendered 1080×1920 with the
  split caption position, and `--pair 0,999` failed with the available ids.
- **Repo hygiene:** `make demo` and the seed evaluator invoke their shell
  scripts through `bash`, so they work even when Git does not preserve the
  executable bit (the mode conflict seen after a GitHub web/zip upload).
- Tests: 132 pass; `ruff` clean.

## 0.6.0 — soft cuts, identity-aware split pairing, per-layout captions

- **Soft-cut detection:** a low-resolution frame-difference pass finds bounded
  dissolves/fades (0.25–1.6 s) that the hard-cut detector misses. Candidates
  must survive two checks: the frame one second after must differ from the
  frame one second before (a gesture or camera bump returns to the same
  composition), and the face layout must change (count, centre, size). The
  persistent-change check cut a real 16-minute TEDx talk from 48 candidate
  confirmations to 12 real camera cuts. Confirmed cuts land in `features.json`
  as `soft_cuts` and feed per-shot layout and track-gallery resets alongside
  `scene_changes`. The stored time is the end of the transition, so per-shot
  rendering switches after the dissolve instead of showing a half-mixed panel.
  Confirmation requires the `faces` extra; without OpenCV, soft cuts are skipped
  and hard cuts still work.
- **Identity-aware split pairing:** `eligible[:2]` is gone. Tracks are
  deduplicated by median position and appearance before pairing, and every
  combination is scored by `separation × pair_coverage × min(prominence)` behind
  the existing 70% co-visibility, 2 s overlap, and 18% separation gates. The
  reframe sidecar records `pair_track_ids` and `pair_score`.
- **Per-layout captions:** split-screen now moves captions to
  `split_position_y` (default 1600) and `split_font_size` (default 72) so they
  clear the lower panel's face. Per-shot renders pick the layout at each phrase
  start and keep it for that phrase, so a caption never jumps mid-sentence.
  Both fields can be overridden from a style JSON; `null` falls back to the
  crop values (1450 / 82).
- **Repo hygiene:** `examples/demo.sh` and `evals/run_seed.sh` are executable
  again (so `make demo` works), and the README clone URL is no longer a
  placeholder.
- **Validation:** full-video TEDx pass, per-shot split-caption check, and a
  real-frame single→two-shot dissolve acceptance. The FO588 split-pair check is
  still owed. See `docs/real-video-test-0.6.md`.
- Tests: 123 pass; `ruff` clean.

## 0.5.0 — per-shot layout and two-pass loudness

- **Per-shot layout:** with `--layout auto`, clipkit now plans crop / split /
  blur independently for every shot and renders one continuous file: render
  each shot, concatenate, then mux source audio and burn one global ASS track.
  A clip that cuts between a single and a two-shot no longer holds one layout
  across the whole clip. `--no-per-shot` restores the old whole-clip decision.
- **16:9 acceptance test:** a 17.6 s remote-interview composite renders
  crop → split → crop in one file; the sidecar records each shot's layout and
  reason.
- **Two-pass loudnorm:** measure the source segment first, then normalize with
  the measured values. The ToS validation moved from −17.7 to −14.1/−15.3 LUFS.
- **Active-speaker safety:** when a shot has multiple separated faces but no
  split decision, it falls back to blur instead of cropping a possible
  listener. True active-speaker detection remains future work.
- **Scene threshold:** lowered from 0.35 to 0.25 because half-frame changes were
  missed; the threshold is part of the features cache key.
- Tests: 94 pass (was 84); `ruff` clean.

## 0.4.5 — split-screen quality on cut-heavy footage

- **Split coverage guard:** a clip only splits when the chosen pair shares the
  frame for at least 70% of the clip, in addition to the 2s hysteresis and 18%
  horizontal-separation checks. Two tracks that met only briefly — or that came
  from different shots — used to hold a panel on empty background for the rest
  of the clip.
- **Scene cuts on by default:** `analyze` / `auto` now run hard-cut detection
  unless `--no-scenes` is passed. The two-speaker validation showed that
  omitting cuts turned a clean two-shot into a single crop and a cut-heavy clip
  into a false split; clearing track IDs at cuts matters.
- **Validation:** rendered a continuous two-shot split-screen (100% pair
  co-visibility, both panels tracked) and confirmed the guard rejects cut-heavy
  narrative clips. Tests: 84 pass (was 83); `ruff` clean.

## 0.4.4 — per-clip hooks

- **Per-clip hooks:** `render` / `auto` accept `--hooks hooks.json`, a JSON
  object mapping candidate ids to banner text. One render now produces a batch
  with a different hook per clip, instead of one command per hook. Precedence is
  per-candidate hook → `--hook-text` → `--hook-from-title`; unknown candidate
  ids warn instead of failing silently. The MCP `clipkit_render` tool accepts a
  `hooks` object directly.
- Tests: 83 pass (was 77); `ruff` clean.

## 0.4.3 — hook banners, candidate diversity, UX

- **Hook banner:** `render` / `auto` accept `--hook-text "..."` or
  `--hook-from-title`; the banner sits at the top of the frame, is styled by the
  new `hook_*` caption-style fields (bold uppercase, semi-transparent box, two
  lines max), and the MCP `clipkit_render` tool exposes `hook_text` /
  `hook_from_title`. The banner still renders with `--no-captions`, since it is
  burned through the ASS track.
- **Candidate diversity:** selection now suppresses containment duplicates
  (overlap over the shorter clip) and near-duplicate content (content-word
  Jaccard), not just low-IoU pairs. Warning flags also apply small score
  penalties, so the top list is less compressed and rank is more meaningful.
- **UX:** `clipkit inspect --clip clip_002` accepts a clip id; `render` reports
  `skipped N existing clip(s)` instead of counting them as rendered; the
  `inspect --top` help now states that it selects the Nth rendered clip by id.
  Title hints also strip orphaned quotation marks left by ASR at clip
  boundaries (a real defect in the TEDx render).
- Tests: 77 pass (was 65); `ruff` clean.

## 0.4.2 — face-tracking hotfix

- **Face-tracking hotfix:** a bad merge left the old OpenCV seek loop inside
  `sample_faces` while the new FFmpeg reader was in place, so `--layout auto`,
  `--layout split`, `--reframe face`, and `--reframe track` failed at runtime.
  Restored the single-pass FFmpeg decoder and added a real-video regression test
  that exercises the sampling path instead of monkeypatching it.
- **CI:** added GitHub Actions (`.github/workflows/tests.yml`) to run `ruff` and
  the full `pytest` suite on every push and pull request. The original merge
  regression would have failed the lint step.
- **URL ingest:** `init` / `auto` accept `--cookies`, `--proxy`, and `--section`
  (e.g. `*0-1200` for the first 20 minutes); the `clipkit_init` MCP tool passes
  the same options to yt-dlp.
- **Cache correctness:** `transcribe --force` now re-extracts audio, and probe /
  audio stages are keyed by source size + mtime. This fixes a stale truncated
  audio file when a source is still uploading.
- **Manual framing:** `--crop-center X` on `render` / `auto` and `crop_center` on
  the MCP render tool for fixed-camera talks.
- **Tracking hardening:** ignore faces below 3.5% of frame height, reject
  implausible face-box aspect ratios, merge per-shot speaker tracks into one
  largest-face path, and fall back to a static crop when merged coverage is below
  20%.
- **Faster tracking:** face samples are decoded in one sequential ffmpeg pass
  instead of seeking for every sample. A 60s clip now samples in ~27s on the T4
  test box, roughly 9× faster than the seek-per-sample path.
- Added regression tests for URL option passthrough, tiny background faces,
  merged tracks across scene cuts, low-confidence fallback, and real FFmpeg face
  sampling. 65 tests pass.

## 0.4.1 — real-video hardening

- **Blur/split fill fix:** the fill is now heavily blurred and darkened
  (`boxblur=80:4` + `eq=brightness=-0.35:saturation=0.65`). A 16:9 close-up no
  longer leaves a recognisable half-face beside a 9:16 foreground/panel.
- Added a regression test for both filter builders (`tests/test_media.py`).
- Added `FUTURE.md`: the 0.5 plan for dynamic per-shot layout, split-pair
  selection, active-speaker choice, overlay detection, caption styles, eval data,
  and UX.
- Added `docs/real-video-test-fo588.md`: the 1080p FO588 test notes and the
  editorial lessons.
- Updated `README.md` and `context.md` for 0.4.1 and the new real-video findings.
- No public API changes. No new dependencies.

### Real-video test (FO588, first 10:00)

- Source: 1920×1080, 25 fps, downloaded with the 2026.11.19 yt-dlp dev build.
- Transcript: Rumble-2-Flash + CTC, 25 segments, 1,883 words.
- Renders: 1080×1920, 30 fps, burned captions, −14 LUFS.
- Findings: single-face tracking is good; pure two-shot split works; mixed
  single/two-shot clips need a per-shot layout; 360p tracking creates duplicate
  tracks; split pair selection by prominence alone is fragile; source overlays
  need detection.

## 0.4.0 — re-ID / eval slice

- Appearance re-ID through short occlusion.
- 3+ face prominence policy.
- `clipkit eval` precision@k / coverage recall.
- Seed regression labels.
