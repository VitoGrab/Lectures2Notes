# Automated presentation ROI — implementation plan

**Status:** experimental ROI-Z0 Zoom representative-frame crop implemented and locally tested; the full automatic timeline architecture below remains planned.  
**Target:** `feature/mvp` (reviewed against `6b603c3b2cdd1829363e69e04c72b5ff55b863e5`, 2026-12-18).  
**Priority:** after priority-zero ASR evidence preservation (see `docs/LECTURES2NOTES_MVP.md`), improve images for approximately a dozen recorded Zoom lectures. Collect existing ASR/OCR/slide artifacts immediately; ROI must not block data collection. Screen-recorded presentations only are on the critical path. Reuse validated ASR artifacts. The separate LLM study project, not the LXC, produces Markdown. This document supersedes the initial ROI proposal.

## 1. Objective and decisions

Extract the actual shared presentation from screen recordings, normalize its geometry before grouping adjacent frames, and run OCR on the presentation rather than the meeting/browser UI. Retain the temporal relationship to the original recording and the ability to audit and recover material.

**The primary visual deliverable is a presentation-only image, with no Zoom/Teams/other meeting application interface, browser chrome, participant tiles/names, chat panels or controls. The number of slide images is not an optimization target for this MVP.** Multiple clean images of the same slide are entirely acceptable. If UI overlaps content and cannot be removed by choosing another authentic frame or a verified crop, retain the original locally and flag the occurrence for review; do not mask, hallucinate or silently clip legitimate presentation content. Shared application/document UI that is itself the subject of the lecturer's demonstration is content, unlike the recording/meeting UI.

The immediate processing deliverable is the existing JSON/TXT transcript, ASR alternatives, slide timestamps, representative images and OCR JSON. These are inputs to a separate private study repository, where an LLM creates standard UTF-8 Markdown notes and subject-level summaries. The LXC does not need to generate Markdown, perform semantic summarization or change its established output schemas.

The architecture is feasible on the current CPU-only Debian 13 / Python 3.12 LXC. Manual rectangular cropping, bounded sampling and the existing hash comparator are straightforward. Automatic geometry detection is a heuristic problem: a rectangle or a moving area alone is not proof of a presentation. Layout classification and reliable absence detection need more recordings and measured evidence. We will not promise a universal automatic crop or introduce a neural model to complete this milestone.

Non-negotiable decisions:

- **Clean presentation images and content recall first.** A redundant clean slide is acceptable; losing a slide, meaningful animation/build, diagram, label or part of a shared document is not. No numeric slide-count reduction is required. Do not equate equal slide titles, templates, or low OCR density with equal contents.
- Keep the existing adjacent-frame hash algorithm as the comparison baseline. Improve geometry and storage first; change content matching only in a separately measured step if necessary.
- The existing `--roi LEFT TOP RIGHT BOTTOM` remains a detection-only mask. A new content ROI is a distinct concept; it may differ by time and layout.
- Keep legacy behavior opt-out compatible; new modes are initially explicit opt-in. The local profile continues to sample at **1 second** (not the upstream 15-second default).
- CPU-only; no Ollama/VLM, external API, GPU or mandatory new model. No automatic external upload.
- Keep intermediate data in RAM, with a bounded working set, under `/dev/shm` where files are necessary. Persist final artifacts, metadata, logs and recoverable representatives only. No silent ZFS spill. Run ROI/OCR and ASR sequentially by default on the 8 GiB LXC.
- Separate modes: `screen_recording` (rectangular ROI) is the immediate deliverable; `live_camera` (perspective correction/tracking) is a later independent extension. Audio-only recordings skip visual stages.
- Preserve the original media and completed ASR/checkpoints. Never use slide detection as an instruction to cut or discard corresponding audio.

## 2. Evidence and current baseline

### Confirmed local tests

- The 17:59 Polish Zoom browser recording initially yielded six groups at 5 s with the default central hash crop but missed actual lecture slides. The tuned detection ROI `0.25 0.27 0.75 0.935` recovered all the expected presentation states.
- At 1 s the same ROI produced 1,080 samples and 11 representatives (1,069 duplicates removed). The lecture contains **five actual presentation states: four substantive slides plus the closing slide**, not six. Opening the chat changes the presentation layout, not the content; meeting entry/exit screens are extra candidates. The original annotation of roughly 10:25 for the third slide was approximate; the sampled transition was 10:19. Treat the native video as the authority for exact transitions.
- Tesseract `pol+eng`, PSM 11 is the local OCR baseline. Eleven full-screen images took 8.33 s and about 73 MiB peak RSS in the shell benchmark (versus 28.86 s and about 545 MiB for RapidOCR). The corrected TSV parser no longer leaks TSV rows into text. Tesseract extracts Polish technical text well, but full-frame OCR also captures participant names, browser chrome, chat and meeting links. `pol+eng+lat` is optional: the test did not establish a general quality improvement. Confidence alone is not accuracy.
- Bounded ASR is now end-to-end validated on the roughly three-hour noisy M4A (exit 0; wall 1:18:22; approximately 3.37 GiB maximum process RSS). This proves the feasibility of the chunked audio path, not of slide detection or of combining both peak-memory workloads. The audio test does not provide any visual ground truth.
- Existing foundation/chunk tests (seven tests) passed on the LXC. This is historical evidence; the implementation agent must rerun the tests on its own working head.

Reference timeline (nominal sample times from `timestamps.json`, with boundaries represented by the next row's start):

| Start | Last sampled frame | Expected interpretation |
|---|---|---|
| 00:00 | 00:07 | Meeting entry screen |
| 00:08 | 00:08 | Joining transition |
| 00:09 | 00:09 | Meeting UI transition |
| 00:10 | 05:44 | Slide A: definition of neoplasm |
| 05:45 | 10:18 | Slide B: classification |
| 10:19 | 13:58 | Slide C: carcinogenesis stages |
| 13:59 | 16:52 | Slide D: four medical images |
| 16:53 | 17:10 | Same slide D with chat/layout change |
| 17:11 | 17:55 | Slide E: closing |
| 17:56 | 17:56 | Exit transition |
| 17:57 | 17:59 | Meeting exit screen |

The 11-group baseline is acceptable as an internal candidate list. A–E must all be represented, with the two versions of D allowed to remain separate. There is deliberately **no target count for the final presentation images**. Entry/exit/UI-only frames can remain in the private candidate list but must not be embedded as presentation images in the study notes. A clean duplicate is fine; an image that contains meeting UI is not eligible. Preserve the closing slide and all content. Use review/override for ambiguous states, not forced merging.

### Code audit (read from the reviewed branch)

| File / function | Actual behavior and integration point |
|---|---|
| `scripts/extract_slides.py: main(), extract_frames()` | CLI validates normalized `--roi`, FFmpeg `fps=1/interval` writes every sampled JPEG; `--scratch-dir` wraps a private directory. Currently retains **all** sampled JPEGs until deduplication. |
| `frame_timestamp(), frame_num_of()` | Numeric filenames and nominal timestamp `(frame_number - 1) * interval`. Maintain sample ordering and legacy time convention for ordinary inputs; explicitly verify offset/VFR cases in the new reader. |
| `phash_cropped()` | Despite its historical name, produces a 32×32 grayscale **average hash** (aHash), using a normalized explicit mask or central 65% crop. There is no separate cursor-removal or image registration implementation. |
| `hamming(), dedup_frames()` | Consecutive groups based on previous frame distance (<40 by default) and drift from first frame (<80 by default). No global uniqueness cache. Selects **last** frame of each group. A later return to an earlier slide is a new occurrence. |
| `_extract_and_publish(), prepare_slides_dir()` | Writes `slides/timestamps.json` and keeps only representatives. Cleanup refuses foreign files. With scratch enabled it delays changing persistent outputs until extraction completes, but copies results one by one. The new path must also protect previous successful output on publication failure. |
| `scripts/quick_ocr.py: main(), tesseract_text_ex()` | Reads `slides/timestamps.json`, resolves its `filename` inside `slides/`, OCRs that image. `timestamp_start=first_ts`, `timestamp_end=timestamp`; writes `slides_raw.json` with existing OCR/density/confidence fields. Feed verified cropped JPEGs to this path rather than performing full-frame OCR and trying to remove names afterwards. |
| `scripts/dedup_semantic.py`, `scripts/ground_slides.py`, `scripts/export_web.py` | Downstream stages consume slide filenames and/or time ranges. Semantic dedup must not compensate for unsafe ROI merging, conflate unrelated image-only slides, or erase repeated occurrences. Preserve their schema and test timestamp alignment. |
| `tests/test_l2n_mvp_foundation.py` | Tests the fixed hash ROI ignoring an outside change and the Tesseract adapter including a literal-quote regression. Add separate ROI coverage; do not weaken existing assertions. |

## 2A. ROI-Z0 — Zoom share-banner fast path (implemented)

This is the first usable, opt-in postprocessing step, not a replacement for the
later bounded reader and automatic timeline. It runs **after legacy slide
extraction and full-frame OCR, before audio ASR** for new Zoom screen recordings.
It can also be run retrospectively without re-extracting frames or re-transcribing.
For audio-only jobs, skip all visual steps.

```bash
.venv/bin/python scripts/crop_zoom_slides.py "$OUT" --languages pol+eng --psm 11
```

- The detector in `scripts/zoom_roi.py` searches for a wide, sufficiently tall
  saturated green banner (not a thin participant border). Local Tesseract OCR
  must confirm the Polish “Oglądasz ekran” or English “You are viewing … screen”
  phrase inside that candidate. Full-frame OCR alone is never sufficient
  spatial evidence. Presenter names are not required or recorded in the report.
- Infer left/right, upper/lower presentation edges using dark exterior strips,
  edge contrast and agreement with the banner position. There is no fixed
  1920×1080 coordinate system, and the legacy hash mask is not reused as a crop.
  The legacy geometry profile supports dark-letterboxed browser Zoom layouts.
  The second profile detects a large, thin green share-frame rectangle with
  supported edges and confirms the share label locally at its upper edge.
  It estimates the interior of the shared area, removes the green fringe,
  and trims symmetric dark side margins only where long contrast edges support
  the narrower slide boundary. It does not impose a fixed slide aspect ratio.
  Nearly empty dark loading screens abstain. A suspected Office editing
  ribbon instead retains the complete shared application area (minus Zoom
  border and overlay), because lectures can be delivered in editing mode.
  No inner slide crop or content rejection is attempted in this case.
  For green slide backgrounds, the v4 detector retries failed global frame
  projections with thin horizontal bands supported on both dark side margins,
  verifying all four edges. A stronger banner color threshold separates the
  vivid label from lime artwork when the original mask merges them; label OCR
  may also retry below the top frame line to avoid compression artifacts.
  The localized frame fallback requires dark side margins; it is not a general
  detector for slides whose background is indistinguishable from the frame or
  label. Local OCR and geometry are still required.
  Both geometry profiles are first selected independently for each frame;
  sharing layout can change within one recording. The v5 borderless profile
  resolves competing photo/slide edges by requiring a broad dark exterior
  strip. When no strong pair exists, it may use a lower-contrast edge
  (12 instead of 22 grayscale levels) if the other side remains strongly
  supported and the wide exterior evidence identifies a unique pair. The
  same wide-margin check distinguishes a photo's black bottom border from
  the actual lower slide edge. Nearly empty dark crops abstain in both
  profiles.
  For unresolved borderless geometry only, a second pass in both directions
  may inherit the rectangle from a directly detected nearby representative.
  The current frame must independently contain the recognized green banner
  at a matching location, have the same resolution, and support the previous
  boundaries (broad dark exterior and partial current contrast on every
  side). Recheck current non-empty content and derive the crop's top trim
  from the current banner. No label, unconfirmed/ambiguous label, blank
  share, changed layout, or incompatible evidence stops propagation.
  Never chain inherited rectangles as anchors or transfer a bordered
  profile's inner crop. The maximum reach is three representative
  occurrences and 180 seconds between the closest interval endpoints;
  two plausible but disagreeing anchors yield no crop.
  These conservative thresholds are heuristics, not a dense timeline.
  Unsupported layouts, unresolved ambiguity or unconfirmed labels yield
  `unknown`, not proven absence. A shared area may contain additional program controls;
  it is not automatically certified as a clean slide.
- The banner overlaps the presentation in the reference recording. Trim the
  full-width top strip through the banner's lower edge plus a small margin;
  record the original estimated boundary and exact trimmed pixels. This is
  a proposal, not a claim that occluded content has been recovered. All crops
  require review, especially title/diagram content near the top and potential
  other overlays. Shared-program controls may still be visible.
- Keep the original JPEGs, timestamp and OCR JSON byte-for-byte unchanged.
  Write a separate `slide_roi/` directory, with `slides/` (proposed JPEGs
  only), `slides/timestamps.json` (all source occurrence IDs and timing),
  `slides_raw.json` (fresh OCR on proposed crops, explicit
  `roi_not_proposed` placeholders for unknowns) and `roi_report.json`
  (half-open source-pixel boxes, including `shared_area_box` when an explicit
  green frame is detected, normalized crop boxes, reason, top trim,
  counts, source/output hashes, engine version and review state). V5 also
  records the direct reason, geometry source (direct/inherited), anchor
  occurrence ID, and the total number of inherited proposals. Proposal
  OCR and timestamp rows have `review_required=true` and
  `export_eligible=false`. Unknown frames remain available in the original
  `slides/`; no full-frame fallback is copied into the proposal directory.
  ROI does not read or write `review.tsv`. The collection runner generates
  the review queue for every source occurrence after ROI and crop OCR complete.
  Local WORK finalization unifies proposals and original JPEGs in one
  `slides/` directory: canonical crop names, `*-uncrop.jpg` originals, and
  one review table with unknown crops defaulting to `discard`. The
  temporary separate ROI directory and full-frame OCR are removed after
  validation. The NAS is a matching review copy; the study repository
  receives completed WORK artifacts with originals ignored by Git.
  Keep/discard/duplicate decisions belong to the operator, not ROI.
- Only proposed final JPEGs and JSON are staged on persistent storage for
  atomic directory publication. Direct geometry, bounded forward/backward
  fallback, and crop/OCR are separate passes; only one representative image
  at a time is loaded and all rereads are checked against the source hashes.
  The label OCR uses an in-memory PNG pipe. No intermediate
  frame set, audio scratch, model or external service is needed. A failed
  crop OCR or mismatched/changing inputs aborts publication. A zero-candidate
  result is explicitly reported and is not an ASR failure. Existing
  destinations are preserved; use `--roi-dir slide_roi_v3` (or any fresh
  output directory name) to rerun.
  This alternative directory is for isolated review; the collection runner
  still uses the default `slide_roi` directory.
  After SIGKILL, a stale hidden staging directory or lock may remain; review
  and remove it only after confirming the process is no longer active.
- This stage **cannot discover a slide lost during legacy grouping**, verify
  the banner at every timestamp, infer exact sharing start/end times, or
  handle Teams/live-camera recordings. Source intervals remain the original
  group intervals, not a newly inferred sharing timeline; nothing is removed
  from audio. The planned ROI-1A/1B/2/3 stages remain necessary for general
  automatic discovery and higher recall.

Validation (2026-12-18, retained 11-frame benchmark archive, without video):
six crop proposals (slides 4–9), five unknowns (slides 1–3, 10–11);
all five presentation states visually retained, including the duplicate
with chat opened. 1920×1080 source geometry before/after chat:
`[483,318,1437,1008]` / `[295,318,1250,1008]` (LTRB);
both have a 25-pixel top trim. Contact-sheet review found no meeting chrome
in these six candidates; this does not establish a general clean-crop
guarantee. Original source checksums verified. The test environment has only
Tesseract English, which recognized the Polish banner on these six examples;
validate `pol+eng` on the LXC. Sixteen regression tests pass, including
mixed-layout, editor-preservation and review-independence tests:

```bash
.venv/bin/python -m unittest discover -s tests -p test_l2n_zoom_roi.py -v
```

Second layout regression (2025-10-07 lecture, six supplied representative
frames, 1920×1080; tested on 2026-12-18):
- Waiting-room frames 0497 and 0502: unknown, no share label.
- Frame 0505: a green-bordered but empty/dark shared area; now unknown instead
  of a false-positive presentation.
- Frames 0519 and 0524: editing-layout share area retained, with a successful
  fresh OCR on each JPEG quality-85 source. Review decisions remain independent
  of these proposals.
- Frame 0708: green-bordered, pillarboxed 4:3 presentation; shared frame
  approximately `[299,279,1621,1023]`, final crop
  `[464,301,1456,1019]`. The same crop is recovered after JPEG quality-85
  recompression; fresh crop OCR succeeds and source hashes remain unchanged.
- All eleven earlier local benchmark frame proposals and boxes are unchanged.
  No real lecture screenshots or personal
  meeting details are committed as fixtures. Synthetic fixtures cover
  geometry, compression, dark-share abstention, editing-area preservation,
  mixed layouts, review independence and label validation.

Full representative-frame validation on the production LXC (operator-reported,
2026-12-18; commit `0628994`, `pol+eng`, PSM 11):

| Recording | Representatives | Crop proposals | Unknown | Evidence |
|---|---:|---:|---:|---|
| Dermatology, 2025-10-07 (green border) | 70 | 52 | 18 | All 47 manually marked `keep` frames and all 5 `duplicate` frames received proposals; all 18 `discard` frames were unknown. The two editor views were retained. |
| Pathophysiology MVP smoke test (no border) | 11 | 6 | 5 | Same frame-level classification as the previous benchmark; 7.55 s wall time, 79,436 KiB process peak RSS, exit 0. |

The operator confirmed the first result was satisfactory. These logs establish
proposal coverage against the earlier manual review and regression of the
unbordered layout. They do not quantify pixel-level crop accuracy, verify
every output visually, or demonstrate general Zoom/Teams detection. The ROI
stage still makes no keep/discard decision: unknown originals remain locally
available. Both profiles are ready for review-assisted Zoom collection;
unattended acceptance and timeline-aware extraction remain separate work.

Green-background regression (2026-12-20, two supplied 1920x1080 frames):
frame 1696 previously had no green-banner candidate; frame 2035 had a banner
but ambiguous side edges. Both now produce a letterboxed slide proposal.
Both also succeed after JPEG quality 95, 85 and 65 recompression (local
Tesseract `eng`). The prior 11 unbordered and six bordered source frames
retain their classifications and exact crop boxes. Synthetic regressions
cover green backgrounds in both layouts, compression, missing/unconfirmed
labels and retrying OCR below the border. No production screenshots are
committed as fixtures.

Keep the report locally with original evidence; manually approve images and
OCR before study-repository import. No automatic import or Markdown here.

Photo-edge regression (2026-12-28, supplied 1536x864 frames):
`14062.jpg` and `14063.jpg` previously returned `ambiguous_side_edges`
despite successful local Polish share-label recognition. The first has
competing right and bottom edges from an inset black-bordered photograph;
the second has a dark photograph touching the right slide edge. Both now
return presentation box `[302,126,1234,825]` and crop
`[302,147,1234,825]` (half-open LTRB), independently without inheritance.
Validated with real local Tesseract English OCR on the supplied WebP-encoded
attachments. Synthetic public regressions reproduce the geometry failures
and test forward/backward inheritance, empty shares, label confirmation,
layout changes, anchor conflicts, limits, and review/report integration.
Keep the actual screenshots in private storage, not Git (meeting UI and
clinical imagery). To also run the exact-image regression, put the two
supplied attachments in a private directory under their original names:

```bash
L2N_ROI_PRIVATE_FIXTURES=/path/to/private/roi-fixtures \
  L2N_ROI_TEST_LANGUAGES=pol+eng \
  .venv/bin/python -m unittest discover -s tests -p test_l2n_zoom_roi.py -v
```

Set `L2N_ROI_TEST_LANGUAGES=eng` on environments with only the English
language pack. The private-image regression is skipped by default; the
synthetic tests always run.

## 3. Target pipeline

```text
Video (original, retained)
  |
  +-- bounded low-resolution samples + layout evidence
  |       -> validated ROI timeline + uncertainties
  |
  +-- bounded native-resolution samples (1 s local profile)
          -> choose ROI for timestamp
          -> content crop / optional perspective transform
          -> content comparison (existing step + drift rules)
          -> adjacent occurrence + best representative
          -> cropped JPEG + original representative (local audit)
          -> existing timestamps + ROI metadata -> Tesseract
          -> reviewed JSON/TXT + cropped images for separate LLM study project

Audio -> existing chunked ASR -> transcript in the same recording timebase
```

Manual mode skips automatic discovery. Auto mode uses two bounded decoding passes to allow evidence from later in a layout to inform earlier samples. First pass uses downscaled frames; second pass streams native-resolution samples and keeps only the active group's bounded candidate set. Do not randomly seek 10,800 times through a three-hour GOP-compressed recording. No need to keep a list of every full-resolution frame. A short bounded temporary block implementation is acceptable initially if its results match the streaming reference and its quota is enforced.

## 4. Contracts and compatibility

Implement the model and pure functions in a small shared module (proposed `scripts/slide_roi.py`); keep CLI integration in `extract_slides.py`. Use a versioned sidecar, proposed `<out>/roi_timeline.json`, outside the legacy `slides/` directory.

### Geometry and timeline

```python
@dataclass(frozen=True)
class ROIResult:
    status: str                 # presentation | no_presentation | unknown
    roi_type: str | None        # rectangle | quadrilateral | None
    coordinates: tuple | None
    confidence: float | None    # heuristic score, not a calibrated probability
    layout_id: str | None
    source: str                 # manual | automatic | fallback
    reason: str

@dataclass(frozen=True)
class ROISegment:
    start: float
    end: float
    roi: ROIResult
```

- Rectangle: normalized **left, top, right, bottom** (LTRB), matching the existing CLI. Do not introduce ambiguous XYWH JSON. Use half-open pixel bounds with outward rounding for crops; validate finite values, ordering, in-frame geometry and nonzero area. A small, configurable outward safety margin is preferable to clipping edge content; verify it does not admit UI. Coordinates refer to the displayed frame after orientation handling, before cropping or resizing.
- Future quadrilateral: four normalized points TL, TR, BR, BL; validate winding, convexity, degeneracy and bounds. Reject invalid geometry. No inferred 16:9 aspect ratio.
- Timeline segments are ordered, non-overlapping, half-open `[start,end)` in seconds from the recording's common time origin. Clip to duration and cover gaps with explicit `unknown`; do not stretch a stale ROI over unknown transitions. Keep sample/transition uncertainty (e.g. one-second sampling interval), and distinguish absent geometry from absent content. A full-frame shared application may have a valid rectangle covering the whole frame.
- A manual rectangle or manual timed override wins over automatic detection within its declared interval. Include source identity, frame size/orientation, schema version, settings, algorithm version, reasons and candidate evidence in metadata. Reject stale or mismatched overrides and malformed data, rather than silently reinterpret it.

```json
{
  "schema_version": 1,
  "coordinate_system": "normalized_ltrb",
  "segments": [
    {
      "start": 10.0,
      "end": 345.0,
      "roi": {
        "status": "presentation",
        "roi_type": "rectangle",
        "coordinates": [0.20, 0.25, 0.80, 0.95],
        "confidence": null,
        "layout_id": "manual_01",
        "source": "manual",
        "reason": "Illustrative geometry only; not a measured Zoom crop"
      }
    }
  ]
}
```

Illustrative segment only, not a complete timeline and not a measured rectangle. The benchmark hash ROI must not be blindly reused as a content crop.

### Proposed CLI (not implemented)

| Option | Meaning |
|---|---|
| `--roi-mode legacy\|manual\|auto` | Default legacy; explicit selection for new processing. |
| `--content-roi LEFT TOP RIGHT BOTTOM` | A verified manual content rectangle, distinct from `--roi`. |
| `--roi-timeline FILE` | Validated timed manual geometry/overrides or replay of a reviewed timeline. |
| `--scratch-dir /dev/shm` | Explicit RAM workspace for any temporary images; no disk spill in the local profile. |
| `--interval 1` | Nominal content sampling; preserve existing CLI defaults. |

Exact option names may be adjusted with tests before implementation; this spec defines semantics. Disallow ambiguous combinations (e.g. using the legacy hash mask as an additional crop in new modes). In new modes the default hash consumes the **entire normalized presentation**, not the central 65% of it. Manual geometry does not itself prove a presentation is present; if supplied for a whole recording, retain/flag the non-slide states for review.

### Image and time contracts

- Crop/rectify at source resolution and preserve the aspect ratio. Do not use the hash's 32×32 image or the first-pass thumbnail for OCR/export. If limiting exported resolution later, make it explicit and validate fine print/legends. Normalize comparison size independently of OCR size; keep baseline 32×32 aHash behavior reproducible, and compare boundary mismatch conservatively where registration is uncertain.
- In new modes, keep `slides/frame_NNNN.jpg` as the **processing image** (cropped when geometry is verified; flagged full-frame fallback otherwise). Use a separate local `slides_original/` directory for full source-resolution representatives and `slides_review/` for suppressed or uncertain candidates/evidence when necessary. These are proposed managed output directories, not extra entries in `slides/`. Originals are deliberately retained on persistent storage, not every sampled image.
- Keep legacy keys `slide, filename, first_ts, timestamp, time_str, group_size`. Maintain `first_ts` and `timestamp` as the first and last **observed** sample of the occurrence, for existing OCR consumers. Add `representative_ts` explicitly when choosing an earlier/better frame. The filename corresponds to the actual selected sample; the occurrence end must never move backwards just because an earlier image looks sharper. Add explicit `end_exclusive` (next state boundary or duration) and ROI/quality/review references as additive metadata. Update downstream consumers deliberately if/when they adopt the new end field. Test that OCR/grounding still use occurrence times, not representative time.
- Use the common original recording timeline, not independent zero-based audio/video clocks if the streams have offsets. Preserve the old sample grid on normal inputs; test actual frame timestamps, VFR, initial offsets, short clips, missing frames and EOF. Do not claim sub-second precision from 1-second sampling. Keep the representative time and the true sampled presentation interval distinct.
- Unknown geometry: retain a local full-frame candidate (or explicit still-available original) and flag it for human review; no automatic deletion and no using uncertain prior geometry. Do not treat unknown as `no_presentation`.
- Cropped output helps minimize unwanted personal information but is not a privacy guarantee: chat/toasts can overlap content. Originals, uncertain frames and unreviewed full-frame OCR are private evidence. The canonical WORK package and its private NAS review copy use one slides directory with canonical crop names, original representatives suffixed `-uncrop.jpg`, and one review table. Full-frame OCR is discarded after validated finalization and can be regenerated from the originals. The study repository receives finalized WORK artifacts with the originals and processing state excluded by Git ignore rules; the NAS review TSV is committed separately before LLM analysis. Only accepted crops should be embedded. No meeting UI, source media, meeting URLs/credentials, participant lists or unreviewed fallback material belong in the study package. Keep originals accessible for correction. Review exported images using a local contact sheet (all representatives, with timestamps and the crop/overlay decision), not only the first frame of a layout. Prefer another unoccluded real sample in the same occurrence if available. An unresolved crop is fail-closed for study image export: emit an explicit timestamped missing-image/review marker and keep associated transcript text; never quietly embed the full-frame fallback.
- Record provenance and counts (sampled, grouped, selected, uncertain, suppressed, failed). Stage results in a private work area, validate all referenced files and JSON, then publish a complete result with an atomic manifest/commit marker and protected prior output. A failed stage must not make stale OCR appear current. Refuse collisions with user-supplied files and prevent simultaneous writes to the same output directory. New mode must not quietly accept a truncated stream as complete.

## 5. Implementation stages and acceptance gates

Make small, independently testable commits. Each stage reports changed files, commands, results, limitations, and the next gate. Do not implement all automation or alter the ASR pipeline in one commit.

### ROI-0 — Baseline and fixtures (audit partly completed)

- Use the current branch; rerun foundation/chunk, packaging, path containment and provenance tests and any affected upstream tests. Run a legacy extraction and OCR on the known 17:59 recording using the exact benchmark parameters, in a new output directory.
- Prepare local, hand-labelled reference intervals and actual presentation rectangles for the five content states and the chat-open variant. Annotate screens/overlays and uncertain boundaries separately. The existing 11-frame archive is useful for still-image geometry and OCR tests, but insufficient to validate temporal discovery. Use raw video locally for the timeline.
- Add synthetic non-personal fixtures: same slide shifted/scaled, identical template with changed bullet, image-only slide, cursor, slide build and short slide. Real Zoom/Teams files and screenshots with identifying UI stay outside Git; use anonymized test fixtures where appropriate.
- Measure wall time, process RSS, cgroup peak, scratch high-water mark, expected/observed sample count, group count, and OCR anchors. Confirm current Python, FFmpeg and installed `cv2`/NumPy distributions without replacing the working environment. The packaging test requires requirements lists to match `pyproject.toml`.

**Gate:** reproduce the 11-group reference for comparison (or document decode differences), all actual presentation states retained, confirmed metadata contract and recorded baseline. Group count is diagnostic only. No performance number for the 1 s ROI path is assumed from the old 5 s measurement.

### ROI-1A — Bounded frame reader and grouping, no new ROI inference

- Factor comparison/grouping so individual samples can be consumed sequentially while retaining the same step/drift thresholds and first/previous hashes. Keep only the active group's metadata and a constant number of full-size images; no all-frame lists or unbounded subprocess output/log buffers.
- Use a bounded FFmpeg pipe/reader (e.g. known-size raw frames or a correctly framed image stream) or small quota-controlled blocks. Validate frame dimensions/order/PTS, cap queue/working sizes and stop child processes on failure. Preserve grouping state across block boundaries. Select the last member initially to isolate reader changes. If scratch files are necessary, use per-run private tmpfs directories and explicit capacity checks; clean them on normal failure/exit, diagnose stale directories after SIGKILL.
- Keep the old implementation available for direct A/B regression. Retain representative JPEGs and stage publication under the output directory, not every sample. Persist progress/checkpoint metadata where useful, but a full resumable ROI implementation is not required for this stage; never label a partial extraction complete.

**Gate:** equivalent grouping/timing to legacy for the same sample sequence and settings, including near-threshold, gradual drift, short file and >9,999-frame cases. Validate memory on the current host with at least one long video or reproducible long synthetic stream. A nominal 3 h × 1 fps gives 10,800 samples: storing raw RGB 1920×1080 samples alone would occupy about 63 GiB; even storing all JPEGs scales with duration. Streaming should bound frame storage independently of recording duration. Initial engineering targets (to benchmark, not measured promises): slide reader + grouping cgroup/job peak below 2 GiB and per-run temporary-image quota at most 512 MiB by default, configurable; no persistent per-sample files. Temporal metadata may grow modestly with sample count. Use a separate systemd unit or cgroup for stress testing with the existing LXC limits.

### ROI-1B — ROI model, manual crop and normalized comparison (first usable improvement)

- Implement validated rectangle model, sidecar serialization/replay, and timed manual overrides. Use Pillow/NumPy for rectangular operations; no OpenCV dependency needed for this step.
- Normalize before hash comparison, with the full content ROI as hash input. Keep the current step/drift comparator. On a shift/resize/layout change with correctly mapped content, compare normalized images rather than screen positions. Do not unconditionally split or merge because a layout ID changed; uncertain alignment falls back conservatively.
- Publish cropped representatives and originals, preserving the existing OCR schema, filenames and occurrence times. Run the existing Tesseract backend against the cropped images.
- Use explicitly annotated content rectangles for the initial benchmark, not the old central detection ROI. Keep the full-slide illustrations, labels and closing screen.

**Gate:** all five reference states retained, no clipping after manual crop, no meeting/browser UI in any eligible image, meaningful OCR anchors recovered. A synthetic identical translated/rescaled slide may remain as two clean images; synthetic same-template changed body must remain distinct. Accept clean duplicates from chat resize rather than raise thresholds globally. Do not pass manual crop tests by stripping off legitimate footer or border text. A fixed rectangle is enough for a stable layout; provide timed manual overrides for additional layouts rather than waiting for perfect automation.

### ROI-2 — Automatic candidate geometry and evidence (screen recordings)

Start with generic shared-screen geometry; Zoom/Teams profiles are optional hints, not required classifiers.

1. Sample scaled frames across the **whole timeline** (e.g. max long side 640 px, start with 1 s samples; optionally score geometry every 5–10 s plus change triggers). A small distributed reservoir of 30–60 frames is useful for bootstrapping priors, but not enough to detect transient layouts or brief presentations. Do not rely only on already deduplicated representatives.
2. Use spatial boundaries (persistent horizontal/vertical edges, Canny, contour/line candidates and rectangle proposals), texture/edge structure and surrounding UI/letterbox patterns. Include a full-frame candidate. A background motion map is auxiliary: persistent motion may belong to a webcam, and a slide may stay unchanged for most of a lecture. Use two timescales: transient/frequent motion versus intermittent coherent content changes. Compute evidence in local layout windows; don't combine unrelated geometries into a single global mask.
3. Score candidates using boundary support, temporal consistency, area, content coverage, plausibility and ambiguity versus the next-best candidate. Treat aspect ratio/centrality as soft priors only, and penalize candidates that cut text/visible content or correspond to a participant tile, interior chart, browser chrome or window frame. Use a conservative enclosing rectangle where multiple close boundary candidates remain plausible. Record reasons, rejected candidates and score margin; a heuristic confidence is not a probability.
4. Optional geometry profiles (`layouts/*.json`) describe expected relative ROI, tolerances and optional contextual clues for meeting layouts. Calibrate only on available reference recordings; never hardcode guessed Teams coordinates. Do not rely on exact UI screenshot/template matching, theme or brand recognition. A useful presentation may be a document, application, whiteboard or desktop rather than a 16:9 slide.
5. Produce candidate geometry/evidence first, **shadow mode**: report how automatic geometry compares to manual/reviewed boxes before using it for production crop. For ambiguity, return unknown rather than a forced crop. A conservative padding is acceptable only inside verified presentation boundaries; neither UI inclusion nor clipping is a successful crop. For the exam MVP, prioritize suggesting rectangles per stable layout for fast human confirmation; automated classification of every transient UI state is not a prerequisite.

**Gate:** all five reference states preserved; accurate, UI-free rectangles in normal and chat-open layouts, visually checked content coverage; measure per-scene IoU against manual labels (initial target ≥0.90 for confidently accepted rectangular crops) and edge-content recall. IoU alone cannot prove there is no UI leakage. If low-confidence cases abstain, report coverage/abstention separately; an all-unknown system is not a useful detector. Validate at least another distinct screen-recording layout and source geometry before adopting auto mode by default. Teams claims require actual Teams samples; the observed benchmark is Zoom. Manual/review-assisted production may proceed before unattended mode passes.

### ROI-3 — Dynamic layout timeline and normalization-aware grouping

- Cluster compatible geometry observations (IoU and coordinate/scale difference), with local appearance/boundary evidence. Detect transitions via geometry and surrounding layout, separately from slide-content changes. Seek finer 1 s boundary samples around sparse detections; short layout changes must not be ignored merely due to hysteresis.
- Apply temporal stability to **geometry decisions**, not to content retention. A single suspicious geometry observation can be flagged unknown; require multiple consistent observations to promote a new layout, backdate only to evidence-supported times. On a major geometry discontinuity or overlay, avoid reusing the old crop. Preserve uncertain interval candidates.
- Compare normalized slides across layout switches using the existing adjacent step/drift logic. Where resampling or crop differences prevent a reliable match, keep both. Consider a more local/multi-tile or structural comparison, registration, or corroborating OCR only as a separate experiment if normalization alone fails; never merge based on OCR/title alone, nor on similar global backgrounds. Do not globally deduplicate later returns to a slide.
- No content group may span an actual gap in presentation without marking that gap. Always preserve chronological occurrence IDs, not just unique image IDs.

**Gate:** changing geometry alone does not lose content; chat-open D can merge with previous D if the pixels align reliably; real adjacent changes A–B–C remain separate. Fullscreen/browser switch, return to old layout, short overlay, same slide used later and animated builds covered in tests. Report timeline boundary error and any remaining duplicates; within one nominal sample for unambiguous transitions is an initial goal, not a promise for every video.

### ROI-4 — Absence detection and best representative (safe cleanup)

Absence detection and quality ranking are independent and should be tested independently.

- Introduce conservative positive evidence for `no_presentation`: meeting waiting/exit/gallery states corroborated by their context and the absence of shared content. A blank or image-only slide, shared live demo, document with little text, or occluded presentation is not sufficient evidence for absence. A temporal duration threshold or OCR length alone is not a deletion rule.
- Initially keep every candidate and assign status; then allow explicitly enabled suppression from the **active slide list** only for confirmed absence. Persist local representative and timing in review metadata for suppressed candidates, keep source available, include review/override path. Unknown remains recoverable and is never silently removed; an all-no-presentation result is explicit, not reported as successfully extracted content.
- Select a real frame from the same verified content occurrence: prefer complete/unoccluded ROI, large native presentation area, no transition/toast, then relative sharpness and stability. Sharpness alone can prefer noisy/overlay-heavy frames. Compare quality on the normalized ROI; rank only a bounded top-K (e.g. K=3), with the latest stable state/development of a build as the tie-break. If content materially changes, split rather than selecting away the earlier state. Keep truthful representative timestamp. Avoid automatic pixel-median synthesis in MVP: it can erase meaningful animations, text, pointers or generate non-existent frames.
- Do not target five slides or any reduction percentage. Retain as many clean, useful presentation images as needed. If meeting screens remain ambiguous, include and flag them locally rather than misclassify; exclude unverified/UI-contaminated images from the study pack while preserving their timeline and recoverability. Fine-grained deduplication and unattended absence detection can wait until after usable notes are delivered.

**Gate:** all actual slides retained with clean and legible representatives; no false suppression on labelled presentation, especially medical images and short/blank/animated content. Report any extraneous groups. User review confirms any automatic exclusion and export reviewability until the classifier has adequate validation.

### ROI-5 — Integration, end-to-end verification and handoff

- Rerun local Tesseract `pol+eng`, PSM 11, four threads on normalized representatives. Compare text against manually transcribed slide anchors, correct accents and terminology, and compare image-only labels visually. Track UI leakage separately and keep the original OCR schema; optional Latin and alternative PSM remain experiments.
- Check no changes to audio/ASR chunk checkpoint behavior; link slides to existing transcript using original recording time. Confirm timestamps on both sides of a slide/layout transition. Validate legacy and new paths, replay with manual overrides, recomputation/invalidation of stale OCR and safe failure when scratch is full or output contains foreign files.
- Produce a local review report with timeline, ROI/quality/confidence, small previews (private), counts, ambiguous/suppressed items, wall time, cgroup/RSS and scratch peak. Review locally before exporting. The existing JSON/TXT and slide artifacts can be collected even before ROI is ready. Markdown authoring is the responsibility of the separate LLM study project.

**Gate:** successful manual/review-assisted mode on the labelled local benchmark, no lost content or meeting UI on accepted images, uncertainty visibly recoverable, bounded execution demonstrated, correct OCR integration and timestamps. Local collection must work even when automatic ROI is unavailable. Auto stays opt-in until diverse real recordings pass. Document residual limitations and how to override. No web UI or NAS integration required to pass this milestone.

## 6. Deferred extension — camera recordings

Preserve the model's quadrilateral capability, but do not delay the screen-recording MVP for camera support. The source video may have perspective distortion, moving people, partial obstruction, glare, rolling exposure, zoom and varying lighting.

1. Manual four-corner calibration, optional time intervals; normalize with a validated perspective transform (`getPerspectiveTransform`, `warpPerspective`). Preserve plausible aspect ratio based on user calibration/geometry; never force every source to 16:9. Fail safely on invalid/cropped-off corners.
2. Optional automatic quadrilateral proposals from boundaries, temporal support and geometry. No assumption that the largest quadrilateral is the screen.
3. Optional corner tracking via feature correspondences/optical flow with periodic re-detection; on tracking loss or camera movement, return unknown and request/replay a new calibration.

Test these separately with fixed and moving camera samples, not with the noisy audio-only lecture. Speaker diarization/separation, noise enhancement, automated course classification, SMB/NAS import/export and web UI are separate roadmap items.

## 7. Dependency and performance policy

- Manual processing uses dependencies already in the project (Pillow, NumPy, FFmpeg, Tesseract). Automatic detection may use OpenCV if the current LXC environment supports it. `cv2` is not a declared direct dependency in the reviewed requirements; inspect actual installed distributions (including RapidOCR's transitive dependencies) before choosing one compatible package. Do not install conflicting OpenCV wheels that expose the same `cv2` namespace or upgrade NumPy/PyAV/ASR dependencies blindly. If a package is added, update the matching dependency declarations and test `pip check` plus imports in Python 3.12. Missing optional detection support must be explicit, with manual/legacy still usable.
- Keep OpenCV/FFmpeg thread limits configurable/benchmark-driven. CPU availability from the cgroup/affinity should be respected; do not assume all host threads are available. Measure job-level memory including decoder, OCR subprocess and tmpfs (process RSS is insufficient). Use the 8 GiB LXC baseline unless the operator changes it; tmpfs advertised capacity is not the container's actual available RAM.
- Do not use staging as an excuse to persist thousands of small transient JPEGs on ZFS or on SMB. Permanent representatives, source, transcript/checkpoints, metadata and logs remain persistent. Use a separate output per recording, no automatic NAS writes in this milestone.

Official technical references for implementation (APIs are feasible; they do not prove detector accuracy):
- [FFmpeg filters — fps and timestamp handling](https://ffmpeg.org/ffmpeg-filters.html#fps)
- [FFmpeg formats — image2/image2pipe](https://ffmpeg.org/ffmpeg-formats.html#image2_002c-image2pipe)
- [OpenCV contour detection](https://docs.opencv.org/4.x/df/d0d/tutorial_find_contours.html)
- [OpenCV Hough line detection](https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html)
- [OpenCV Python wheel installation guidance](https://pypi.org/project/opencv-python-headless/)

## 8. Regression matrix and promotion criteria

| Scenario | Required behavior |
|---|---|
| Known Zoom video, 1 s, five labelled slides | 5/5 recall; all text/medical image labels intact; closing slide retained. |
| Same content moved/scaled, chat open/closed, fullscreen/browser | Every exported image is UI-free; clean duplicates are allowed regardless of whether alignment succeeds. |
| Same background/template with changed bullets, short slide, build, image-only slide | Distinct meaningful states retained; no OCR-only deletion/merge. |
| Webcam/gallery/meeting entry/exit | Geometry/absence evidence and recoverable local candidate; never embed meeting-only or unverified screens in study notes. |
| Shared app/document, portrait/4:3/16:9 | Content preserved; no forced aspect ratio or cut footer. |
| Low confidence, occlusion, invalid rectangle | Explicit uncertainty/manual override; no silent stale crop. |
| Repeated slide at non-adjacent times | Separate chronological occurrences. |
| VFR, audio/video offset, short file, >9,999 samples, incomplete decode | Correct order/timestamps, explicit failure/uncertainty, no partial success. |
| Long recording, scratch quota, interrupted job | Bounded working set, no ZFS spill, last valid results protected. |
| Legacy invocation and downstream OCR/grounding | Same schema and compatible behavior, no ASR regressions. |
| Source data package | Existing timestamped JSON/TXT, reviewable ASR alternatives, slide timing and OCR, approved UI-free images for the external study project; unresolved material stays local. |
| Multi-lecture batch | Isolated output directories, reusable validated ASR artifacts, explicit per-lecture status and retry; one failure does not invalidate completed lectures. |
| Camera recordings | Deferred validation, separate tests. |

Primary quality metrics are UI-free exported image rate (required 100% in the reviewed pack) and manually labelled content-state recall/coverage, not number of JPEG files. Report the proportion of expected presentation occurrences with an approved image and all unresolved intervals, so that excluding all difficult frames cannot create a misleading perfect cleanliness score. Record false merges/missed states, extra occurrences, crop IoU and edge-content coverage, presence-classification precision/recall, unknown duration, OCR anchor accuracy/ UI leakage, timestamp errors, wall time, sample rate, peak cgroup memory and scratch bytes. Count uncertain and suppressed candidates explicitly. Do not infer word error rate, detector accuracy or production readiness from a single recording.

## 9. Exam MVP — collect source artifacts now

Do not implement an intermediate Markdown exporter on the LXC. Existing
artifacts are sufficient for timestamp-based grounding by the separate LLM.
For each recording retain locally:

- `transcript.json`, `transcript.txt`, `asr_suspects.json` (structural review flags)
- `asr_audit/` for completed chunked jobs, alongside local original checkpoints
- `slides/timestamps.json` and representative JPEGs
- `slides_raw.json`

Source artifact collection begins before ROI automation. Full-frame
representatives and raw full-screen OCR remain local until reviewed;
manually crop/replace images (preserving filenames and timestamps) and
rerun OCR as necessary. Do not upload unreviewed meeting UI, names,
credentials, source audio/video, or temporary artifacts. The operator
chooses material suitable for a separate private study repository.

The study project uses the existing JSON and TXT timestamps to align
transcript excerpts with slide occurrences. It creates individual
lecture Markdown notes with relative image references, subject indexes,
cumulative compendia, exam revision sheets, lecturer hints with timestamps
and predicted questions. Distinguish explicit lecturer exam hints from
AI-generated predictions. Subject assignment is manual initially.
Keep processed source artifacts separate from LLM-authored notes so
regenerating a crop or OCR cannot overwrite the notes.

## 10. Execution order

| Priority | Task | Deliverable |
|---|---|---|
| 0 | Preserve pre-repair ASR and overlap alternatives | Retrospective audit files from completed chunk jobs; see local MVP doc |
| Immediate | Collect existing JSON/TXT, OCR and slide data | Local reviewable lecture source packages |
| Validated pilot | ROI-Z0 (see section 2A) | Zoom banner-driven crop proposals and fresh OCR, tested on both LXC layouts |
| Next | ROI-0 and smallest safe ROI-1A/1B path | Bounded extraction, manual/reviewable UI-free crops |
| Then | ROI-2 / essential ROI-3 | Automatic rectangle suggestions and layout changes |
| Later | Remaining ROI-4/5 refinements | Reliable cleanup and integrated validation |

Process recordings independently; do not re-transcribe them when ROI
changes. Camera-recorded video, diarization, automatic subject scheduling,
web UI and NAS integration are separate projects. Automatic deduplication
of all layout variants is not required for exam prep. Clean duplicate
slides are acceptable. The primary visual goal remains UI-free images
with complete presentation content.

The priority-zero utility is independent of ASR decoding. Except for ROI-Z0, the ROI APIs, automated review and resource targets in
this plan remain unimplemented until their respective gates pass.

