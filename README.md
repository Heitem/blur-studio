# Blur Studio

Blurs faces and licence plates in dashcam and travel footage, and lets you review and
correct every blur by hand before rendering.

- `blur_privacy.py` - the detection and blurring pass, from the command line
- `blur_studio.py` - the window for reviewing, correcting and rendering (`blur_studio.bat`)
- `studio_theme.py`, `studio_widgets.py`, `studio_titlebar.py` - the window's colours, icons,
  timeline, region list and title bar
- `studio_setup.py`, `studio_models.py`, `studio_tasks.py`, `components.py`, `model_store.py` -
  the Downloads window
- `studio_marks.py` - marking by clicking, and tracking all marks
- `sam_follow.py` - follows one plate or face through its whole pass with SAM 2.1
- `train_plates.py` - trains and evaluates a plate model on your own hand-placed boxes

It started as part of a fork of
[mazsola2k/ai-video-editor](https://github.com/mazsola2k/ai-video-editor) and was
moved here with its history once it no longer depended on the editing pipeline.

## Install

Windows 10 or 11 and an NVIDIA GPU with a CUDA 13 driver. About 10 GB of free space to install, 6 GB once done.

1. Download `BlurStudio-<version>.zip` from the
   [releases](https://github.com/Heitem/blur-studio/releases) and unpack it into a folder
   you can write to, with a short path such as `C:\BlurStudio`.
2. Start `Blur Studio.exe`. The first time it opens a window that downloads what it runs
   on: PyTorch with CUDA, the detection and tracking libraries, ffmpeg and the models,
   about 3.8 GB in all. Python is included, and nothing is installed outside the folder.

The same window is under **Detect > Downloads...** later. It shows what each part takes
on disk and can uninstall it, and **Change folder...** keeps the models elsewhere, moving
the ones already there if you like (remembered in `settings.json`). Large downloads carry on where
they stopped, and the big files are pinned to one version and checked before use
(`components.py`, `model_store.py`).

## Running from source

Python 3.11, and ffmpeg on the PATH.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Then start `blur_studio.bat`. `make_release.py <version>` builds the zip above into `dist/`.

| File | Used for | Source |
|------|----------|--------|
| `models/license_plate_yolo11x.onnx` | plates | [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) |
| `models/face_yolo11l.onnx` | faces | [deepghs/yolo-face](https://huggingface.co/deepghs/yolo-face) |
| `models/sam2.1-hiera-large/` | following a plate or face | [facebook/sam2.1-hiera-large](https://huggingface.co/facebook/sam2.1-hiera-large) |
| `models/text_detection_en_ppocrv3_2023may.onnx` | plate text fallback | [opencv/text_detection_ppocr](https://huggingface.co/opencv/text_detection_ppocr) |
| `models/checkpoints/` (Faster R-CNN), or torch's own cache if it is already there | cars and people | torchvision |

## Marking plates and faces, then tracking them all

1. Open a video and press **M** (or **Mark** in the toolbar).
2. Click each plate or face once, or draw a box round it. **1** marks plates, **2**
   faces. Marking is instant and works while the video plays. Click a mark again, or
   Ctrl+Z, to take it away; **N** and **Shift+N** step through them.
   The **Marks** tab on the left lists them all with how each went (To track, Tracked,
   Check, Failed). Click one to go to its frame, Del to remove it.
3. Press **Track** (Ctrl+T). Each mark is snapped to the detected plate or face and
   followed by SAM both ways until it leaves the picture, one after another, in the
   background. More marks can be placed meanwhile and join in. Esc or Stop ends it, and
   what is left can be tracked later.

A subject marked twice is followed once, and one that is already blurred is skipped. At
the end it lists the marks to check: those that failed, and those where nothing was
detected under the click. The marks are kept in `blur_marks_<video>.json` beside the
video, the regions in the report once saved (Ctrl+S).

## Working from DaVinci Resolve markers

Mark every plate (yellow) and face (purple) on the timeline in Resolve and export the
markers as CSV. Then either:

- **Detect → Analyse at Resolve markers...** in Blur Studio, or
  `python blur_privacy.py --video edit.mp4 --markers markers.csv`: one region per
  marker, found by the detector and followed by SAM until it leaves the picture.
  Markers where nothing was found, or where several candidates were close, are listed
  at the end.
- **Markers → Load Resolve markers...**, then **N** / **Shift+N** to step through them;
  click the plate or face at each one and SAM follows it.

The marker times are timeline times, so use the export of that same timeline. If the
timeline does not start at 01:00:00:00, pass `--timeline-start`.

## Tests

```powershell
.venv\Scripts\python tests\run_all.py
```

The suites cut their clips from a source video; set `BLUR_TEST_SOURCE` to its path.

## Blurring Faces and Licence Plates

A standalone pass that anonymises a video and reports exactly where it acted. It is
independent of the editing pipeline - run it on a source clip or on a rendered edit.

```bash
# Detect and report only, no rendering
python blur_privacy.py --video drive.mp4 --dry-run

# Detect, blur, write the copy and the report
python blur_privacy.py --video drive.mp4
```

Both a console table and a JSON report land in the video's output folder:

```
kind        start       end     dur  region x1,y1,x2,y2         conf
plate     0:18.00   0:18.75    0.8s  852,1579,1175,1761         1.00
face      0:14.00   0:14.75    0.8s  193,1351,310,1408          0.68
blurred time: 10.0s of 20s (50.0%)
```

Options: `--no-faces`, `--no-plates`, `--sample-interval SECONDS`,
`--blur pixelate|gaussian`, `--output`, `--report`. Geometry and blur strength live
under `privacy` in the config.

Detection uses purpose-trained models, both run through OpenCV's DNN module so
there is no extra Python dependency:

| What | Model | Size |
|------|-------|------|
| Faces | YOLOv11-face (`yolov11l-face/model.onnx` → `face_yolo11l.onnx`) from [deepghs/yolo-face](https://huggingface.co/deepghs/yolo-face) | 97 MB |
| Plates | YOLOv11 fine-tuned for plates (`license-plate-finetune-v1l.onnx`) from [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) | 97 MB |

YuNet (230 KB, from [opencv_zoo](https://github.com/opencv/opencv_zoo)) still works
as a fallback if no YOLO face model is present, but it is not the default any more.
Compared on real dashcam frames the two find the *same* real faces at similar
confidence - what differs is how they fail:

| | false positives |
|---|---|
| YuNet | a road sign at **356px**, car bodywork at 71px (conf 0.80), foliage at 76px - all above the size gate, so they survive it |
| YOLOv11-face | blobs of 13-23px - all below the gate, so they are filtered automatically |

Same recall, but one detector's mistakes are removable and the other's are not.
Set `face_detector` to `yunet` to go back.

Both live in `models/`, which is gitignored; Blur Studio downloads them (Detect >
Downloads...).

Plates are detected on **overlapping tiles** of the frame. A plate is a small
object, and shrinking a 4K frame to the detector's 640px input leaves too little of
it: whole-frame inference found a plate at 0.41 confidence, tiling found the same
one at 0.66 and matched its hand-measured position to within a few pixels. Tiles
overlap so a plate straddling a seam is not missed, and NMS removes the duplicates
that creates.

Between detections each region is carried forward by **optical flow**, so the blur
stays on the subject rather than lagging behind it. Holding a region still does not
work on dashcam footage - a car crosses much of the frame in under a second.

**Tracking is switched off when detection runs on every frame.** It exists only to
bridge the gap between sampled frames; with no gap it contributes nothing but error.
A car passing close crosses ~230px per frame, far beyond what the optical flow
window can follow, so the median shift is noise - on one measured frame it carried a
region 86px to the *right* while the car went left, parked it on a wheel arch, and
left it there blurring alongside the correct box. That is what blur bleeding outside
the plate looks like. A drifted region also stops overlapping the detection meant to
replace it, so the two accumulate; the replacement test now compares grown boxes so a
stale copy is absorbed rather than kept.

**Detection is sampled, masking is not.** `privacy.sample_interval` sets the gap
between analysed frames; every frame of the output is masked, with regions carried
between detections by the tracker. Set the interval to `0` (or pass `--every-frame`)
to analyse every frame. On the GPU, with context pruning, that is about 0.26s per 4K
frame - roughly 6 minutes for a 60s clip, against 108 before the detectors were moved
off the CPU.

Sampling was never the main source of unblurred frames, though. Traced across one
car's approach, its plate was found on **every** sample and rejected on most of
them:

```
 9.17   40px  too small      10.42   40px  too small
 9.38   47px  too small      10.63   48px  too small
 9.58   57px  too small      10.83   60px  too small
 9.79   73px  not legible    11.04   81px  not legible
10.00   99px  BLURRED        11.25  109px  BLURRED
10.21  144px  BLURRED        11.46  155px  BLURRED
```

Analysing five times as many frames only rejects five times as many. So once any
frame of a subject is confirmed, `rescue_confirmed` blurs the neighbouring frames
that found the same thing and extends outwards while the detections keep
overlapping. Legibility and shape rejections are eligible; "no vehicle there" is
not - no neighbour turns a tree into a plate.

Shape is eligible because a plate **leaving the frame** is clipped, and the part
still visible is the wrong shape through no fault of its own. `plausible_shape`
already ignores the aspect bound that clipping invalidates - cut off left or right
the true aspect is at least what was measured, so only the upper bound still means
anything - but the surviving sliver then fails on width instead, and only the chain
from the confirmed frames beside it gets it blurred.

The chain has to allow for motion. A car drawing alongside covers 250px in a single
frame, more than its own plate is wide, so a fixed overlap slack cannot reach from
one confirmed frame to the next and the chain breaks exactly where the subject is
closest and most readable. `rescue_motion_slack` (1.0) widens the search by one box
size per frame of gap. One frame at 34.3s, sitting unblurred between two blurred
ones, needed all three of these to be covered.

The two settings need each other. At 0.2s a car moves too far between samples for
the boxes to overlap, and the chain barely extends; at one-frame spacing they
overlap every time. On a 3s clip with two cars passing, coverage went from **34% of
frames to 83%**, the remaining 17% being after both plates had left the frame.

Regions below either bar are reported and left alone, because blurring what nobody
could identify only damages the picture:

| | Minimum width | Minimum sharpness |
|---|---|---|
| Face | 30px | none |
| Plate | 70px | **300** |

**Sharpness, not size, decides whether a plate is readable.** Every plate detected
in a minute of real 4K footage measured 72-146px wide, so width said nothing useful.
Sharpness separated them completely:

| | normalized sharpness |
|---|---|
| Characters discernible | 375 - 689 |
| Washed-out blob | 3 - 232 |

Nothing landed in between, so the threshold sits at 300. Raise it to blur less,
lower it to blur more; `--contact-sheet` prints each detection's measured sharpness
next to its crop, which is how to re-derive this for different footage.

**That threshold only holds for cars seen head-on.** It was derived from them, and
it does not generalise: sharpness falls with contrast as well as with focus, and a
plate on a car passing at an angle is skewed *and* in shadow. Across 28 further
candidates a 139px plate scoring **84** had legible digits while a 90px plate
scoring **244** was mush. Width separated that set far better - every readable plate
was 108px or wider, the widest unreadable one 132px - so a plate at least
`plate_readable_width_px` (135) across is taken as readable without consulting
sharpness at all. Past that width there are enough pixels per character.

**Faces get no sharpness test, because the measure runs backwards on them.**
Laplacian variance rewards high-frequency detail and skin has almost none, so over
the same minute of footage:

| | normalized sharpness |
|---|---|
| Plainly recognisable face | 1 - 11 |
| Windscreen reflection, roadside tree | 106 - 652 |

An 8.0 floor - imported from the plate work without re-measuring - therefore
selected *for* foliage and *against* people. It discarded eight identifiable faces,
including a 68px one at 0.81 confidence rejected as "not legible (sharpness 4)",
while passing the reflections. Size is the only legibility proxy a face gets;
whether the region is a face at all is settled by geometry instead.

Sharpness is Laplacian variance measured *after* resampling the region to a fixed
128px width. On the raw crop it is meaningless here - it rises with contrast and
falls with area, so a 20px patch of roadside clutter scored 18000 while a 566px
stretch of smooth car body scored 20. Normalising the scale first inverts that into
the distinction actually wanted: a large sharp plate keeps its edges when scaled
down, a tiny or smeared one turns to mush when scaled up.

**Two detections on one frame never displace each other.** The renderer drops a
region that a newer detection has superseded, which is how a blur that drifted off
its subject gets absorbed rather than left behind. That test used to consider every
active region, including ones seeded on the very same frame - so when the detector
returned both a plate and a smaller box inside it, the second evicted the first and
only the smaller area was blurred. Several plates came out with half their
characters still readable. Eviction is now limited to regions from earlier frames,
and `_merge` absorbs a box that sits ≥80% inside a larger one of the same kind, so
the redundant pair rarely reaches the renderer at all. NMS alone does not catch
these: a 55px box inside a 158px plate has an IoU of about 0.35, under the 0.4
threshold, so both survive.

**Single-frame holes are bridged.** A plate visible across twenty frames is
occasionally missed on one of them, and the blur flicks off for 1/24th of a second.
The rescue pass cannot help - it promotes rejected candidates, and on these frames
the detector returned nothing to promote. Over a 60s clip, 16 frames sat unblurred
between two blurred ones; 12 had the same subject either side and 6 of those had no
candidate whatsoever. Two detections of one subject a frame or two apart bracket
where it was in between, so `bridge_gaps` interpolates rather than tracking, which
guesses forward from one end and drifts. That took the holes from 16 to 2 - the
remaining two sit between two *different* subjects, where interpolating would be
inventing something.

**A text detector catches plates the plate detector cannot see.** The three
`license_plate_yolo11*` files are one model at three sizes - same training data,
same blind spots - which is why all three return *nothing at any confidence* on a
dusty truck whose plate a person reads at a glance. PP-OCR text detection (2.4 MB,
through OpenCV's own `TextDetectionModel_DB`, no new Python dependency) boxes that
same plate at **0.96**. It is a different signal: the plate is legible characters,
whatever it looks like to a model trained on plate photographs.

It is not a plate finder on its own, and two measurements say why. On a whole
2560-wide frame it finds **nothing** - the model works at a fixed 736px input, so a
plate shrinks to a couple of dozen pixels; it has to be handed a vehicle crop. And
it fires on any text: on one truck it boxed the reflective hazard panels at
0.77-0.90 and missed the plate. Taking those *instead* of the presumed zone made
coverage worse, 215 frames down to 171. The markers measured 12px where the plate
measured 43px on the same vehicle and 33-69px on a van, so `text_min_width_px` (40,
scaled with the frame) separates them, and the box must also sit in the plate band
and have plate-like proportions.

So the order is: plate detector, then text in the plate band, then the presumed zone
- each a coarser answer than the last. Measured across four clips, adding the text
pass kept every frame that was covered before and cut blurred area sharply, because
a box on real characters replaces a band across a whole vehicle:

```
                 frames   text  zone   blurred area
  4K roadside      91      15    63     14.0 -> 9.1 Mpx
  7:04            120      38    91            7.3 Mpx
  41:59            63     101    39            4.0 Mpx
```

**The text pass reads the plate band close up, in tiles.** PP-OCR works at a fixed
736px input, so handing it a whole vehicle *shrinks* the plate rather than showing
it. On the van at 42:00 the carrier crop scaled by 0.98-1.37 and the model returned
a fragment of the digits on two frames and nothing at all on a third - which is why
the plate stayed half covered no matter what the filters downstream did. Cropping
to the band a plate can occupy and sweeping it in overlapping 320px tiles scales
the same plate up by 2.3x, and the trailing character comes back at 0.95-0.98:

```
                              carrier crop        band, in tiles
  scale applied to the plate    0.98 - 1.37         2.3
  trailing character found      0 of 6 frames       5 of 6 frames
```

It costs two or three text inferences per vehicle instead of one, and only on
vehicles where the plate detector found nothing.

**A vehicle shows one plate, so only one row is kept.** Reading the band closely
enough to find the plate also finds the manufacturer's badge and the model name
beside it. Measured on the van: the plate row came back 127-130px wide against
41-57px for the badges, so the widest row is the plate and the rest is bodywork
lettering that does not need hiding. On the 7:05 truck this replaces a band across
the whole tailgate with a 131x29 box on `86841 - 72`, hazard panels untouched.

**A plate is one row of text, and it is rebuilt before it is judged.** PP-OCR
returns each character group separately - `98360 | letter | 6` came back as a 53px
box and a 7px box - and `text_min_width_px` (40) was being applied to each piece, so
the digits passed and the trailing character was thrown away. The width floor now
applies to the row, which still has to *contain* a piece that clears it. That second
half is what keeps the reflective hazard markers out: they sit in a line at one
height and merge happily, but at 12px not one of them is plate-sized, where a plate
always carries its digit block.

**The same text detector also finishes plates the plate model cuts in half.**
Moroccan plates read `digits | letter | region`, and the model - trained on
single-block European plates - takes the first separator bar for the edge of the
plate. On a van at 41:59 it returned 81px of a 112px plaque, four frames running:
`98360` blurred, the trailing letter and `6` left perfectly sharp. This is the
"half the plate is blurred" failure, and it is systematic, not a one-off.

Widening by aspect ratio cannot fix it, because the missing part is all on one
side. The plaque's true aspect there is 2.67; growing the box symmetrically to
that still stops **9px short** of the last digit while spilling 40px onto the van.
Growing far enough to reach it (aspect 3.5) covers 41px of bodywork on the other
side - which is exactly the bloated blur the tight `region_margin` exists to avoid.

The search runs in passes, each cropping tight around the box as it currently
stands, and that stepping is the whole trick. A crop wide enough to *reach* a
trailing character is too coarse to *see* it: on the same frame a 237px crop scales
the glyph to 53px and finds it at 0.96, while a 473px crop scales it to 26px and
misses it entirely. Widening the reach in one step made coverage worse on five of
six frames; stepping keeps every look at full resolution and walks along the plate
one character group at a time.

A text row is a box around bare characters, so its height is the glyph height,
where a detector box includes the plaque around them - the same plate measures 2.67
one way and 4.65 the other, so the two sources get their own gates
(`complete_below_aspect`, `complete_below_aspect_text`).

Text detection answers it directly, because it finds the glyphs that were cut off:

```
  frame   detector box      trailing glyph found   completed + margin
    12    1803-1873  (70px)   1887-1896  @ 0.97      1798-1900  (102px)
    13    1832-1935 (103px)   1919-1926  @ 0.96      not run - box already 2.94
    16    1937-2018  (81px)   2032-2039  @ 0.96      1932-2045  (114px)
    20    2128-2203  (75px)   2227-2238  @ 0.98      2122-2244  (122px)
```

Only boxes that *look* clipped are examined - `complete_below_aspect` (2.6) against
a measured median of 2.92 across 12,336 detections - so the cost stays off the ~72%
that already cover the whole plaque, and boxes that are correct are never widened.
Frame 13 above is the check on that: at 2.94 it is left exactly as the detector
drew it, and it needed nothing.

Absorbed text has to sit in the plate's own band (`complete_height_ratio_*`, and a
vertical window a quarter of a box-height either side), or the `RENAULT` badge below
the plate and the model name beside it - both text, both on the same vehicle - drag
the box off the plate. `complete_max_growth` (2.2x) caps the result so one stray box
on a neighbouring car cannot stretch a plate into a banner.

Completion runs *after* every acceptance gate, on the detector's own box. It is a
coverage fix, not a decision: it cannot change what was kept, or the reason recorded
for what was not.

**When neither detector finds anything on a vehicle, its plate zone is covered
anyway.**
Some plates are simply invisible to the model: a dusty truck's plate reads clearly to
a person while all three plate models return **nothing at any confidence**, on the
whole frame and on a tight upscaled crop of the plate itself. No threshold reaches
that. `presume_plate_zone` covers the band a plate can occupy on any vehicle the
plate detector came up empty on and that is close enough to be read
(`presume_min_carrier_width_px`, scaled with the frame).

It is a coarse guarantee, and the measurements force it to be. Confirmed plates sat
0.00-0.45 of the carrier's width off its centre line, so a narrow centred zone misses
them - a first attempt at 0.42 width covered the middle of a truck whose plate was
mounted hard left. They sat 0.40-0.91 of the way down, and the carrier box is not
reliable at its lower edge either: that truck's box stopped *above* its own plate.
So the zone spans the full width of the vehicle and reaches past the bottom of its
box. Vehicles seen from the side are skipped, since they show no plate.

Two honest limits. Coverage still depends on the *vehicle* being detected, and on
that dusty truck the COCO model finds it only intermittently - 45 of 120 frames, and
on one frame calls it a kite at 0.68. Bridging presumed zones across longer gaps
(`max_bridge_frames_presumed`, 12 against 3 for real detections - a coarse band
carried further risks little) takes that to 77 of 120; the remainder is the truck
lost in its own dust, where the plate is not readable either. And the cost is
picture: on a 4s 4K clip, 47 of 136 blurred regions were presumed zones, the largest
737x392. Set `presume_plate_zone` to false to keep only what was actually detected.

**Pixel floors scale with the frame.** Every size threshold here was measured on
3840-wide footage. A plate filling the same slice of a 2560-wide frame is only two
thirds as many pixels, so the same numbers silently reject it - a van's rear plate
measured 57px against a 70px floor, which at that width means 47px. The floors are
multiplied by `frame width / threshold_reference_width` (3840), so they describe how
much of the frame a thing covers rather than how many pixels a particular camera
gave it. On 4K footage the factor is 1 and nothing changes.

**The carrier tests were built for front plates of cars, and it showed.** Across a
64-minute drive, *"does not sit on the vehicle like a plate"* accounted for **7,573
of 12,102 rejections** - by far the largest single reason, and among them were plates
readable at a glance: a Fiat van's rear plate at 0.78 confidence, a Mercedes at 0.79,
a Mitsubishi front plate at 0.78.

The culprit is `plate_min_carrier_depth`. A front plate sits 0.66-0.91 of the way
down its vehicle's box; a **rear** plate on a van or SUV tailgate sits at 0.40-0.51.
A floor of 0.6 cannot hold both. Lowering it outright is not the answer either -
tested at 0.35 it admits sign-writing along a truck's flank, exactly what the floor
was for. But that arrives weakly: the truck lettering scores 0.26-0.41 where the real
plates score 0.74-0.84. So the strict floor applies to a doubtful detection and
`plate_min_carrier_depth_trusted` (0.35) to one above `plate_trusted_confidence`
(0.65). Corroboration is there to prop up weak evidence; strong evidence needs less
of it.

**An edge-clipped detection cannot be judged against its carrier either.** The same
problem that invalidates the aspect test invalidates containment and offset: a
motorbike plate at x=0 sat 80px *outside* the bike's own box and was rejected as
having no carrier at all, though the bike was detected at 0.98. When a region touches
a frame edge the carrier search widens by the carrier's own size rather than the
region's, and the offset test - which assumes a carrier centred where it appears - is
skipped.

**Motorcycles get their own carrier limits.** A plate is a small part of a car and a
large part of a motorbike, so `plate_max_carrier_ratio` (0.45) rejects a bike's plate
outright, and bike plates are often square or two-line rather than the long strip a
car carries. The COCO label travels with each vehicle box, and two-wheelers use
`plate_max_carrier_ratio_two_wheeler` (0.85) and `plate_aspect_min_two_wheeler`
(0.45). Since verified against footage that has them, and the first guesses were
wrong in two places: `plate_aspect_min_two_wheeler` was set to 0.8 from "square-ish"
and real two-line plates measure **0.48-1.24**, so the tallest were still rejected;
and the size and sharpness floors are car figures that a smaller object cannot meet.
Sharpness especially - it is measured after resampling to a fixed width, so a 60px
plate is upscaled and loses by construction against the 72-146px car plates the 300
bar came from. Motorbike plates measure 106-215 there and are legible, hence
`min_plate_width_px_two_wheeler` (45) and `min_plate_sharpness_two_wheeler` (100).

**What a scan actually costs, and where.** Sampled at ten places across a 2h35m
drive, twelve consecutive frames each:

```
  places with no vehicle (5 of 10)     45 ms/frame
  places with vehicles   (5 of 10)    155 - 757 ms/frame
  mean 247 ms  ->  about 19 hours for an every-frame scan
```

On a frame with vehicles the split is context 59ms, plates 135ms, text 137ms. Half a
drive has vehicles in it, so the text pass - reading each vehicle's plate band in
overlapping tiles - is the most expensive thing here. It is also what finds the
plates the plate model cannot see, so it earns its cost.

**The person/vehicle model runs every third frame.** It was answering a question whose
answer barely changes between frames, at 59ms each. `context_interval` (3) re-uses the
previous answer, with the boxes grown by `context_drift` per frame skipped - a
fraction of the box is a fair allowance for movement, because apparent motion and box
size both scale with how close a thing is.

Two things had to be got right. The presumed *zone* only goes on a carrier seen this
frame: it is already a guess about where a plate sits, and placing it on a carried,
over-grown box guesses twice - three of the extra regions that first appeared were
bands of empty hillside. The text pass, which sits in the same branch, must keep
running every frame; gating both together dropped kept regions on one scene from 74 to
24, because on that van the text pass is what finds the plate at all.

Measured end to end on two scenes, scanning every frame: coverage 61 -> 58 frames on
one and 199 -> 210 on the other. The three frames given up are a 40px plate and two
presumed zones sitting on a van's flank after it has passed - less over-blur, not less
coverage.

**The text detector runs on the GPU, through onnxruntime rather than OpenCV.**
`cv2.dnn.TextDetectionModel_DB` is the obvious way to run this model and the slow
one: the pip build of OpenCV carries no CUDA backend, so it sat on the CPU while the
plate and face models - already onnxruntime - ran on the card beside it. The same
model through onnxruntime takes **4.6ms** per 736px tile.

Measured across ten places in a 2h35m drive, changing nothing but the text pass:

```
  text via OpenCV on the CPU       283 ms/frame  ->  22.0 h    7 regions
  text via onnxruntime on the GPU  170 ms/frame  ->  13.2 h    7 regions
```

The model only returns a probability map, so the DB post-processing that OpenCV was
doing - threshold, contours, score, unclip - is done here instead. That is the part
worth distrusting, so it was checked rather than assumed: on six frames the two
implementations return the same number of boxes and the matched boxes agree to
**0.3-0.5px**, and a full scan of two scenes covers exactly the same frames, 58 and
210, none lost or gained. Unclipping a rectangle is the rectangle grown by
`area * ratio / perimeter` on every side, which is what the Vatti offset comes to for
this shape.

It falls back to OpenCV's version if onnxruntime is missing or `use_gpu` is off, and
the detector line at the start of a scan says which one is in use.

**Sampling the text pass was tried and left off.** `text_interval` exists and works,
but it costs what the context saving does not: at every second frame one scene lost 10
covered frames of 210, at every third 23. For a tool whose job is not to miss a plate
that is the wrong trade, so it ships at 1. Turn it up only if a scan's length matters
more than its recall.

**The render never leaves YUV.** Frames used to be decoded to BGR, blurred there
and piped to the encoder as `bgr24`, which meant every frame was upsampled to 4:4:4,
rounded into 8-bit RGB and downsampled again before the encoder saw it. Measured on
six seconds of this footage through the same encoder: **40.0dB encoded straight from
yuv against 37.9dB via bgr24**, and the delivered file measured 37.5 - so the round
trip accounted for essentially all of it.

Nothing in the render needs RGB. Detection ran in its own pass, blurring is per-plane
(chroma is half resolution, so the same box covers half as many samples), and the
tracker wants grey, which is the Y plane already. The loop now decodes yuv420p from
ffmpeg, blurs the planes, and writes yuv420p back. Untouched pixels reach the encoder
exactly as they left the source.

**The quality setting was never reaching the encoder.** `-cq` does nothing to nvenc
unless `-rc` is set too, and `-rc` was never passed - cq 18 and cq 23 came out 0.1%
apart, so the number in the config was decorative. The export block now carries
`rc` and `qp`, and the knob answers: qp 16/20/26 gives 36.3/28.4/19.6 Mbps where cq
18 and 23 gave the same file twice. Default is `constqp` at qp 20.

For scale: the camera records HEVC at 16 Mbps, the Resolve export is H.264 at 118
Mbps, and the render is HEVC. A render is the third generation, not the second.

**A patch could silently do nothing.** Segments were selected for re-rendering by
asking whether one sat entirely inside a patch span, within a millisecond. But a
segment's container is as long as its longest stream, and an audio frame does not end
where a video frame does: a segment whose video ran 8.333333s reported 8.354666s
because one AAC frame hung off the end, failed the test by 20ms, and was copied
through untouched. The output then had the right frame count, the right duration, the
right chapters and no blur, and nothing said so. Segments are now placed by video
duration and chosen by overlap - the spans were snapped to keyframes and the file was
split at those same keyframes, so a segment that touches a span is the segment that
span asked for.

**Chapters and file metadata survive both paths.** They live in the container, and
the video the renderer writes arrives down a pipe that carries neither. A full render
kept them only by accident - ffmpeg falls back to the first input that has any, which
happened to be the file the audio was taken from - and the patcher lost them
outright, because joining the parts builds a fresh container from a list of segments
that has nothing to inherit from. A 2h35m render came out of the patcher with its
three route chapters gone.

Both now name their source: a whole render takes chapters and metadata from the video
it was made from, and the patcher takes them from the render it is patching, which is
the file it is meant to be indistinguishable from. Segment renders are given
`-map_chapters -1` instead, since whole-file chapter times inside a 25-second piece
would place marks outside it. The join also maps video and audio by name rather than
copying every stream, because dashcam files carry data tracks that mp4 refuses to
rewrite.

**Patching a span into an existing render.** `--patch-into BASE` rebuilds only the
`--recheck` spans and stream-copies the rest of a blurred video you already have:

```bash
python blur_privacy.py --video drive.mp4 --from-report ai_output/blur_report_drive.json     --recheck 1:22-1:36 --patch-into ai_output/drive_blurred.mp4 --output drive_v2.mp4
```

Re-encoding a whole file to fix one scene costs an hour on a two-hour video and puts
a fresh generation of compression through footage that was already correct. Spans are
widened to the keyframes either side - the segment actually re-encoded is a little
larger than the one asked for - and everything else is copied.

The split uses ffmpeg's **segment muxer**, and the two obvious alternatives are both
wrong. `-ss` with `-c copy` backs up to the keyframe *before* the one requested: a
tail meant to start at 33.3s began at 25.0s and ran 250 frames long. The concat
demuxer's `inpoint`/`outpoint` leave the stream a few frames out at each join, which
shifted every frame after the first one - measured as 1447 of 1950 frames differing
from the original. The segment muxer cuts where it is told and round-trips exactly.

Verified on a 65s render: patching a 10s span gave 1950 frames and 65.000000s, same
as the base, with the **1450 frames outside the patch bit-identical** (mean pixel
difference 0.00000, not one frame altered) and 499 of the 500 inside changed.

**Rechecking a span.** When a plate is visible in a particular second and was not
blurred, the useful move is not to loosen the whole clip's thresholds but to look
again, harder, just there:

```bash
python blur_privacy.py --video drive.mp4 --from-report ai_output/blur_report_drive.json --recheck 0:34-0:35.5
```

Every frame inside the span is re-examined with the `privacy.recheck` overrides -
lower confidence, lower size floors, no sharpness bar - and its verdicts *replace*
whatever the original scan said about those frames. With `--from-report` nothing
else is re-scanned, so it costs seconds rather than a whole pass. Spans are
comma-separated and read either as seconds or `mm:ss`.

Corroboration is not relaxed by default: a face still has to sit on a person and a
plate on a vehicle, which is what keeps roadside foliage out. Checked against the
TOYOTA tailgate badge that reads as a plate at 0.79 confidence - a recheck over that
span finds nothing, because the badge sits too high on the car whatever the
thresholds say. Set `recheck.require_context` to false to drop even that, and expect
to inspect the result.

A recheck leaves the clip unevenly sampled - dense inside the span, coarse outside -
so the renderer stops tracking a region at **the next frame the detectors actually
examined**. If they looked and did not find the subject there, it is gone, and
carrying the blur further is guesswork. The scan records which frames it examined
for exactly this. Before that, a recheck on top of a 0.5s scan left blurs sliding
onto a wheel arch for the rest of the old sampling gap.

Two ways to check any of this against your own footage:

```bash
python blur_privacy.py --video drive.mp4 --dry-run --contact-sheet
```

`--contact-sheet` writes one image with **every** detection as a labelled tile -
green for what will be blurred, red for what was left alone with the reason printed
underneath, and a cyan outline marking the detection inside each crop. Reviewing all
detections together, rather than sampling a few, is what exposed the false positives
that survived every earlier filter.

The sheet seeks by the **frame index recorded on each detection**, never by
recomputing one from the timestamp. `int(42.083 * 24)` is 1009 while the detector
looked at frame 1010, and one frame of dashcam motion puts something else entirely
under the box: two real faces showed up as foliage and blank sky, and were reported
as false positives on that evidence. Tiles are letterboxed rather than stretched for
the same reason - a 37px face squashed into a wide tile is not recognisable, and the
sheet is the one place it has to be. `--debug-boxes`
instead renders the video with outlines drawn in place of blurs, for checking the
geometry in motion.

**The detectors run on the GPU through onnxruntime.** `cv2.dnn` is the fallback,
not the preference: the PyPI `opencv-python` wheel is built without CUDA, so it
always lands on the CPU however the backend is set. That made the tiled plate pass
**95% of the runtime** while the GPU sat idle apart from the person/vehicle model.

```
                                  cv2.dnn (CPU)   onnxruntime (CUDA)
  Faster R-CNN person/vehicle          0.09s            0.09s
  plate detector, tiled + crops        4.15s            0.41s
  face detector, frame + crops         0.14s            0.02s
```

Install `onnxruntime-gpu` matching the CUDA version torch was built against: 1.31
with torch 2.14.1+cu130, both CUDA 13.0 (1.22 went with the CUDA 12 builds). Moving
from torch 2.6/onnxruntime 1.22 made the plate model about a fifth faster on the same
GPU - 15.4ms per crop in a batch of eight, from 19. Take torch from the PyTorch
index with its `+cu130` label: PyPI's Windows wheels are CPU-only and numbered higher,
so an unpinned install quietly drops the GPU. onnxruntime reuses the CUDA and cuDNN DLLs torch already loads, so
torch has to be imported first, which is why it is imported before onnxruntime and
why its `lib` directory is added to the DLL search path. Without a working CUDA
provider the code falls back to `cv2.dnn` and still runs. `privacy.use_gpu` turns
it off.

**Nothing is inferred where the answer is already known.** With `require_context`
on, a plate outside every vehicle box and a face outside every person box are thrown
out later regardless - so a tile holding no vehicle can only produce detections
already destined for rejection. Measured over a 60s clip: **2.8 of 12 tiles hold a
vehicle, and 35% of frames hold none at all**. Skipping the rest cut detection from
0.469s to 0.158s per frame, a 3x saving, and the kept detections were identical
across 132 frames spanning the clip. `privacy.prune_to_context` turns it off; it is
ignored when `require_context` is off, where the reasoning no longer holds.

Sampling frames adaptively - coarse until something is found, then frame by frame -
was built, measured and removed. It worked, at 950 of 1442 frames analysed and 345s
against 412s: **16% faster, and it dropped 11 of 438 blurred frames.** Those eleven
were all 13-51px at 0.21-0.53 confidence, below the floor a plate needs to be worth
hiding, so nothing readable was lost - but the gain did not justify a scanner with
two code paths and a coverage caveat attached to it.

The ceiling is low for a structural reason worth recording: **62% of frames produce
at least one raw detection**, because there is nearly always a car somewhere, so the
dense windows cover most of the clip however the trigger is set. Nor does a finer
coarse interval fix the loss - simulated at 0.083s, with most of the saving already
gone, it still misses 3 frames. A detection appearing on a single frame between two
empty samples cannot be found without analysing that frame. Dashcam footage is not
sparse enough for the idea to pay.

Padding every batch to a constant size was tried and removed. In isolation it looked
like a 1.46x win - the CUDA provider re-plans for each new batch size, and a frame
yields a different number of crops each time - but that only measured the transient:
there are barely a dozen possible batch sizes, so the plans are all cached within the
first few frames. On real clips it came out inside the noise, and slightly *slower*
on dense footage where it padded genuine work.

Treat all the timings here as approximate. Repeat runs of the same benchmark on the
same machine drifted from 0.227 to 0.574s per frame, so anything under about 20% is
below this setup's noise floor.

**Batch size matters more than it looks.** Every tile and crop goes through in one
pass, and per-image cost is flat from 2 to 12 images - then jumps from 18ms to 81ms
at 16, once the working set stops fitting in a 12GB card. A frame produces twelve
tiles plus one crop per vehicle, so an unbounded batch lands past that cliff and
runs *slower than no batching at all*: the first attempt measured 4.6s per frame on
the GPU, worse than the CPU it replaced. `privacy.inference_batch` (8) stays well
under it.

Both paths were checked against each other over a 72-frame clip: identical boxes on
every frame, largest confidence difference 0.00058.

**Tuned for accuracy, not speed.** Each sampled frame gets several passes:

1. COCO detector for person and vehicle boxes
2. Face detector over the whole frame, then again inside **each person box, upscaled** -
   a 30px face is a handful of pixels in a whole 4K frame, but comfortable for the
   detector once its crop is enlarged
3. Plate detector over overlapping tiles, then again inside **each vehicle box** -
   the crop pass scored a plate at 0.78 where whole-frame inference managed 0.41
4. Duplicate boxes from the passes merged with NMS

The carrier test runs **before** the shape test, and the order matters. "Wrong
shape" is eligible for rescue and "no carrier here" is not, so a detection with no
carrier has to be recorded as the latter - otherwise which reason it gets depends on
which test fires first, and skipping empty tiles would quietly change the output
instead of leaving it alone.

Then three filters, each of which was added because something got through:

| Filter | Rejects |
|--------|---------|
| Shape and size | A 1442px-wide "plate" spanning road and sky. Plates are wide and short (aspect 1.7-7) and small relative to the frame. The lower bound has to allow for foreshortening - a plate measuring 3.4 head-on drops to 1.8 as the car passes |
| Containment | Boxes not sitting **inside** a person or vehicle. Overlap alone is useless - a huge box overlaps everything |
| Carrier ratio | Boxes covering most of their vehicle. The detector sometimes returns a whole car as one "plate", and a car is trivially contained in its own box - a real plate is under `plate_max_carrier_ratio` (0.45) of the car's width |
| Carrier position | Boxes high up a vehicle. A plate sits low, below `plate_min_carrier_depth` (0.35) of the way down |
| Carrier offset | Boxes far off the vehicle's centre line - lettering on a truck flank. Deliberately loose (`plate_max_carrier_offset` 0.45): a car passing at an angle has a box spanning its front *and* its side, so the plate sits off that box's centre through no fault of its own. Confirmed plates measured 0.17-0.25 head-on but 0.28-0.43 angled, and the original 0.25 threw all the angled ones away |
| Face carrier ratio | Boxes filling most of their person. A face is 0.07-0.22 of its person box in real footage; a windscreen reflection the person detector also called a person measured 0.297, and a framed picture at a roadside stall 0.54. `face_max_carrier_ratio` (0.25) splits them, but only by about 0.03 either side - revisit this knob first if a face goes unblurred or a reflection returns |
| Legibility | Plates too small or too smeared to read; faces too small to identify |

Every one of those was added because something got past the previous set. Reviewing
a contact sheet of *all* detections rather than a sample is what exposed them: a
white roadside structure twice read as a plate (once at 0.79 confidence) and an
entire SUV returned as one box.

Measured on a 20s 4K clip: 12 plate regions, all 12 genuine on inspection, against
9 with the earlier cheap configuration.

On the 60s clip, loosening the two angle-dependent gates and adding the width rule
took plates from 9 regions to 16, all 16 genuine on inspection. The seven recovered
were all on cars passing at an angle - the case every threshold had been tuned
against without anyone noticing.

On a 60s 4K clip the face path went from 4 regions - of which 3 were not faces - to
8 regions once the sharpness floor came off, `face_max_carrier_ratio` came down and
`face_confidence` went to 0.5. Seven are people; the eighth is a dark patch that
inspection rejects and no measurement does.

**There is no working "is this face identifiable" test.** It would be useful - a
smudge nobody could recognise gains nothing from being hidden - but on real footage
none of the three available measures track it:

| | example that breaks it |
|---|---|
| Sharpness | runs backwards on faces (see above) |
| Width | a 37px face is plainly identifiable, a 44px one is not |
| Confidence | a clear face scores 0.53, an unrecognisable patch 0.70 |

So the size gate is set where it only removes what is unarguably too small, and
everything else is blurred. A missed face defeats the tool; a needlessly blurred
patch costs a little picture.

> **This is slow.** About 10x realtime, so a 79-minute video takes roughly 13
> hours. `--fast` turns off the crop passes, coarsens the tiling and samples every
> 0.5s instead of 0.2s - around 2.5x realtime, or 3.4 hours for the same video, at
> the cost of missing distant plates. The individual knobs (`sample_interval`,
> `face_crop_pass`, `plate_crop_pass`, tile counts) are all in `privacy` config.

**Reviewing and correcting a run.** Detection is slow, judging it is fast, so the
two are separable. Scan once, review the sheet, then re-render excluding whatever
was wrong - without paying for detection again:

```bash
python blur_privacy.py --video drive.mp4 --dry-run --contact-sheet
# look at the sheet, note the indices that are wrong, then:
python blur_privacy.py --video drive.mp4 --from-report ai_output/blur_report_drive.json --exclude 2,5,10
```

`--from-report` rebuilds the detections from a previous report; `--exclude` drops
them by contact-sheet index. That is the only route to exactly the result you want,
because the detector has a floor that no threshold reaches.

> **Bigger models do not help - measured.** On real footage, the 97 MB and 217 MB
> plate models at 640px, 960px and 1280px input all passed *exactly the same eight
> detections*; mean confidence moved from 0.736 to 0.772 and the cost went from
> 2.45 to 23 seconds per frame. The remaining errors are single-frame detector noise,
> not a capacity problem, so `require_support` and hand exclusion are the levers that
> actually move accuracy.

> These are real detectors, not a guess from a person or vehicle box, but no
> detector is perfect. Check the report and the output before publishing - treat it
> as a strong aid, not a guarantee of anonymity.

## Blur Studio - reviewing and correcting by hand

```bash
blur_studio.bat                      # or: .venv/Scripts/python blur_studio.py
```

A window for the part of this that a person is better at than a model: looking at
a plate and saying "that one". It does no detection, tracking or rendering of its
own - all of that is `blur_privacy` - and everything it writes is an ordinary blur
report, so a file edited here still renders from the command line and a report made
on the command line still opens here.

**Click a plate and it follows it.** Pause, switch to *Add blur*, click. The click
runs the same plate detector the automatic pass uses, snaps to the box it draws,
completes it onto any trailing characters, and then tracks the region forwards and
backwards with the same optical flow the renderer uses. One click on the van at
42:00 covered the plate across 24 frames.

The detectors run on the **whole frame**, not on a crop around the click. Both of
them tile the image and size their tiles for a full frame, so a crop arrives hugely
magnified and they lock onto a piece of the subject: clicking a 110x42 plate that
way returned 23x20, a fragment small enough that optical flow could not hold it and
tracking died after 7 frames. On the whole frame the same click gives 128x40 and
tracks 24. If neither detector sees anything, the text pass is asked about a
vehicle-shaped patch around the click, and failing that a resizable box is placed
where you clicked - dragging instead of clicking draws one directly.

**With *until gone* ticked, one click lasts as long as the plate does.** It is on by
default, next to *Follow for*. A follow used to end after the *Follow for* time, one
second each way, so a plate in view for ten seconds took a click every couple of
seconds - the hand-made report for 29 November averages 7 clicks per plate.

The template tracker still carries the box from frame to frame, and every second
frame the plate detector looks again in a window around it (`follow_detect_every`).
Where it finds the plate, the box is re-anchored on the detection, so it cannot drift.
Past the last sighting the template keeps its old leash, the *Follow for* time, so
the detector only ever *extends* a follow. Esc stops a long follow and keeps what it
has. Three rules came out of trying it on the van at 42:00, where the plate model
connects on only 7 frames in 51:

- **Nothing the template held is thrown away.** Cutting back to the last sighting
  covered 151-170, against the old follow's 135-170.
- **Only the detector may pick a lost plate up again.** Letting the template resume
  carried the box past the van, onto its bodywork, then trees, then road, until
  frame 199.
- **The box keeps the clicked shape.** A plate is rigid. Copying the shape of the
  detector's boxes, which come out thin on a distant plate, gave a 43x6 blur on a
  plate 12px tall. The template drifts too: it rounds sizes down to whole pixels,
  which on a 9px-tall plate flattens the box every frame (3.2 to 4.6). Now it holds
  3.1-3.4.

The result covers 127-170: from where the plate is first readable until the van
passes the camera, without a box on anything else. A box the detector never sees,
which is about a quarter of hand-marked plates, is followed for the *Follow for*
time as before. A template left to itself will happily follow road texture.

**Everything else is editing.** Boxes are drawn on the frames they cover, blue for
plates, orange for faces, green for anything added by hand. Drag to move, corners to
resize, Del to remove.

Several can be removed at once. Ctrl-click or Shift-click in the region list, or
Ctrl-click boxes on the frame itself, and the delete button counts what it is about to
take: *Delete 3 selected*. *Select all* then delete clears the lot. Deletion runs from
the highest index down, because removing a region renumbers every one after it.

The scrub bar sits directly under the picture, where it lines up with what it is
scrubbing, and the buttons have their own row beneath it:
`<< 5s | < 1s | < Frame | Play | Frame > | 1s > | 5s >>`. The same
moves are on the keyboard: Space plays, arrows step one frame, Ctrl+arrows jump one
second, Shift+arrows jump five. The jumps are measured in seconds and converted through
the file's own frame rate, so they stay one and five seconds on footage that is not
30fps. Stepping always pauses playback first.

**Marks join up, so marking a plate every second covers every second.** A drawn box
used to cover the single frame it was drawn on, which at 30fps is invisible: four
boxes placed a second apart blurred 4 frames out of 121 and left the plate readable
for the other 117. Two things fix that.

A drawn box is now followed through the shot exactly like a clicked one, using the
same tracker and the same *Follow for* setting. And a box added while a hand-made
region is *selected* joins that region instead of starting a new one: the frames
between two marks are filled in by moving the box along a straight line between
them. The same four marks now cover 97 unbroken frames, and the render carries the
blur on 95 of 95 frames measured.

Joining to the **selected** region is the rule because it is the one thing that is
unambiguous. Two plates can be on screen together, and guessing which one a new box
belongs to would get it wrong exactly when it matters. Click empty space to deselect
and the next box starts afresh; the region list shows how many marks each one holds.

A mark also has to be *near* that region in time. Selection alone used to be enough,
so a mark at 1:27 and another at 7:10 joined into one region claiming to run 339
seconds - one plate, two vehicles, five minutes of nothing between them. A gap too
large to fill in is too large to join across, so both use the same limit, and a mark
beyond it starts its own region without being asked. Nothing is drawn inside a hole
either: a region with a gap wider than that limit shows no box there, because the
render will not put one there.

Tracking is not always possible - it follows features, and on repetitive texture at
speed Lucas-Kanade cannot match them and correctly gives up rather than drifting onto
whatever is nearby. That is why marking every second or so is the reliable habit: the
gap-filling covers whatever the tracker could not.

**The tracker follows size, not just position.** Optical flow can only *move* a box.
A plate on an approaching vehicle grows - 52x13 to 88x79 over 39 frames on one van -
so the box stayed the size it started until the plate had outgrown it and slid out
the side. Matching the region at five sizes in a local window follows the growth.

Measured against the detector's own boxes, on one scene where the plate grows and one
where it recedes, from eight starting points each (mean IoU / share of frames held
above 0.3):

```
                          van (growing)   truck (receding)   both
  optical flow              0.48 / 74%      0.19 / 24%     0.33 / 49%
  template, five scales     0.55 / 91%      0.52 / 65%     0.53 / 78%
  CSRT                      0.55 / 87%      0.08 / 13%     0.31 / 50%
  KCF                       0.55 / 98%      0.14 / 15%     0.34 / 57%
  MIL                       0.31 / 54%      0.07 / 11%     0.19 / 33%
```

**CSRT and KCF were worth measuring and worth rejecting.** On the scene where the
plate grows they match the template matcher; on the one where it recedes they lose it
almost immediately, ending up no better than what they would have replaced. They also
need `opencv-contrib-python` in place of `opencv-python`, where this needs nothing -
so the swap was made to run the benchmark and then undone.

One click on the van now covers 51 frames with the box tracking 42x6 up to 123x37,
where optical flow held a fixed 128x40 across the whole span: far too large at the
start and sliding off by the end. `tracker: "flow"` in the config puts the old
behaviour back.

**A region's start and end can be dragged to the playhead.** Select it, move to where
it should begin or end, and press *Start here* or *End here* (or `[` and `]`). The
panel shows the span, its length and how many frames it covers.

Trimming drops the points outside. Extending holds the edge box still rather than
carrying its motion on: the subject may have turned, stopped or left, and a box
sitting where the plate last was is wrong somewhere you can see and correct, where one
flying off on the old heading is wrong somewhere you are not looking. An edge cannot
cross the other, and the whole change is one undo step.

**Dragging a box corrects that frame, not the whole region.** It used to write the
new box onto *every* frame of the region, turning something that followed the plate
into one static box sitting where the plate used to be - so the one action for fixing
a drifting track was the action that destroyed it.

A correction is a mark like any other. Only the stretch between the marks either side
of it is rebuilt, by running a straight line through them; tracked frames beyond
those marks are left alone, because they were following the subject and nobody said
otherwise. Correcting where a drift starts and where it ends therefore fixes
everything in between, and correcting the same region twice rebuilds only the part
between the two corrections.

**Every change can be undone.** Undo and Redo sit next to the *Follow for* box, on
Ctrl+Z and Ctrl+Y, covering marks, carry-ons, moves, resizes and deletes. A bulk
delete is one step, so one undo brings all of them back.

Undo lands you on whatever the step brought back - undoing a delete selects the
regions it restored, redoing a mark selects that mark - so carrying on marking after
an undo continues the same region instead of quietly starting a new one.

Snapshots share what they can. Copying the whole list per step would be the obvious
approach and the wrong one: a scanned report holds ~1500 regions with a point per
frame, 8MB of JSON, and duplicating that for every mark would cost far more than the
edit. Only the regions an action rewrites are copied - usually one - and the rest are
the same objects in both snapshots. Loading a report clears the history.

**A box placed by hand is blurred exactly as placed.** Every automatic box is padded
by `region_margin` (5% a side) to absorb detection jitter, and that padding was being
applied to hand-drawn boxes too, where there is no jitter to absorb - somebody looked
at the plate and said where it was. On a 120x44 box it painted 132x49, 1.23x the area.
Hand-placed regions now use `manual_region_margin`, which is 0.

The window draws the padding as well, as a faint dotted outline outside each automatic
box, so what is on screen is what will be painted. A box that looks right here and
blurs wider in the render is exactly the surprise this window exists to remove.

**Detect** runs `blur_privacy` as a child process and loads the report it writes.
*Analyse the next 15 seconds* is the useful one - it reuses the current report and
rechecks only that span, which is minutes instead of the hours a whole file takes.

**Render** either rebuilds the whole video, or patches only what you changed into a
finished render. Patching uses `--patch-spans`, which rebuilds the spans from the
report exactly as it stands: `--recheck` would re-examine them and throw away
anything placed by hand.

**When it crashes, `blur_studio.log` next to the app says why.** The launcher runs
`pythonw`, which has no console, so a crash used to leave nothing behind. The log gets
unhandled Python exceptions with their tracebacks, Qt's warnings and fatal messages,
and native faults. The fatal messages matter most: Qt's deliberate aborts explain
themselves only through that channel, just before they die. The next start notices a
session that never closed and says so in the status line. Past 1MB the log is moved to
`blur_studio.log.old` and a fresh one begun.

The crash that prompted it was Qt aborting on *"QThread: Destroyed while thread is
still running"*. A worker's last act is to report back, and the window then dropped
its only reference to the thread - sometimes before `run()` had returned. The window
now waits for the thread to exit first (it is already on its way out, so this takes
microseconds), and closing the window waits for a running mark or job.

**A Windows notification says when a job ends.** Analysing, rendering and patching all
send one, with the video's name and how long it took, or the last line printed if it
failed. Adding a region sends one too, once the follow is done, with the time it covers.
Clicking it brings the window forward. Whatever you stop yourself stays quiet.

**The regions are on the left**, and Ctrl+B or the first toolbar button hides them to give
the picture their room. The menus are in the title bar (`studio_titlebar.py`), which takes
over only the caption: Windows keeps the frame, so resizing and snapping work as usual.

**The timeline shows every region**, plates in the upper lane and faces in the lower, in
the colours of their boxes on the picture (green for anything placed by hand), with
loaded Resolve markers as small triangles. Click or drag anywhere on it to move. The
greys of the window are neutral so they do not tint how the footage is judged.

**Stepping back is instant.** The footage has a keyframe every 8.3 s, so a seek
decodes 125 frames on average before it can show one: 350 ms on the CPU, which every
Left arrow, marker jump and click on the timeline used to cost. The window's reader
now decodes on the GPU (d3d11 through OpenCV, falling back to the CPU) and keeps
the last 400 MB of frames. Measured on the 2560x1314 HEVC footage:

| move | before | now |
|---|---|---|
| one frame back | 269 ms | 12 ms |
| one second forward | 351 ms | 37 ms |
| any other jump | 347 ms | 171 ms |
| one frame forward, playing | 3.7 ms | 5.2 ms |

Stepping back past the kept frames decodes the 30 before, so the next 29 steps are
kept too, and moves up to two seconds ahead skip frames with `grab()` instead of
seeking. When something else fills the GPU's memory its decoder drops pictures, so each
frame is checked against its own timestamp, and the reader moves to the CPU if one is
missing or wrong. Only the window decodes on the GPU. Its frames differ from the CPU's by
under one level in 255, invisible but enough to move a detector score, so the scan,
the follows and the render stay on the CPU. Played straight through, the CPU is
faster anyway (260 fps against 187), and over a SAM follow decoding is 3-11% of the
time against 117 ms per frame for SAM itself.

**Tests** live in `tests/`, one script per area, each runnable on its own:

```
.venv\Scripts\python.exe tests\run_all.py              # everything
.venv\Scripts\python.exe tests\run_all.py span undo    # names containing either
```

They drive the real window headless and cut their clips from a real drive on first
use - the van nearing at 42:00 and the truck at 1:29 of
`E:/video_2025_11_23_edited.mp4` (set `BLUR_TEST_SOURCE` if it lives elsewhere) -
into `tests/.work/`, which git ignores. Without the drive a suite reports SKIP rather
than failing. `test_race` forces the thread race above by making each worker linger
after it reports, and runs every case in its own process, because the failure is the
process dying. `bench_track.py` is the tracker comparison behind `tracker:
"template"`; it measures rather than passes or fails, so `run_all` leaves it out.

## Training a Plate Model on Your Own Boxes

The plate model's own card says its scores are inflated: its dataset leaks between
training and test. Against plates marked by hand it misses about a quarter outright.
`train_plates.py` fine-tunes a YOLO26 model on the boxes you placed in Blur Studio:

```
.venv\Scripts\python.exe train_plates.py build E:\blur_report_X.json E:\X.mp4 [more pairs]
.venv\Scripts\python.exe train_plates.py train --model yolo26m.pt
.venv\Scripts\python.exe train_plates.py export training\runs\plates\weights\best.pt --name yolo26m_mine
.venv\Scripts\python.exe train_plates.py evaluate models\license_plate_yolo26m_mine.onnx --pipeline
```

Then set `privacy.plate_model` to the file name to use it; empty keeps the best of the
shipped models. Everything is written to `training/`, which git ignores - the crops
are your footage, plates and all.

- **Crops are cut at tile size**, about 960x657 at random scales and offsets, because
  that is what the pipeline shows the detector. Your marks are the core, plus every
  sixth tracked frame (`--tracked-every`). Frames filled in between marks are left
  out: a straight line between two boxes is not something anyone looked at.
- **Scenes are held out whole.** Plates marked within 10 seconds of each other are one
  scene, and one scene in five goes to validation, never to training. Neighbouring
  frames are near copies, so a scene on both sides would grade the model on frames it
  has effectively already seen.
- **A crop holding a plate nobody marked is dropped**, if the current model is at
  least 0.5 sure of it. You marked the plates you wanted blurred, so a distant one you
  left alone would otherwise be taught as background. The count is printed.
- **Background crops** come from the lower part of the frame. Road, bodywork and
  signs teach the model what is not a plate; crops placed anywhere were mostly sky.
- **The verdict is `evaluate --pipeline`**: the share of held-out marked plates the
  whole pipeline blurs with each model swapped in. That counts the text pass and
  presumed zones too, which catch plates the model misses. The crop-level recall is
  printed as well, and so are false detections per crop. That last figure is biased
  *towards* the current model, which chose the background crops by finding nothing
  on them.

Ultralytics' usage reporting is switched off (`sync=False`), and `YOLO_AUTOINSTALL`
is off for every run. YOLO26 is exported without the NMS-free head, so its output has
the same `(batch, 5, anchors)` layout as the YOLO11 models and goes through the same
decoder. Timed in the pipeline's batch-of-8 setting on the RTX 3080 Ti:

```
current YOLO11x   57M params   13.7 ms per crop
YOLO26m           22M params    6.2 ms per crop
YOLO26x           59M params   13.9 ms per crop
```

YOLO26m would roughly halve the plate pass, the largest single cost of a scan. With a
couple of hundred scenes the larger model is the likelier to memorise rather than
generalise, so train both and take m unless x is clearly better. YOLO26 and the
Ultralytics library are AGPL-3.0, like the plate model already in use.

## Contributing

Pull requests are welcome. Run `tests\run_all.py` first, and say in the pull request
what you changed and why.

## Licence

Blur Studio is under the [GNU AGPL-3.0](LICENSE). The models it downloads are not part of
this repository and keep the licences given on their own pages.