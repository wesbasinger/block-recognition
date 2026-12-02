# Centimeter Block Sensing

A low-cost board that automatically detects which centimeter math blocks (Cuisenaire rods and base-10 blocks) are on it, and where.

## Background

For a few years I have been working on a sensor that detects the placement and arrangement of the centimeter blocks used in math instruction: Cuisenaire rods and base-10 blocks. These blocks are already in nearly every classroom and homeschool, so the system must work with off-the-shelf sets and 3D-printed copies, without modifying them.

I have tried three kinds of mechanism: camera recognition, physical switches, and light-detecting sensors. Results are in the Decisions log below.

I have a manufacturing background, so I can judge whether a proposed design is feasible at production scale. I'm open to any approach that meets the requirements.

## Goal and output

The system reports a **block list**: every block on the board, with its type, grid position and orientation. Example:

```json
{
  "timestamp": "2026-11-28T09:30:00",
  "grid": {"rows": 10, "cols": 10},
  "blocks": [
    {"type": "cuisenaire", "value": 3, "color": "light_green", "row": 2, "col": 0, "orientation": "H"},
    {"type": "cuisenaire", "value": 10, "color": "orange", "row": 5, "col": 0, "orientation": "H"},
    {"type": "base10", "kind": "unit", "row": 8, "col": 4}
  ],
  "unassigned_cells": []
}
```

- `row`/`col` is the cell the block starts in (top-left), counted from 0. `orientation` is `H` or `V`.
- `unassigned_cells` lists covered cells the system couldn't explain. The system reports what it doesn't know rather than guessing.
- **Delivery to the PC (MVP):** the vision program publishes each new block list as one JSON line, either on stdout or over a localhost WebSocket, so any PC program (game, display, logger) can consume it without importing the vision code. Later, the same JSON goes over Wi-Fi or Bluetooth from a standalone unit.
- A plain occupancy map (which cells are covered) is an intermediate debug output, not the product. Occupancy alone can't tell a 2-rod + 3-rod from a 5-rod, or ten units from a ten-rod. Those differences are what the blocks are meant to teach.

## Requirements

| | MVP prototype | Production unit |
|---|---|---|
| Grid | 10 × 10 cells (1 cm pitch, 10 × 10 cm active area). Second prototype: 30 × 30 cells. | Up to about 63 × 63 cells (≈ 25 in × 25 in, about 4,000 cells). Nothing in the MVP design may rule out scaling to this size. |
| Placement | Grid-aligned (blocks sit on the 1 cm grid, guided by a fence and printed grid) | Same |
| Blocks | Cuisenaire rods, single layer | Cuisenaire rods + base-10 units, rods, flats; single layer only. Volume isn't considered: a 1000-cube can read as a flat. |
| Stacking | Not detected | Not detected |
| Block compatibility | Off-the-shelf and 3D-printed blocks, unmodified | Same |
| Spend | Under $100 total for preproduction | Retail price under $250 per unit (BOM target roughly a quarter to a third of that, TBD) |
| Output | Block list as JSON to a program on a PC | Standalone unit, with wireless integration to an app |

### MVP success criteria (proposed)

- On a test set of at least 50 hand-built layouts, ≥ 98% of layouts produce a block list that is exactly right.
- Block list updates within 1 second after hands leave the board.
- Works under normal classroom/kitchen lighting without manual adjustment.
- Every Cuisenaire color is identified correctly on Wes's current set of rods. Other brands, wood vs plastic, faded sets and 3D-printed rods are deferred (see Decisions log).

## Camera prototype so far (Sept–Oct 2026)

Code: `block-recognition/` (git repo). Built as a "Make 5" tangible math game.

**Setup.** Top-down USB document camera on a Linux Mint PC (`/dev/video2`, V4L2, 1280 × 960). Light gray/parchment mat, no grid. Room lighting, with auto exposure and auto white balance turned on every time the camera opens (`camera.py`).

**How it works** (`rod_vision.py`):
- One HSV threshold range per color, for all ten colors, hand-tuned for this camera, mat and lighting.
- Rods can lie at any angle. Each colored blob is accepted if its width, rectangularity and length-to-width ratio look like a rod of that color.
- Rods of the same color touching each other are split using the expected length for that color, plus a "line opening" step for L, T and V shapes.
- Black gets two extra passes (dark-neutral mask and "darker than the local background"), because black rods are glossy and low-saturation.
- Output is pixel bounding boxes and angles, not grid cells.

**Test status.** 31 unit tests pass: synthetic rods drawn with colors sampled from real frames, plus 16 hand-picked real fixture frames.

**Check against real captures (Nov 2026).** The 85 frames in `captures/` are labeled only by folder, not by an exact expected block list, so no true accuracy figure exists yet. Spot checks:
- **Black rods:** every frame in `captures/black/` shows three black rods on a clean mat. The detector got exactly 3 in only **6 of 20** frames, and found zero in one. The three black fixture frames pass, so the fixtures are not representative of real conditions.
- **Hands:** frames with a hand in view produce false rods (skin read as brown, yellow or red; knuckle shadows read as black).
- **Shadows:** the camera head casts the same large shadow in every frame, and each rod casts a side shadow.
- **Easier colors:** bright colors on a clear mat (orange, blue, purple) were mostly right.

**Check of the grid classifier against real captures (Nov 2026).** No tray exists yet, so the grid warp cannot be run on real frames at all. The color side was checked instead by sampling rod centers from `captures/` with the old detector, calibrating a reference table on half the frames and scoring the other half. Not an accuracy figure — the patches are detector output on a gridless mat, and the black samples inherit the detector's own black failures — but it separates a calibration problem from a lighting one:

| | shipped table | calibrated on held-out frames |
|---|---|---|
| Bare mat | 0% | 100% |
| Blue | 37% | 90% |
| Dark green | 5% | 54% |
| Black | 35% | 15% |

- **The shipped reference table does not describe these captures.** The bare mat sits 22 Lab units from the table's own `mat` entry, while drifting only 0–1 units between frames in a session. So the colors are stable within a session and simply need measuring per rig; they cannot be shipped as constants.
- **White paper costs the range the dark rods need.** On the bare printed sheet, exposure 333 left a blue rod at L\*=76 with nothing clipped; 500 put it at 109 with 1.5% clipped; 833 reached 154 but blew out **65.6%** of the frame. White paper and a dark rod do not fit in one exposure, and the squeeze lands on exactly the colors that were already hard. Hence the printed grey mat: at 50% black ink it buys back roughly a stop and a quarter without needing grey card stock, which is hard to buy locally and would cost budget.
**Measured off the first grey print (28 Nov 2026).** Sheet printed at 50% black ink, room light, no hood. Measured by locating the tint ladder through the marker homography, so every number comes off the sheet itself.

| nominal ink | 0% | 25% | 35% | 45% | 55% | 65% | 75% | 100% |
|---|---|---|---|---|---|---|---|---|
| measured reflectance, paper = 1.00 | 1.000 | 0.696 | 0.541 | 0.422 | 0.370 | 0.244 | 0.123 | 0.033 |

- **The tint works, and 50% is the right default.** A nominal 50% lands near 0.39 of paper — about 11 points of dot gain, ordinary for a laser. Usable exposure went from 500 on white paper to **1000** with the mat grey, a full stop, which is what printing it grey was for.
- **Bare paper margins became the new limit, so the tint now covers the whole page.** At exposure 750, 47% of the margins clipped while the active area stayed at 0.11%; at 1000 it was 78% against 0.78%. That much blown paper beside the subject is worth removing on its own account. The supporting number first quoted here — paper-to-black contrast falling from 30:1 at exposure 500 to 21:1 at 1000 — should be treated as soft: the 30:1 reading has since been re-checked and is clean, but the 21:1 one was taken against a bare-paper patch at L\*95.8, close enough to saturation that part of that fall may be a clipped white point rather than glare. `rig_check.py` now refuses that comparison outright. The margin tint stands on the clipping figures, not on the contrast figure.

**The camera casts the shadow (28 Nov 2026).** Confirmed by Wes. With one overhead source behind the camera, the camera head blocks it and shades the board directly under itself. Reframed and correctly exposed, cells (6–9, 3–5) read L\*48–52 against 60–67 either side — **an 18.8 L\* spread over one uniform printed tint**, which is larger than the gaps this system has to tell colors apart by. It also reaches the tint ladder below the board: the 45% patch read L\*52.2 against the 55% patch's 54.1, so more ink printed lighter. That cannot happen, which is why `rig_check.py` now checks the ladder for inversions — every individual number looked perfectly reasonable. **No single source behind the camera can work.** Light has to arrive from around the lens axis (a ring light) or from several directions at once, which is what the hood with LEDs around its top perimeter and a diffuser provides. Until then the tone curve from the first print stands, because that capture was clean and monotone, and nothing about the printer has changed.

**Second grey print (28 Nov 2026) — not yet measurable.** The reprint carries the full-page tint, but no valid tint reading came off it, for two reasons worth recording because both produce numbers rather than errors:
- **The sheet overflowed the frame.** All four sheet corners sat outside the image, the ladder among them. The first run reported a full ladder anyway — the 30% sampling inset happened to land inside the visible strip — which is the exact failure `rig_check.py` was then written to refuse.
- **The bare-paper and 25% patches were saturated at exposure 500**, so the reflectance column had no white point to anchor on. The ladder sits at the bottom of the sheet, which in this session was the brightest part of the board.
- **The light is structured, not a smooth gradient, and it moves between sessions.** First print: top row L\*54.4, bottom row 53.0, spread 16.9. Reprint: top 69.4, bottom 78.5, spread 17.5. Both sessions ~17 L\* of variation over one uniform printed tint, but arranged differently — the reprint carries a distinct shadow over cells (7–9, 3–6), which read 72–74 against 80–84 either side of them. Something was casting it. A global reference table cannot survive this, and neither can a flat-field correction calibrated in a previous session.
- **White balance is visibly off.** Every ladder patch, solid black included, reads a\* +5 to +8 and b\* −7 to −8 where a neutral grey should read 0, 0. The ladder is a known neutral, so it is also the thing to set `WB_TEMPERATURE` against. Not yet done.
- **The ladder sits in the dimmest part of the frame.** It is a horizontal strip at the bottom of the sheet, so its patches share a lighting level and characterise the printer's tone curve honestly, but its L\* cannot be compared with the mat's — the mat read L\*57 while the 45% and 55% ladder patches read 49.5 and 46.5, which is the gradient, not the ink. Until a flat-field correction exists, the ladder measures ratios, not absolute levels.
- **The illumination gradient is as large as the gaps between colors.** Under room light on the bare sheet, one uniform blue rod read L\*=39 at the top of the board and L\*=21 at the bottom — 18 units of drift along a single object. Across the empty sheet, L ranged 164–211 and the worst cell sat 27.8 Lab units from the median. Until the hood exists, or a flat-field correction divides this out, a global reference table is fighting a gradient of its own size.
- **Black is not a color under this lighting.** Measured black and dark green centers are 34 Lab units apart, but black's own spread is 37 — wider than the gap between the two. Calibrating made black *worse* because it moved the two references closer together. A glossy black rod reflecting an uncontrolled room is a smear, not a point, and no reference-color rule can fix that. This is a lighting fix, not a software one.

**The LED hood (29 Nov 2026).** USB COB strip, CRI 90, 320 LEDs/m, 1 m. Bought as 4000 K, turned out to be **6500 K**. Measured through `rig_check.py` and the staircase layout (one of each rod, side by side, pushed against one edge), so every number is off the sheet and rods themselves.

- **The hood seals out the room.** With the LEDs off the frame is near black until exposure 1500; the LEDs give ~50× what leaks in, so room light is ~2% of the signal. Hand shadows and room flicker are effectively gone.
- **The strip doesn't flicker.** Frame-to-frame row variation stays under 0.5% at exposures down to 1 ms, i.e. sensor noise: it's DC-driven, so exposures shorter than a mains period are safe under it. `rig_check` now falls back to them.
- **The 6500 K strip is very blue, and the camera can't fully correct it.** At `WB_TEMPERATURE` 4600 the bare paper read b\* −30; at 6500, the camera's maximum, still −18 to −21. The camera's own scale runs warm (with the LEDs off, room light reads b\* −3.5 at 4600). Blue clips first, costing about ¾ stop on red and green. **Kept for now**: the cast is constant and the reference table absorbs it. A ½ CTO gel or the 4000 K strip is the upgrade if the dark rods prove marginal.
- **Black and dark green are fixed by the light.** 52 Lab units apart with black's own cell-to-cell spread 5.9, against 34 apart and a 37 spread under room light. This was the first prototype's worst failure.
- **Corner shadows were the next failure, and only light near the lens axis fixes them.** With the strip around the top edge of the 9.5 in (≈24 cm) hood, every mat cell in an inside corner (rod end on one side, the longer neighbour on the other) got ~50% of open-mat light and read as dark green: shadowed mat is darker mat with the same a\*b\*, which is where dark green sits. Closing the open front of the hood added 40% more light and changed the shadow not at all. Geometry explains it: from the cell centres that the classifier samples (3–7 mm from 10 mm walls), the walls block everything below 55–73° elevation on their two sides, which is exactly where a perimeter strip sits. Rewound as a **~10–12 cm loop around the lens**, centred over the grid, the corner cells get **82–92%** and read as mat. A shorter box was tried and is worse — it pushes the sheet out of frame (7.5 px/mm, 128 mm of 162 visible) and, off-centre, left the light at 35% min/max. Keep the hood height and the small loop.
- **The small loop is less even than the perimeter strip** (58% min/max over the grid against 70%), brightest at the ladder-edge/white-rod corner. It's smooth, and **flat-field correction** from an empty-board capture divides it out: bare-mat L\* spread 13.7 → 2.9, brown's drift along its run gone, the closest pair (brown/red) 16 → 42 Lab units. With the flat field and a reference table sampled from the staircase, `block_list.py` reads the staircase exactly: 10 rods, no unassigned cells. **This is in-sample** — the table was measured on the same frame — so it shows the colors separate, not an accuracy figure.
- **Black is now the loosest color** (14 Lab units cell to cell), still far from its neighbours. Watch it on the out-of-sample set.
- **Two bright specks on the print are on the paper,** not lamp glints: they moved with the sheet.
- **The sheet sits upside down under the camera** in the current rig: the ladder edge is the sheet's *bottom*. The printed caption says the fence goes on the top and left edges (the caption end). Readings are in sheet coordinates, so the staircase against the ladder edge reads with orange at row 0–9, col 9.

### Lessons for the next version

1. **Lighting is the root problem.** Auto exposure/white balance plus room light means fixed HSV ranges drift. Lock the camera and control the light before retuning anything.
2. **Black and dark green are the hard colors.** They're dark, glossy and low-saturation, and from above you also see their shaded side faces. Test them first in any new rig.
3. **Free-angle placement causes most of the code complexity.** Splitting touching rods at any angle needed the most heuristics and still fails. If blocks sit on a 1 cm grid (fence plus printed grid), the image can be warped to the grid and each cell classified as empty or one of ten colors. Rods then become runs of same-colored cells. That's simpler and matches the block-list output.
4. **Accuracy must be measured on labeled data that wasn't used for tuning.** Each capture needs a ground-truth file with the expected block list, and tuning and testing need separate sets.
5. **Ignore frames with hands.** Only report after the image has been still for a moment, and treat skin-colored or moving regions as "not ready," not as blocks.

## Chosen approach: camera

Camera recognition is the primary path. Reasons:

1. **Cost scales well.** A camera costs about the same whether it sees 100 cells or 4,000. Per-cell sensors scale with cell count: a full 25 in board would need about 4,000 sensors plus scanning electronics, which is very hard to fit in a $250 retail price.
2. **It can identify blocks, not just occupancy.** A camera sees color, shape and seams. For Cuisenaire rods, color plus run length identifies every rod, because each color has exactly one length.
3. **The first prototype proved the idea.** Bright colors were mostly right even with uncontrolled lighting. Its failures (black rods, shadows, hands, touching rods at angles) are lighting and placement problems, not limits of the camera approach.

### Fixing the first attempt's failures

- **Control the light.** Enclose the imaging path so room light and hand shadows don't reach it. Use diffuse, high-CRI white LEDs.
- **Lock the camera.** Turn off auto exposure and auto white balance; set them once at calibration.
- **Calibrate color.** Use a reference card or a known calibration layout at startup. Classify color in Lab or HSV space, not raw RGB.
- **Use the grid.** Blocks sit on a printed 1 cm grid against a corner fence. Find the grid corners (printed fiducial marks), warp the image to a top-down grid, and classify each cell.
- **Wait for stillness.** Only report after the image has been stable for a short time, so hands moving don't cause false readings.

### View: from above (decided 1 Dec 2026)

**Decided: from above.** Bench tests of the view from below showed it has no controllable empty background (see the Decisions log and `hardware_brief.md`). The two options as originally framed:

- **From below** (camera under a clear or lightly frosted acrylic top, inside a closed lit box). Lighting is fully controlled, hands never block the view, and every block is at the same focal distance. It only sees block footprints. Since stacking and volume are out of scope, that's not a drawback. At full size, one camera under a 25 in board would need a box roughly 45 cm (18 in) deep with a typical lens, so a full-size version would use several cameras tiled together (e.g. 2 × 2 or 3 × 3) or a very wide lens with distortion correction.
- **From above** (camera on an arm over the board, with a hood or controlled lighting). It can see the scored lines on base-10 rods and flats. One camera on an arm about 45–50 cm high can cover the full 25 in board, like a large document camera. It's more exposed to room light and to hands blocking the view.

At full size, a 1080p camera covering 63 cm gives roughly 17–30 pixels per 1 cm cell, which is enough resolution for color and seams. A higher-resolution sensor gives more margin for seam detection on base-10 blocks.

## Phases

0. **Bench rig and baseline.**
   - Build a 10 × 10 cm grid tray with a corner fence. Print `grid_sheet.pdf` at 100% in greyscale, measure the ruler bar before building anything on it, then measure the tint ladder and set `--mat-ink` so the mat lands around L\*45–55 — dark enough that the white rod, not the paper, sets the exposure ceiling, light enough to stay clear of the black and brown rods. Check the print for sheen while you are there: heavy toner is glossy, and a reflection of the lamp in the mat is worse than the white paper was.
   - Build a cheap lighting enclosure (LED strip, diffuser, printed or cardboard hood/box) and lock exposure and white balance. Set `EXPOSURE_TIME` from `python camera.py /dev/video2 --sweep` under the LEDs, and `WB_TEMPERATURE` from the same run's per-channel means (B, G and R should land close together on the bare mat).
   - Capture a labeled dataset, with a ground-truth block-list file per image, from above and, if practical, from below. Black and dark green rods should be well represented.
   - Run the current `rod_vision.py` on it to get a baseline accuracy number.
   - Decide which view to use. **Done 1 Dec 2026: from above.**
1. **MVP.**
   - Grid-cell classifier: warp the image to the grid, classify each cell, group cells into rods. Compare it to the baseline. The whole path is built and runs end to end on synthetic boards — `grid.py`, `cell_classifier.py`, `block_list.py`, 48 unit tests — so what remains is real: build the tray, measure the reference table on it, and get a ground-truth labeled set to score against. No number from this code means anything until then.
   - Measure the reference color table on the finished rig with `sample_references` and save it; the table in the module is a room-light placeholder that misreads a bare mat. **Done 29 Nov** from the staircase under the LED loop, flat-field corrected; saved to `cell_references.json`. Re-measure (and recapture the flat field with `rig_check.py --flat` on an empty board) whenever the hood, loop, camera height or exposure changes.
   - Next: a labeled set of layouts the table was *not* measured on — mirrored staircase, scattered rods, same-color and different-length rods side by side — to get the first real accuracy number.
   - 10 × 10 grid, Cuisenaire rods, single layer, block-list JSON output.
   - The existing Make 5 game reads the block-list JSON and plays correctly.
   - Must meet the success criteria above.
2. **30 × 30 prototype.** Same approach scaled to 30 × 30 cm. Proves the lighting stays even and the resolution holds over a larger area, and shows whether one camera is enough for the chosen view.
3. **Base-10 blocks.** Units, rods and flats, single layer. Key question: can the system tell ten units in a row from a ten-rod (seam detection)?
4. **Standalone, full size and cost-down.**
   - Embedded compute (e.g. Raspberry Pi) and wireless output to an app.
   - Grid up to about 63 × 63 (tiled cameras if needed).
   - Enclosure design for manufacturing; BOM costed against the $250 retail target.
   - Per-brand color calibration (wood vs plastic, faded sets, 3D-printed rods).

## Decisions log

| Option | Status | Why |
|---|---|---|
| Camera recognition | **Chosen** | Cost stays roughly flat as the grid grows; sees color, shape and seams. The first prototype worked for bright colors despite uncontrolled lighting. Its failures (black rods, shadows, hands) are lighting and placement problems, not limits of the camera approach. |
| View: camera above the board | **Chosen** (1 Dec 2026) | Already separates all ten colours by ≥16 Lab units (black/dark green 52) on the printed grey mat. Its one open problem, shadows beside rods from the uneven taped loop, is what the printed ring holder (`fixtures/led_ring_holder.py`) is for. Next build: that holder, the printed mat on a rigid board with a fence, and the box as a hood sprayed matte black inside. |
| View: camera below, through glass | **Dropped** (1 Dec 2026) | Removing the wax paper fixed the haze (brown's chroma roughly doubled), and there are no shadows. But there's no workable empty background. Anything lying on the glass is where the rods go, so a background must sit ≥1 cm above them: dim (fabric there read L\*7–9), lopsided (3× across the frame on the glass), and where hands go. With nothing there, black read 3.1 Lab units from an empty cell, against the 8 the classifier needs. Exposure can't fix that, since the ratio holds. A grey box interior only adds reflected haze. Full numbers in `hardware_brief.md`, "Follow-up tests". |
| Lighting: small LED loop around the lens, ~24 cm hood | **Chosen** (29 Nov 2026) | A strip around the hood's top edge left inside corners at ~50% light, reading as dark green; light has to come from within ~15° of the lens axis to clear 1 cm walls. The loop gets corners to 82–92%. |
| Flat-field correction from an empty-board capture | **Chosen** (29 Nov 2026) | The near-axis loop is less even (58% min/max). Dividing out an empty-board capture brought brown/red from 16 to 42 Lab units apart. Recapture whenever the rig changes. |
| 6500 K strip, corrected by calibration rather than replaced | **For now** (29 Nov 2026) | Cast is constant and absorbed by the reference table; costs ~¾ stop on red/green. Swap to 4000 K or add ½ CTO if dark rods prove marginal on the labeled set. |
| Grid-aligned placement (tray with fence and 1 cm grid) | **Chosen** | Acceptable for the lessons the board should support. Turns detection into per-cell classification and matches the block-list output. Free-angle placement drove most of the first prototype's complexity and errors. |
| Detecting stacked blocks or volume | Out of scope | Not needed. Single layer only; a 1000-cube is not told apart from a flat. This also removes the main drawback of the view from below. |
| First consumer of the block list | Existing Make 5 game | Already built (`calibrate.py`). It will read the block-list JSON instead of calling `detect_rods` directly, which also proves the output format works for a separate program. |
| Per-brand color calibration | Deferred to Phase 4 | Brand and condition differences (wood vs plastic, faded sets) can be handled in software later. MVP is tuned to Wes's current set. |
| Per-color HSV thresholds hand-tuned to one setup | Replace | Drifts with lighting and camera auto settings. Next version: locked camera, controlled light, color calibration at startup, classification against calibrated reference colors. |
| Physical switches | Ruled out | Wear out over time; no switch found that fits a 10 mm pitch; reports occupancy only. |
| LDR grid (diode matrix) | Ruled out | Depends on room light, slow, large part-to-part variation, occupancy only. Boards were fabbed but never populated. Ignore `ldr_grid_interface/`. |
| Per-cell reflective IR (emitter + detector) | Deprioritized | Worked, but modules were bulky. Bare SMD parts would fit 10 mm pitch, but it's occupancy only, and cost scales with cell count. Fallback only. |
| Per-cell RGB color sensing | Deprioritized | Could identify Cuisenaire colors, but cost and wiring scale with cell count (about 4,000 cells at full size). |
| Modifying blocks (RFID, magnets, markers) | Ruled out | Must work with unmodified off-the-shelf blocks. |

## Tools and defaults

- **Vision:** Python + OpenCV on a PC for Phases 0–1 (current code runs on Linux Mint via V4L2); embedded compute (Raspberry Pi class) considered in Phase 3.
- **Microcontrollers on hand:** several ESP32 modules, Raspberry Pi Picos, Arduinos. CircuitPython preferred for microcontroller code.
- **PCBs:** KiCad 10, fabbed at JLCPCB, parts sourced from LCSC first.
- **Printed parts:** CadQuery for 3D-printable fixtures and enclosures.

## File map

- `Claude.md`: this spec.
- `block-recognition/`: first camera prototype (git repo; see "Camera prototype so far"). Starting point for Phase 0.
  - `rod_vision.py`: detector. `detect_rods(frame)` returns color, value, pixel bounding box and angle.
  - `camera.py`: opens the camera (V4L2, 1280 × 960; YUYV 5 fps for captures, MJPG 30 fps for preview) with exposure, white balance, gain and all other image controls locked via `v4l2-ctl`, then reads them back and warns on mismatch. `python camera.py /dev/video2` checks the camera; `--sweep` steps the exposure under the current light and suggests a value for `EXPOSURE_TIME`, restoring the locked settings afterward. Sweep steps are whole numbers of 120 Hz flicker periods, so a suggested value never bands; it picks the longest exposure that stays under 0.25% clipped pixels, because more signal means less noise in the dark rods. `WB_TEMPERATURE` is 6500, the camera's maximum, because the hood's strip is 6500 K (see the LED hood notes). `EXPOSURE_TIME` is 167, which is also what `rig_check` auto-selects under the loop.
  - `grid_sheet.py`: draws the printable grid sheet the tray is built around. `python grid_sheet.py` writes `grid_sheet.pdf` (print this one — PDF carries its page size, so no dialog setting has to be got right) and `grid_sheet.svg`, 144 × 162 mm so it fits A4 and US Letter, with a 100 mm ruler bar to catch a scaled print. Four ArUco markers (`DICT_4X4_50`, ids 0–3 clockwise from top-left) sit outside the active area, read by `grid.corners_from_markers`, and verified detectable down to 2.5 px/mm, which is a 63 × 63 cm board in one 1080p frame.
    - The active area prints as a grey tint, 50% black ink by default and set with `--mat-ink`, because white paper was costing exposure range where the dark rods live (see below). Grid lines are a fixed fraction of the mat, so they stay the same small step darker at any tint.
    - The tint covers the whole page, not only the active area, because bare margins blow out at the exposure the mat wants and the glare off them costs contrast where the dark rods are (see below). Each marker keeps a ring of bare paper for its quiet zone.
    - A tint ladder below the ruler carries eight patches from bare paper to solid black, labelled in % black ink. Print it, measure it, and set `--mat-ink` from what the printer actually laid down rather than from what was asked for. It also leaves a known reflectance strip and a known neutral in every frame — which is what a flat-field correction, a white-balance setting, or a check for a drifting lamp measures against. `ladder_patches` gives its geometry in mm so a measuring tool finds the patches where the sheet drew them.
    - Print it in greyscale. A grey mixed from cyan, magenta and yellow carries a colour cast, and the cast lands in the same a\*b\* space the rods are told apart in.
    - The halftone does not reach the classifier: simulated at 85–150 lpi through the camera and the warp's area-averaging, a mat cell's patch spread is 1.0–2.2 against a 12.0 limit.
  - `grid.py`: warps a frame onto the grid and cuts it into cells. `warp_to_grid(frame, corners, spec)` removes the perspective, `cell_patch` returns the middle of one cell (outer 30% trimmed so grid lines and neighbouring rods stay out). `sheet_homography(frame)` returns the transform from sheet millimetres to image pixels, so anything printed at a known position — the ruler, the tint ladder — can be found and measured in a capture, not just the grid. `corners_from_markers(frame)` builds on it to find the grid — every detected marker corner is a point at a known millimetre position, so two markers already over-determine the homography — and returns the corners in the *sheet's* order, so turning the sheet around does not silently read the board upside down. On real hardware the recovered grid lines land within 0.53 mm of the cell boundaries. Corners can also be stored in `grid_corners.json`, and `python grid.py /dev/video2` still picks them by clicking a live preview as a fallback. `GridSpec` carries rows, cols and warped pixels per cell, so 10 × 10 and 30 × 30 are the same code path.
  - `cell_classifier.py`: labels each cell as a rod color, `mat`, or `unknown` by nearest reference color in Lab. A cell is only labeled when one reference clearly wins: too far from everything, too close to two, or too mixed within the patch all return `unknown`, which is what feeds `unassigned_cells`. `sample_references` measures a reference table from a grid whose layout is known and `save_references`/`load_references` persist it to `cell_references.json`; the table shipped in the module is sampled under room light and is **not** usable as-is (see below).
  - `rig_check.py`: says what the camera is actually seeing before any number is taken off it. `python rig_check.py /dev/video2` captures a still frame (after the scene has held still, so no hand is in it) and reports framing, the tint ladder, the white-balance cast and a per-cell map of the light; `--frame capture.png` does the same for a saved image. It exists because a homography projects a point past the edge of the image quite happily and `warpPerspective` fills the gap with black, so a cut-off tint ladder does not fail — it returns confident, wrong numbers, which it did. Four guards, each added after a capture that produced plausible numbers rather than an error:
    - A patch whose projected rectangle leaves the frame reads as *not seen*, and one whose pixels are saturated reads as *not a measurement*. Both return None rather than a value, and `relative_reflectance` refuses to anchor on a clipped bare-paper patch, because a blown white point pulls every darker patch towards the middle and reports a flatter printer than the one in the room.
    - `ladder_inversions` checks that more ink always read darker. The ladder is printed in one pass, so its true order is known; an inversion cannot be the printer and means the light is uneven along the strip. This is what caught the camera's own shadow lying across it.
    - It sets the exposure itself (`--exposure`, default `auto`): `open_camera` re-applies the project's locked `EXPOSURE_TIME`, so a capture taken straight after opening is at whatever that constant says rather than anything suited to the print in front of it. Auto picks the longest flicker-safe exposure that leaves bare paper unclipped — longest, because noise at the dark end is what hurts here.
    - The stillness gate measures the sensor's noise floor first and sets its own threshold from it. A fixed threshold silently never fired at a longer exposure, where noise alone exceeded it.
  - `block_list.py`: turns classified cells into the published block list. A patch of one color becomes rods only if rods of that color's length cover it exactly and in exactly one way; anything else goes to `unassigned_cells`, so four purple cells in a square are reported as unexplained rather than resolved by coin-flip. `block_list(labels)` returns the dict, `to_json_line` renders the single line consumers read. `read_board(frame, spec, references, flat)` warps, divides out the light and classifies. `python block_list.py frame.png` prints the block list for a saved frame, finding the grid from the markers (`--corners` to place it from a file instead) and applying `flat_field.npz` and `cell_references.json` when they exist, with a warning when they don't.
  - `flat_field.py`: divides the hood's light out of a warped board using a capture of the empty mat. `python rig_check.py /dev/video2 --flat` captures and saves `flat_field.npz` (git-ignored). The field is stored in camera pixels and re-warped with each frame's corners, because the light belongs to the hood, not the sheet; a nudged sheet is still corrected for the light where it now lies. Correction is done in linear light. It refuses a board that isn't empty, because a rod left on it would be painted as a negative onto every later reading.
  - `calibrate.py`: despite its name, this is the live "Make 5" game with preview.
  - `calibrate_hsv.py`: HSV slider tuner (red and light green only).
  - `capture_samples.py`: saves bursts of raw frames to `captures/<label>/`.
  - `captures/`: 85 raw frames by color folder (git-ignored, no ground-truth labels). The first 6 frames in `captures/purple/` actually show orange rods.
  - `tests/`: 152 unit tests; real-frame fixtures in `tests/fixtures/`. Run from `tests/` with `PYTHONPATH=..`.
  - `tui_math_game_ai_prompt_specification.md`: original prompt for the game (assumed a dark mat; the build used a light one).
  - Lost sources: `game_flow.py`, `test_game_flow.py` and `test_brown_black_battery.py` exist only as compiled `.pyc` files and the source location is unknown. Treat them as lost; the working game loop is in `calibrate.py`.
- `ldr_grid_interface/`: abandoned LDR concept (empty placeholder files). Ignore.

## Working rules for agents

- Check with Wes before buying anything. Keep a running preproduction spend total in this file, against the $100 limit. **Spend so far: not yet recorded** — the LED strip (6500 K COB, 1 m, bought Nov 2026) needs its price added.
- Update the Decisions log whenever an approach is chosen, dropped or reopened, with the reason.
- Measure accuracy against a labeled test set of images, and report the number. Don't call something "working" based on a few tries.
- When uncertain, the system should report `unassigned_cells` rather than guess.

## Open questions

- ~~Which view, from above or below?~~ From above, decided 1 Dec 2026 by bench test.
