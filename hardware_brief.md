# Block-recognition rig: hardware brief

*29 Nov 2026. Written to take to another assistant for help choosing supplies. Everything here was measured on the bench unless it says otherwise.*

## What I want help with

I'm building a camera-based board that reads which Cuisenaire rods are on it and where. The software works. The lighting and enclosure are now the limiting factor. I've built two quick prototype rigs, one with the camera above the board and one with it below. Each fixed some problems and exposed others.

I want to work out **what supplies to buy so the next build is as good as I can make it on a small budget**, and whether to commit to the camera-below layout. Please challenge the reasoning below as well as suggesting products.

## The project in brief

- Children place standard Cuisenaire rods on a **10 × 10 grid with 1 cm cells**, single layer, pushed against a corner fence so every rod sits on the grid.
- A camera photographs the board. Software warps the image onto the grid, names each cell's colour, and groups cells into rods.
- Output is a list of blocks, each with colour, length, starting cell and orientation. Anything the system can't explain is reported as unknown rather than guessed.
- Each colour has exactly one length, so getting the **colour of every cell** right is the whole job.

| Rod | Length (cm) | Notes |
|---|---|---|
| white | 1 | must stand out from the empty background |
| red | 2 | |
| light green | 3 | |
| purple | 4 | |
| yellow | 5 | |
| dark green | 6 | easily confused with black or with shadow |
| black | 7 | glossy; historically the hardest colour |
| brown | 8 | can drift toward red |
| blue | 9 | |
| orange | 10 | |

## Constraints

- **Prototype budget: under $100 total.** The LED strip below is the only purchase so far; its price is not yet recorded.
- **Off-the-shelf rods, unmodified.** No stickers, magnets or tags. The system has to work with sets already in classrooms.
- **It has to scale.** The production version is up to about 63 × 63 cm (≈25 in square) at under $250 retail. Nothing in the prototype should rule that out. One camera under a 63 cm board would need a box about 45 cm deep, so a camera-below production unit would probably tile several cameras.
- **Children's hands** will be over the board. Frames with hands in them can be skipped, but light from the room and hands shouldn't change how empty cells read.

## What I have now

- **Camera:** a USB document camera on a flexible boom. 1280 × 960 in use, and it can do 2592 × 1944. Exposure, white balance, gain and all other controls are locked in software. White-balance setting tops out at 6500 K, and its scale runs warm.
- **LEDs:** USB COB strip, 1 m (39 in), 8 mm wide, 320 LEDs/m, CRI 90, adhesive backed. Bought as 4000 K but it's **6500 K**. It can't bend sideways in its own plane; comfortable bend radius about 13–19 mm out of plane.
- **Enclosure parts:** a cardboard box, a sheet of ordinary glass, wax paper, and an Amazon Fresh grocery bag used as a light shade.
- **Also:** 3D printing (CadQuery), a Linux PC running OpenCV, and assorted microcontrollers (ESP32, Pico, Arduino).

## What the software already handles

These are done in software, so the hardware doesn't need to solve them:

- **Smooth brightness variation** across the board, divided out using a photo of the empty board ("flat-field correction"). This only works for light that **dims or brightens** areas, not for haze or glare that **adds** light.
- **A constant colour cast.** The colour references are measured on the rig itself, so a steady tint is absorbed.
- **Finding the grid,** from printed ArUco markers around the active area. The camera-below view would need the markers taped face-down at the glass edges.
- **Resolution** isn't a problem: we get about 75 px per cm, and 15–20 would do.

## Rig A: camera above, looking down

LEDs in a small loop around the lens, inside the grocery-bag hood. A printed grey mat underneath (about 50% ink), so empty cells sit between the black and white rods in brightness.

**What worked**
- All ten colours well separated. Black and dark green were 52 Lab units apart, which fixed the first prototype's worst failure.
- After flat-field correction, a staircase of one rod of each colour read perfectly. A new layout the system hadn't been calibrated on read 6 of 6 rods correctly with no false rods.

**What didn't**
- **Shadows beside rods.** Rods are 1 cm tall. To light the mat cell right next to a rod, light has to come from within about 15° of straight down, which means a small ring around the lens. My taped loop is uneven, so cells on one side of each rod still got only 56–72% of the open-mat light. That left 8 of 100 empty cells unidentified in that layout.
- Making the strip into a neat ring is hard, because it won't bend sideways. I designed a square 3D-printed holder for it but haven't printed it.
- More exposed to room light and to hands blocking the view.

## Rig B: camera below, looking up (current)

Camera on the floor of the box pointing up. Glass on top with wax paper over it, and rods sit on the wax paper. LED strip low on the box walls. Grocery-bag shade over the top to block ceiling lights.

**What worked**
- **No shadows at all.** The camera sees the face of each rod that is in contact with the paper.
- **Sharp edges**, about 0.8 mm from rod to background.
- **Very even colour along each rod** (within about 3 L\*).
- Hands never block the view.

**What went wrong, and what fixed it**
1. **The camera saw the LED strip reflected in the glass,** as a glowing outline. Moving the strip low on the walls removed it.
2. **Ceiling lights showed through the wax paper** as two warm, blown-out blobs. The shade removed them.
3. **The camera's own cutout hole shows as a dark patch** about 7 L\* darker. The glass is faintly reflecting the box floor.

**Open problem: the colours are washed out**

Every colour is pulled toward the colour of the empty wax paper, as if seen through haze:

| Rod | From above (L\* / a\* / b\*) | From below (L\* / a\* / b\*) |
|---|---|---|
| empty background | 60 / +1 / −22 (grey mat) | 63 / −2 / −22 (wax paper) |
| white | 93 / −3 / −10 | 76 / −4 / −14 |
| black | 17 / +7 / −16 | 48 / +4 / −25 |
| dark green | 38 / −6 / −27 | 59 / −3 / −27 |
| brown | 41 / +32 / +10 | 60 / +14 / −14 |
| red | 53 / +56 / +24 | 65 / +24 / −6 |
| blue | 42 / +29 / −70 | 62 / +7 / −47 |
| orange | 71 / +20 / +43 | 77 / +13 / +9 |
| yellow | 87 / −2 / +62 | 87 / 0 / +24 |
| light green | 74 / −38 / +31 | 79 / −20 / +3 |
| purple | 56 / +42 / −39 | 68 / +21 / −30 |

From below, **dark green is only 6.5 units from empty paper.** The classifier needs a clear margin of at least 8, and the closest pairs from above were never under about 16. Black versus dark green dropped to 13, and white versus paper to 15.

The two suspected causes:
- **The wax paper is between the rods and the camera.** It scatters LED light straight back at the lens, laying a white haze over everything touching it. Probably the main cause.
- **The glass reflects the lit box floor.** Where the black rod sits over the reflection of the dark camera cutout, it reads L\* 37 instead of 48, so a matte black floor should help by about that much.

Not yet tested: a black floor, and removing the wax paper so rods sit directly on the glass.

## What the bench has taught (applies to any design)

1. **For a top-down camera, the light must come from near the lens axis.** Light from low angles is blocked by the 1 cm rod walls and shades neighbouring cells. A shadowed empty cell looks like dark green.
2. **For a bottom-up camera, the glass is a mirror.** Anything bright that sits within the camera's reflected view shows up in the image. That includes the light source and a bright floor. The interior should be matte black except for the light, and the light must sit outside that reflected view.
3. **Nothing translucent should sit between the rods and the camera.** It adds haze, and haze can't be corrected in software the way uneven brightness can.
4. **Block room light completely,** or the empty background changes with the room.
5. **The empty background should be a neutral mid-grey,** about L\* 45–55 and colourless. That puts it well clear of black (L\* ~17), dark green (~38) and white (~93). White or bright paper also forced exposures that crushed the dark rods.
6. **The 6500 K strip is very blue for this camera.** It costs some range in the red and green channels. A 4000–5000 K strip, or a ½ CTO (colour temperature orange) gel over this one, would bring the light closer to neutral.
7. **Glossy black rods reflect whatever is around them.** Controlled, even light made them reliable from above. Polarizers would further reduce their shine, in either layout.

## The decision: above or below?

| | Camera above | Camera below |
|---|---|---|
| Shadows | Needs a neat ring of light right around the lens | None |
| Room light and hands | Needs a hood; hands block the view | Shade over the top; hands never block the view |
| Colour fidelity | Good (all pairs ≥ 16 apart) | Currently washed out by the wax paper; fix not yet proven |
| Empty background | Printed grey mat, easy to control | Whatever is behind the glass, so harder to control |
| Production scaling | One camera ~45–50 cm up covers the full board | A ~45 cm deep box or several tiled cameras |
| Later: base-10 blocks | Could see the scored lines between units | Only sees footprints; seam detection unclear |

## Supplies I'm considering, grouped by the problem they solve

Please suggest specific products, rough prices and better alternatives. The first two groups are free tests I'll run regardless.

**Camera-below enclosure**
- **Top surface:** keep the plain glass, or switch to **anti-reflective glass** (museum / picture-framing grade) or **clear acrylic**? What thickness? The surface faces both the rods and the camera, so reflections off its underside matter.
- **The empty background** if the wax paper goes: what should the camera see through the glass where there's no rod? Ideas: a matte mid-grey lining inside the shade, or a thin neutral-grey film. It has to stay neutral grey when a hand comes near.
- **Matte black interior:** black flocking paper, black foam board, or matte black paint for the floor and walls.

**Light quality (either layout)**
- A **4000–5000 K high-CRI** strip, or a ½ CTO gel for the current 6500 K strip.
- **Diffuser channels:** aluminium LED channel with a frosted or opal cover, so the strip is a soft line rather than bright points.
- **Linear polarizer film,** for cross-polarization: one sheet over the lights, one over the lens, at 90° to each other. This removes reflections off the glass and off glossy rods. It costs about two stops of light, so the light may need to be brighter. Does this work with cheap film and COB strips?

**Camera-above version, if I go back to it**
- A small **LED ring light** (about 60–100 mm across) that fits around the lens, in place of the taped strip loop. Or I print the square strip holder I've already designed.

**Camera:** I don't think it's the limit. Resolution and the locked controls are fine. A Raspberry Pi / Arducam module with an M12 lens is the likely production path, especially for tiling cameras under a large board, but probably not needed for this prototype. Disagree if you think otherwise.

## Questions for you

1. Is there a well-known low-cost way to evenly light objects resting on glass, from below, for a camera also below, without reflections (flatbed-scanner style)?
2. Will cross-polarizing with cheap film over an LED strip work well enough here, and what film should I buy?
3. For the camera-below layout, what's the best empty background, given it must be neutral mid-grey and stable when a hand approaches?
4. Anti-reflective glass vs. ordinary glass vs. acrylic for the top surface: is the difference worth the cost at this size (about 15 × 15 cm)?
5. Given the scaling goal (63 cm board, $250 retail), which layout would you commit to, and why?
6. Put together a shopping list under $100 total, ranked by expected impact, that covers the layout you'd pick.
