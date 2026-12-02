"""A square LED frame that hangs round the camera lens, strip facing down.

Why square and not round: the COB strip only bends out of its own plane (a
comfortable radius is 13-19 mm), never sideways in it, and a flat circle is
nothing but sideways bending. So the strip lies straight along the underside
of four sides, LEDs down, and turns each corner *off* the plate: each side
runs past the corner to a slot, the strip goes up through it, loops loosely
over the top with a quarter twist, and comes down through the next side's
slot. Every bend is one the strip can make. The slots sit outside the square
so each side lies flat for its full length (131 mm); at each corner the strip
laid later crosses over the back of the earlier one, a 1-2 mm step.

What it is for: light has to reach the board from within ~15 degrees of the
lens axis, or the 10 mm rods shade the mat cells beside them (measured 29 Nov
2026: ~50% light in inside corners with the strip round the hood's top edge,
82-92% with a loop round the lens). At SIDE = 110 mm and the camera ~240 mm
above the board, each side sits 55 mm off axis: 13 degrees.

Print flat, either face down (it is a 3 mm plate with nothing overhanging),
no supports, in a dark opaque filament: the loops and the spare tail sit on
top, and white PLA would glow with them.

    python fixtures/led_ring_holder.py        writes the STL and STEP beside it

Assembly (underside = the face with the channels):
  1. Pick a corner. Feed the strip's USB end down through the slot just past
     that corner, from the top, so the first lit LEDs come out underneath
     facing down. Press the strip into that side's channel all the way along,
     across the far corner, to the slot past it.
  2. Bring it up through that slot, loop it loosely over the corner on top,
     and down through the slot on the next side, with a quarter twist so it
     arrives LEDs down. Nothing should bend tighter than a coin's width.
  3. Press it along the next channel. Where it crosses the first strip at
     the corner it simply runs over the first strip's back.
  4. After the fourth side, bring it up through the last slot. Lay the spare
     (~80 mm) flat on top LEDs-down so the plate blocks it.
  5. Wrap the corner loops loosely in foil or black tape. Their light goes up
     into the bag, and the bag throws it back down onto the board at exactly
     the low angles this frame exists to avoid.
  6. Hang it on the camera head with zip ties through the slot pairs inside
     the channel ring, lens in the middle of the opening (the tick marks on
     the top face help), frame level, lens no lower than the plate.
"""

from pathlib import Path

import cadquery as cq

# --- the strip ---
STRIP_W = 8.0  # measured "probably 8 mm"; the channel leaves room either way
CHANNEL_W = STRIP_W + 1.2
CHANNEL_DEPTH = 0.8  # a guide for pressing the strip in straight, not a clamp
BEND_R = 16.0  # comfortable bend radius, between the 13 and 19 mm estimates

# --- the frame ---
SIDE = 110.0  # strip centreline square; half of it is the distance off axis
PLATE_T = 3.0
BORDER = 7.0  # plate beyond the far end of each slot
OPENING = SIDE - CHANNEL_W - 2 * 10.0  # clear square for the lens, ~80 mm

# A slot has to pass the strip while it curves from flat to upright. At BEND_R
# the strip clears the plate's thickness about sqrt(2*R*t) along, and the slot
# runs a little past that so nothing scrapes.
SLOT_L = 22.0
SLOT_W = CHANNEL_W + 1.5
SLOT_CORNER_GAP = 6.0  # straight strip past the corner before its slot starts
SLOT_EDGE = 0.8  # chamfer on the slot rims the strip bends over

# Zip ties (up to ~5 mm wide) through pairs of slots near the opening.
TIE_SLOT = (6.0, 2.6)
TIE_PAIR_SPACING = 14.0
TIE_INSET = 4.0  # opening edge to tie-slot centre; keeps them clear of the channel

REACH = SIDE / 2 + CHANNEL_W / 2 + SLOT_CORNER_GAP + SLOT_L  # centre to far slot end
OUTER = 2 * (REACH + BORDER)
CORNER_HOLE_D = 4.0  # alternative: hang it on string from the bag top
TICK = (1.2, 5.0, 0.6)  # width, length, depth of the centring marks


def slot_positions():
    """(x, y, along_x) for each slot: one past each end of each side.

    The slots sit on the sides' extensions beyond the corners, so every side
    lies flat for its whole length. Each corner is crossed twice; the strip
    laid later simply runs over the back of the earlier one there.
    """
    half = SIDE / 2
    offset = half + CHANNEL_W / 2 + SLOT_CORNER_GAP + SLOT_L / 2
    for sign in (-1, 1):
        for end in (-1, 1):
            yield (end * offset, sign * half, True)   # sides running along x
            yield (sign * half, end * offset, False)  # sides running along y


def check_clearances() -> None:
    """Fail loudly if the tie slots or ticks would land in the strip's channel."""
    channel_inner = SIDE / 2 - CHANNEL_W / 2
    tie_outer = OPENING / 2 + TIE_INSET + TIE_SLOT[1] / 2
    tick_outer = OPENING / 2 + TICK[1]
    for name, edge in (("tie slots", tie_outer), ("centring ticks", tick_outer)):
        if edge > channel_inner - 1.5:
            raise ValueError(f"{name} reach {edge:.1f} mm from centre, into the "
                             f"channel starting at {channel_inner:.1f} mm")


def build() -> cq.Workplane:
    check_clearances()
    plate = (cq.Workplane("XY").rect(OUTER, OUTER).extrude(PLATE_T)
             .edges("|Z").fillet(6.0))
    plate = plate.cut(cq.Workplane("XY").rect(OPENING, OPENING).extrude(PLATE_T)
                      .edges("|Z").fillet(4.0))

    # Channels on the underside (z = 0 face), the full length of each side.
    half = SIDE / 2
    for along_x in (True, False):
        for sign in (-1, 1):
            length = 2 * (REACH - SLOT_L / 2)  # into each slot, not past it
            size = (length, CHANNEL_W) if along_x else (CHANNEL_W, length)
            centre = (0, sign * half) if along_x else (sign * half, 0)
            plate = plate.cut(cq.Workplane("XY").center(*centre)
                              .rect(*size).extrude(CHANNEL_DEPTH))

    for x, y, along_x in slot_positions():
        size = (SLOT_L, SLOT_W) if along_x else (SLOT_W, SLOT_L)
        slot = (cq.Workplane("XY").center(x, y).rect(*size).extrude(PLATE_T)
                .edges("|Z").fillet(min(size) / 2 - 0.01))
        plate = plate.cut(slot)
    # Break the slot rims on both faces, where the strip bends over them.
    for x, y, along_x in slot_positions():
        reach = (SLOT_L / 2 + 0.5, SLOT_W / 2 + 0.5)
        dx, dy = reach if along_x else reach[::-1]
        # The underside rim sits on the channel floor, not the plate's face.
        for z in (PLATE_T, CHANNEL_DEPTH):
            plate = plate.edges(cq.selectors.BoxSelector(
                (x - dx, y - dy, z - 0.05), (x + dx, y + dy, z + 0.05))
            ).edges("not |Z").chamfer(SLOT_EDGE)

    # Zip-tie slot pairs at the middle of each inner edge.
    tie_from_centre = OPENING / 2 + TIE_INSET
    for along_x in (True, False):
        for sign in (-1, 1):
            for k in (-1, 1):
                if along_x:
                    x, y, size = k * TIE_PAIR_SPACING / 2, sign * tie_from_centre, TIE_SLOT[::-1]
                else:
                    x, y, size = sign * tie_from_centre, k * TIE_PAIR_SPACING / 2, TIE_SLOT
                plate = plate.cut(cq.Workplane("XY").center(x, y).rect(*size)
                                  .extrude(PLATE_T))

    # Corner holes, and centring ticks on the top face at the middle of each
    # inner edge, pointing at the axis.
    corner = OUTER / 2 - 5.0
    plate = plate.cut(cq.Workplane("XY").pushPoints(
        [(sx * corner, sy * corner) for sx in (-1, 1) for sy in (-1, 1)])
        .circle(CORNER_HOLE_D / 2).extrude(PLATE_T))
    tick_from_centre = OPENING / 2 + TICK[1] / 2
    width, length, depth = TICK
    for x, y, size in ((0, tick_from_centre, (width, length)),
                       (0, -tick_from_centre, (width, length)),
                       (tick_from_centre, 0, (length, width)),
                       (-tick_from_centre, 0, (length, width))):
        plate = plate.cut(cq.Workplane("XY").workplane(offset=PLATE_T - depth)
                          .center(x, y).rect(*size).extrude(depth))
    return plate


def strip_budget() -> dict:
    """Roughly where the 39 in (990 mm) lit length goes."""
    import math

    # Flat and facing the board: the whole side, out past both corners to
    # where the strip starts to curve up into its slot.
    flat_down = SIDE + 2 * (CHANNEL_W / 2 + SLOT_CORNER_GAP)
    # Per corner: a quarter bend up, the span over to the next side's slot, a
    # quarter bend down, and slack for the quarter twist.
    gap = CHANNEL_W / 2 + SLOT_CORNER_GAP + BEND_R
    span = math.hypot(gap, gap)
    loop = 2 * (math.pi * BEND_R / 2) + span + 40.0
    used = 4 * flat_down + 3 * loop  # the start and end are tails, not loops
    return {"flat facing down, per side": flat_down,
            "facing down, total": 4 * flat_down, "per corner loop": loop,
            "used": used, "lead + tail left over": 990.0 - used}


if __name__ == "__main__":
    out = Path(__file__).with_suffix("")
    part = build()
    cq.exporters.export(part, f"{out}.stl")
    cq.exporters.export(part, f"{out}.step")
    bb = part.val().BoundingBox()
    print(f"wrote {out}.stl and .step   {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm")
    for name, value in strip_budget().items():
        print(f"  {name:28s} {value:6.0f} mm")
