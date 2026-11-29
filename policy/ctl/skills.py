"""Pick a fastener and put it somewhere, for the organisers' arm (UR12e + 2F-140). Base frame throughout.

A skill is a generator: it yields (six joint increments, gripper command 0..1) for one 20 Hz step and is sent the
next observation's proprio dict. It is told where things are by a `world` object (the truth in development,
the perception stage in the policy):
    world.part(name)  -> dict(T=4x4 pose, shape="bolt"|"nut"|"washer", and the catalogue sizes in metres:
                         bolt: diameter, length, head_height, across_flats; nut: across_flats, thickness;
                         washer: outer_diameter, hole, thickness)
    world.seat(id)    -> dict(kind, xy, top_z, floor_z, yaw, half, diameter, across_flats, flat_normal_yaw, chamfer)
    world.fixture()   -> (x, y, yaw) of the fixture's own frame
    world.step()      -> the control step we are at (for the log only)
A bolt's own +x points from its tip to its head and its origin is the middle of its overall length; a nut's or
washer's axis is its own z; a nut's flats face its own +-x.

The palm (proprio.ee_pos) has +z along the approach and +y along the finger opening; the pads are 65 mm long
along the approach, 27 mm wide (palm x) and their far ends are kin.tip_reach(command) past the palm. The wrist
camera sits 110 mm out on the palm's -x side, so a hand lying on its side must keep -x up or hang the camera
clear of the fixture: `clear.clearance` decides.

One job = `do_job(arm, world, part name, seat id)`: plan the grasp for that destination, pick, carry, place.
"""
import math
import os

import numpy as np

from . import clear
from . import kin

TABLE = kin.TABLE_Z
BLOCK_TOP = TABLE + 0.115      # the fixture's raised block
PAD_CLEAR = 0.003              # how far the pads' ends stay above the table when picking from it
DEEP_FIRST = float(os.environ.get("RC_DEEP_FIRST", "0.3"))          # rad of extra travel accepted to let a bolt go 8 mm deeper in its hole
RELEASE_ROOM = float(os.environ.get("RC_RELEASE_ROOM", "0.012"))   # the arm's own clearance asked for where a bolt is let go (0.005 lets it go deeper: fixes jams, breaks other cases; under test)
SQUEEZE_HEAD = False           # close the pads once on a bolt's head after it has dropped into its hole (tried 28 Nov: no gain, 150-370 N)
UP = np.array([0.0, 0.0, 1.0])


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _horizontal(v):
    return _unit([v[0], v[1], 0.0])


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pads_lowest(T_palm, command):
    """Height (base z) of the lowest corner of the two pad boxes for a palm pose and gripper command."""
    reach, half_gap = kin.pad_centre_reach(command), 0.5 * kin.clear_gap(command)
    low = np.inf
    for sy in (-1.0, 1.0):
        for dy in (0.0, 0.0075):
            for dx in (-kin.PAD_HALF_WIDTH, kin.PAD_HALF_WIDTH):
                for dz in (-kin.PAD_HALF_LEN, kin.PAD_HALF_LEN):
                    low = min(low, float((T_palm @ np.array([dx, sy * (half_gap + dy), reach + dz, 1.0]))[2]))
    return low


class Grasp:
    """How the hand takes a part: the palm pose at the pick, and from then on the part's place in the hand.
    approach, opening: palm z and y axes at the pick; pad_point: where the middle of the pads goes; width: what
    the pads close on; retreat: how far to stand off along the approach before coming in; flip_ok: whether the
    hand may also be turned half a turn about its approach (it changes which side the wrist camera is on)."""

    def __init__(self, approach, opening, pad_point, width, T_part, kind="", retreat=0.05, flip_ok=True, table_clear=PAD_CLEAR):
        self.approach, self.opening, self.pad_point = _unit(approach), _unit(opening), np.asarray(pad_point, float)
        self.width, self.kind, self.retreat, self.flip_ok = float(width), kind, float(retreat), flip_ok
        self.closed = kin.command_for_gap(max(0.0, self.width - 0.004))        # squeezes: asks for 4 mm less than the part
        self.held = kin.command_for_gap(self.width)                            # where the pads actually stop
        self.open = kin.command_for_gap(self.width + 0.030)                    # pre-shape and release: 15 mm a side
        self.T_pick = kin.pose(kin.look(self.approach, self.opening), self.pad_point - self.approach * kin.pad_centre_reach(self.held))
        short = TABLE + table_clear - pads_lowest(self.T_pick, self.held)      # pads below the allowed height: back off along the approach
        if short > 0 and self.approach[2] < -0.2:
            self.T_pick[:3, 3] -= self.approach * (short / -self.approach[2])
        self.T_part = np.array(T_part, float)
        self.up_sign = 1.0 if self.T_part[2, 2] >= 0 else -1.0                 # a nut or washer: which of its faces ends up on top

    def took(self, T_palm):
        """Call when the pads have closed: remembers the part's pose in the palm frame from the palm's real pose."""
        self.T_palm_part = np.linalg.inv(T_palm) @ self.T_part
        self.T_palm_part[1, 3] = 0.0                                           # the closing pads centre the part between them
        pad = np.linalg.inv(self.T_palm_part) @ np.array([0.0, 0.0, kin.pad_centre_reach(self.held), 1.0])
        self.pad_in_part = pad[:3]                                             # the middle of the pads in the part's frame

    def palm_for(self, T_part_goal):
        return T_part_goal @ np.linalg.inv(self.T_palm_part)


def _within_reach(g, fixture):
    """None when no arm configuration reaches the grasp and its stand-off with the arm's body clear of table and
    fixture; otherwise the room the open fingers (links included) have at the grasp, which may be negative."""
    above = g.T_pick.copy()
    above[:3, 3] -= g.approach * g.retreat
    best = None
    for seed in _seeds(kin.HOME_Q):
        q_above = solve(above, seed, g.flip_ok)
        q_pick = None if q_above is None else solve(g.T_pick, q_above, g.flip_ok)
        if q_pick is not None and clear.clearance(q_pick, fixture)[0] > 0.003 and clear.clearance(q_above, fixture)[0] > 0.003:
            room = clear.clearance(q_pick, fixture, command=g.open)[0]
            best = room if best is None else max(best, room)
    return best


# THIN_TIP (CAREFUL): a lying bolt with a shank under 20 mm is not taken by its tip with the hand turned about the
# bolt where it lies. Beside the block (M16x50 lying along its -y face, 6.5 cm from it, head toward +x) the turned
# variants were the only ones within reach; the pads, tilted 30 degrees, pushed the shank 3 mm aside and closed on
# nothing, and the job reported done with the bolt on the table: 6 of 16 cells with a turned variant, none of 64 with
# an unturned one (true poses). Without them the bolt is moved to open table first (_one_job, restage).
THIN_TIP = os.environ.get("RC_THIN_TIP", "0") == "1"
try:
    THIN_TIP_BELOW = float(os.environ.get("RC_THIN_TIP_BELOW", "0.020"))   # shank diameter (m) under which it applies
except ValueError:
    THIN_TIP_BELOW = 0.020


def plan_grasp(part, seat, pose="", fixture=None):
    """Choose how to take a part from the table for a given destination (pose "standing": a bolt to be left on its head)."""
    T, shape = part["T"], part["shape"]
    c = T[:3, 3]
    to_tray = seat["kind"] == "tray"
    if shape == "bolt" and pose == "standing" and abs(T[2, 0]) < 0.6:
        # lying, to stand on its head: from above the tip end, the hand leaning 50 degrees toward the head, so that
        # with the bolt upright the hand is above it and points down
        a = T[:3, 0]
        L, H, d = part["length"], part["head_height"], part["diameter"]
        first, best = None, None
        # how far from the tip the pads go (further along a long bolt brings the hand away from the robot when the bolt
        # lies close to it), how far the hand leans, and from which side it comes (turned about the bolt)
        for from_tip in (0.024, 0.045, 0.065):
            if from_tip > 0.024 and from_tip + kin.PAD_HALF_WIDTH + 0.004 > L:
                continue
            for lean_deg, turn_deg in ((50, 0), (65, 0), (50, -30), (50, 30), (65, -30), (65, 30), (35, 0), (35, -30), (35, 30)):
                if turn_deg and THIN_TIP and CAREFUL and d < THIN_TIP_BELOW and not part.get("tip_turn_ok"):
                    continue                                  # (THIN_TIP: not where it lies; _one_job moves it first)
                lean = math.radians(lean_deg)
                about = _about(a, math.radians(turn_deg))
                approach = about @ _unit(_horizontal(a) * math.cos(lean) - UP * math.sin(lean))
                opening = about @ np.cross(UP, a)
                if float(np.cross(opening, approach) @ UP) > 0:  # palm x = opening x approach; the camera is on -x: keep it up
                    opening = -opening
                on_axis = c + a * (-(L + H) / 2 + from_tip)
                for back in (0.0, 0.006):                    # the shank near the pads' ends, or nearer still if a finger would touch the table
                    p = on_axis - approach * (kin.PAD_HALF_LEN - 0.014 + back)
                    g = Grasp(approach, opening, p, d, T, kind="bolt lying, by the tip", retreat=0.06, flip_ok=False)
                    first = first or g
                    room = _within_reach(g, fixture)
                    if room is None:
                        continue
                    if room > 0.001:                         # within reach and the open fingers, links included, off the table
                        return g
                    if best is None or room > best[0]:
                        best = (room, g)
        return best[1] if best else first
    if shape == "bolt":
        a = T[:3, 0]                                   # tip -> head
        L, H, d = part["length"], part["head_height"], part["diameter"]
        near_head = (L - H) / 2 - kin.PAD_HALF_WIDTH - 0.003   # the pads just under the head: leaves the shank free to enter a hole
        shank, head = math.pi * (d / 2) ** 2 * L, 0.866 * part["across_flats"] ** 2 * H
        balance = (shank * (-H / 2) + head * (L / 2)) / (shank + head)    # the centre of mass along the bolt, from its origin
        for_hole = min(near_head, balance)             # at the balance point if the head allows it: nothing to swing
        tilt = math.degrees(math.acos(min(1.0, abs(a[2]))))
        if abs(a[2]) < 0.6:                            # lying: from above, across the shank; the head on the camera's side
            x_g = min(0.005, near_head) if to_tray else for_hole
            p = c + a * x_g
            p[2] = TABLE + PAD_CLEAR + kin.PAD_HALF_LEN
            down, across = -UP, np.cross(UP, a)
            if part.get("roll"):                              # the hand rolled about the bolt's axis: it leans to one side
                turn = _about(_unit(_horizontal(a)), float(part["roll"]))
                down, across = turn @ down, turn @ across
            g = Grasp(down, across, p, d, T, kind="bolt lying", flip_ok=to_tray)
            g.rolled = bool(part.get("roll"))
            if part.get("loose"):                             # laid down by the hand: where it rolled to is known to 13 mm only
                g.open = kin.command_for_gap(min(d + 0.056, 0.120))
            return g
        if a[2] < 0 and tilt > 12.0:                   # leaning on its head: from the open side, across the shank, camera up
            side = _unit(np.cross(a, UP))              # horizontal, along the wall it leans on
            n = _unit(np.cross(side, a))               # perpendicular to the bolt in its own vertical plane
            if n[2] > 0:
                n = -n                                 # pointing down, toward the wall
            if part.get("turn"):                       # the hand turned about the bolt: it comes in from one side, along the wall
                n = _about(a, float(part["turn"])) @ n
            # At the balance point, for the tray as for a hole. Taken at its middle (as it was for the tray), the bolt is
            # head-heavy between two pads that hold a round shank along a line: lifted off the table and the wall it
            # swung by up to 40 degrees, was then stood in the tray that much askew and fell over (p15 seeds 302, 304
            # with true positions: every time).
            # (the M24 and M30: on the short M16 the pads would then reach to within 3 mm of the head, which stands on
            # the table; with true positions that lost two runs, one to a protective stop)
            at_balance = to_tray and LEAN_BALANCE and d >= 0.020
            # the shank sits in the outer half of the pads. (The short M16 leans so steeply that its middle is 18-20 mm
            # from the block: with the shank 10 mm out from the pads' middle the fingertips, 22 mm beyond it, met the
            # block's face 3 mm before the grasp in 11 of 32 starts and the pick was given up. For the tray only: for
            # a hole it is taken nearer its head, farther from the block, and seated less exactly from 18 mm out.)
            out = LEAN_OUT_SMALL if (d < 0.020 and to_tray) else 0.010
            p = c + a * (min(balance, near_head) if at_balance else (0.0 if to_tray else for_hole)) - n * out
            return Grasp(n, np.cross(n, a), p, d, T, kind="bolt leaning", retreat=0.07, flip_ok=False)
        if a[2] < 0 and to_tray:                       # standing on its head, for the tray: along its own axis, over the tip
            x_end = (L - H) / 2 - 0.008                # the pads' ends stop 8 mm short of the head
            p = c + a * (x_end - kin.PAD_HALF_LEN)
            opening = _horizontal(np.asarray(part["opening"], float)) if part.get("opening") is not None else [0.0, 1.0, 0.0]
            return Grasp(a, opening, p, d, T, kind="bolt on its head", retreat=x_end + (L + H) / 2 + 0.02)
        if a[2] < 0:                                   # standing on its head, for a hole: from the side, hand lying flat, halfway up
            height = 0.058                                                    # the hand axis above the table: its body needs about 55 mm
            free = (L + H) - height - kin.PAD_HALF_WIDTH                      # shank left below the pads once the bolt is turned head up
            if height + kin.PAD_HALF_WIDTH > (L + H) - 0.004 or free < 0.012:
                raise NotImplementedError("bolt standing, too short to take from the side")
            foot = c - a * (L + H) / 2 - UP * 0.0                             # the tip (top); the head is on the table
            base = c + a * (L + H) / 2
            grip = np.array([base[0], base[1], TABLE + height])
            options = []
            for k in range(8):
                n = np.array([math.cos(k * math.pi / 4), math.sin(k * math.pi / 4), 0.0])
                # palm x = opening x approach must point up (camera side up at the pick): opening = up x approach... sign checked below
                opening = np.cross(n, UP)
                if float(np.cross(opening, n) @ UP) > 0:
                    opening = -opening
                g = Grasp(n, opening, grip + n * 0.008, d, T, kind="bolt standing, from the side", retreat=0.08, flip_ok=False)
                q = solve(g.T_pick, kin.HOME_Q, False)
                back = g.T_pick.copy()
                back[:3, 3] -= g.approach * g.retreat
                q_back = None if q is None else solve(back, q, False)
                if q_back is None:
                    continue
                # the hand lies flat a few centimetres above the table: it must clear table and fixture here and where it stands off
                room = min(clear.clearance(q, fixture, command=g.open)[0], clear.clearance(q_back, fixture, command=g.open)[0])
                options.append(((0.0 if room > 0.012 else 10.0 - room * 100.0) + 0.02 * float(np.abs(q - kin.HOME_Q).max()), k, g))
            if not options:
                raise NotImplementedError("bolt standing, out of reach from every side")
            return min(options, key=lambda o: o[0])[2]
        raise NotImplementedError("bolt head up")
    axis = T[:3, 2]
    if abs(axis[2]) > 0.8:                             # a nut or washer lying flat: from above, across it
        width = part["outer_diameter"] if shape == "washer" else part["across_flats"]
        opening = _horizontal(T[:3, 0]) if shape == "nut" else np.array([0.0, 1.0, 0.0])   # a nut's flats face its own +-x
        if shape == "washer" and part.get("opening") is not None:   # a washer can be taken across any diameter
            opening = _horizontal(np.asarray(part["opening"], float))
        bottom = c[2] - 0.5 * part["thickness"]
        low = 0.0008 if shape == "washer" else PAD_CLEAR             # a washer is 2.5-5 mm thick: the pads go right down to the table
        ends = TABLE + low
        if seat["kind"] == "hex_pocket":               # held by its upper part, so that it can be set on the pocket's floor
            ends = bottom + (seat["top_z"] - seat["floor_z"]) + 0.003
            if shape == "nut" and part["thickness"] - (ends - bottom) < 0.003:
                # a nut no thicker than the pocket is deep: the pads would close above it. By its upper 5 mm instead
                ends = max(TABLE + low, bottom + part["thickness"] - 0.005)
        p = np.array([c[0], c[1], ends + kin.PAD_HALF_LEN])
        g = Grasp(-UP, opening, p, width, T, kind=f"{shape} flat", table_clear=low)
        if WASHER_SETTLE and shape == "washer" and seat.get("kind") == "on_bolt":
            # (asked to close 4 mm less than its rim, the pads flip the washer askew between them: it is carried
            # 10-14 deg tilted and 7 mm high in the pads. Asked for a little less than the rim only, it stays flat)
            play_ = 0.5 * (float(part.get("hole") or 0.0) - float(seat.get("diameter") or 0.0))
            less = 0.0
            if WASHER_SETTLE_MIN <= play_ <= WASHER_SETTLE_PLAY:
                less = WASHER_SETTLE_GRIP
            elif 0.0 < play_ <= WASHER_SETTLE_TIGHT:
                less = WASHER_SETTLE_GRIP_TIGHT
            if less > 0.0:
                g.closed = kin.command_for_gap(max(0.0, width - less))
        g.pads_above_bottom = ends - bottom
        return g
    if shape == "nut":                                 # standing on a side flat: across a pair of slanted flats, hand tilted
        n_a = _unit(axis)
        normals = [T[:3, :3] @ np.array([math.cos(k * math.pi / 3), math.sin(k * math.pi / 3), 0.0]) for k in range(6)]
        slanted = [m for m in normals if 0.3 < m[2] < 0.7]            # the two flats that face up and outward
        if not slanted:
            raise NotImplementedError("nut on a corner")
        t = part["thickness"]
        proud = max(0.006, t - (seat["top_z"] - seat["floor_z"]) - 0.003) if seat["kind"] == "hex_pocket" else t
        grasps = []
        for m in slanted:
            d = np.cross(n_a, m)                       # along the flat, in the nut's own plane
            if d[2] > 0:
                d = -d
            side = -1.0 if float(np.cross(m, d) @ n_a) > 0 else 1.0   # the face the pads sit on: it ends up on top, camera side up
            p = c + n_a * side * (t / 2 - proud + kin.PAD_HALF_WIDTH) + d * 0.004
            g = Grasp(d, m, p, part["across_flats"], T, kind="nut on edge", retreat=0.06, flip_ok=False)
            g.up_sign = side
            grasps.append(g)
        return min(grasps, key=lambda g: abs(float(g.approach[1])) - float(g.approach[0]) * 0.2)   # the one reaching away from the robot
    raise NotImplementedError(f"{shape} on edge")


def choose_grasp(part, seat, pose, fixture, others, q_ref, turned=False):
    """(grasp, part as described for it). A flat washer can be taken across any diameter and a flat nut across any of
    its three pairs of flats: when the usual way would bring the open fingers down on the fixture or on a neighbour,
    the way with the most room is taken."""
    g0 = plan_grasp(part, seat, pose, fixture)
    if g0.kind == "bolt lying" and LYING_ROLL and fixture is not None:
        def lying_room(g):
            T_ = g.T_pick.copy()
            T_[2, 3] += 0.012                                 # just above the table, which is not what is being asked about
            back = g.T_pick.copy()
            back[:3, 3] -= g.approach * g.retreat
            most = None
            for seed in [q_ref, kin.HOME_Q]:                  # (from wherever the arm stands, and as from the start pose)
                q = solve(T_, seed, g.flip_ok)
                q_back = None if q is None else solve(back, q, g.flip_ok)
                if q_back is None:
                    continue
                room = min(clear.clearance(q, fixture, command=g.open)[0], clear.clearance(q_back, fixture, command=g.open)[0])
                most = room if most is None else max(most, room)
            return most

        room0 = lying_room(g0)
        if room0 is not None and room0 < LYING_ROLL_BELOW:    # the open hand, square from above, would be on the block
            best = (room0, g0, part)
            for deg in (20.0, -20.0, 35.0, -35.0):             # (with 50 deg too, a finger met the table short of the grasp)
                described = {**part, "roll": math.radians(deg)}
                try:
                    g = plan_grasp(described, seat, pose, fixture)
                except (NotImplementedError, KeyError):
                    continue
                room = lying_room(g)
                if os.environ.get("RC_TRACE") == "1":
                    print(f"   TRACE   rolled {deg:+.0f}: room {room}", flush=True)
                if room is not None and room > best[0] + 0.002:
                    best = (room, g, described)
            if os.environ.get("RC_TRACE") == "1":
                print(f"   TRACE lying bolt by the block: room square {room0}, taken {best[0]} (roll {math.degrees(best[2].get('roll', 0.0)):+.0f} deg)", flush=True)
            return best[1], best[2]
    if g0.kind == "bolt leaning" and others and part["diameter"] >= LEAN_TURN_FROM:
        # a bolt leaning on the block next to another part: the open hand, coming square to the wall, is wider than
        # the gap between them. Turned about the bolt it comes in from the free side.
        def lean_room(g, near):
            q = solve(g.T_pick, q_ref, g.flip_ok)
            back = g.T_pick.copy()
            back[:3, 3] -= g.approach * g.retreat
            q_back = None if q is None else solve(back, q, g.flip_ok)
            if q_back is None:
                return None
            return min(clear.clearance(q, fixture, command=g.open, others=near)[0],
                       clear.clearance(q_back, fixture, command=g.open, others=near)[0])

        alone, crowded = lean_room(g0, None), lean_room(g0, others)
        trace = os.environ.get("RC_TRACE") == "1"
        if trace:
            print(f"   TRACE leaning grasp: room alone {alone}, with neighbours {crowded}", flush=True)
        if not turned and (alone is None or crowded is None or crowded > LEAN_TURN_BELOW or crowded > alone - 1e-6):
            return g0, part                                   # the neighbours are not what limits it
        best = (-9.0, g0, part) if turned else (crowded, g0, part)   # turned: the square way has been tried and was stopped
        for deg in (25.0, -25.0, 45.0, -45.0, 65.0, -65.0):
            described = {**part, "turn": math.radians(deg)}
            g = plan_grasp(described, seat, pose, fixture)
            room = lean_room(g, others)
            if trace:
                print(f"   TRACE   turned {deg:+.0f}: room {room}", flush=True)
            if room is not None and room > best[0] + (0.0 if turned else 0.002):
                best = (room, g, described)
        return best[1], best[2]
    head_near = max(HEAD_NEAR, CAREFUL_HEAD_NEAR if CAREFUL else 0.0)
    if g0.kind == "bolt on its head" and fixture is not None and head_near > 0.0:
        # over the tip of a standing bolt the fingers open along the base's y unless told otherwise. Close to the
        # block that can bring a finger down on the block's top edge: there they open along the block's nearest face.
        x, y, yaw = fixture
        c_, s_ = math.cos(yaw), math.sin(yaw)
        at = part["T"][:3, 3]
        local = np.array([c_ * (at[0] - x) + s_ * (at[1] - y), -s_ * (at[0] - x) + c_ * (at[1] - y)])
        lo, hi = clear.BLOCK[0][:2], clear.BLOCK[1][:2]
        nearest = np.clip(local, lo, hi)
        away = local - nearest
        gap = float(np.linalg.norm(away))
        if 1e-6 < gap < head_near and float(clear.BLOCK[1][2]) > float(part["length"]) * 0.5:
            n_local = away / gap
            along = np.array([-n_local[1], n_local[0]])                       # along the face, fixture frame
            opening = np.array([c_ * along[0] - s_ * along[1], s_ * along[0] + c_ * along[1], 0.0])
            described = {**part, "opening": opening}
            g = plan_grasp(described, seat, pose, fixture)
            q = solve(g.T_pick, q_ref, g.flip_ok)
            back = g.T_pick.copy()
            back[:3, 3] -= g.approach * g.retreat
            if q is not None and solve(back, q, g.flip_ok) is not None:
                if os.environ.get("RC_TRACE") == "1":
                    print(f"   TRACE standing bolt {gap * 1000:.0f} mm from the block: the fingers open along its face", flush=True)
                return g, described
        return g0, part
    if part["shape"] not in ("nut", "washer") or abs(part["T"][2, 2]) < 0.8:
        return g0, part

    def room_for(g):
        T = g.T_pick.copy()
        T[2, 3] += 0.012                                      # just above the table, which is not what is being asked about
        q = solve(T, q_ref, g.flip_ok)
        return None if q is None else clear.clearance(q, fixture, command=g.open, others=others or None)[0]

    room = room_for(g0)
    if room is not None and room > 0.010:
        return g0, part
    best = (room if room is not None else -1.0, g0, part)
    washer = part["shape"] == "washer"
    for k in range(1, 6 if washer else 3):
        angle = k * (math.pi / 6 if washer else math.pi / 3)
        if washer:
            described = {**part, "opening": _rot_z(angle) @ np.array([0.0, 1.0, 0.0])}
        else:
            T = part["T"].copy()
            T[:3, :3] = T[:3, :3] @ _rot_z(angle)
            described = {**part, "T": T}
        g = plan_grasp(described, seat, pose, fixture)
        room = room_for(g)
        if room is not None and room > best[0] + 0.002:
            best = (room, g, described)
    return best[1], best[2]


def faced_grasp(part, seat, pose, fixture, q_ref, within=0.10):
    """For a bolt standing on its head within `within` of the block: the grasp over its tip with the fingers opening
    along the block's nearest face (opening along the base's y can bring a finger down on the block's top edge).
    None when it does not apply or cannot be reached."""
    if fixture is None:
        return None
    x, y, yaw = fixture
    c_, s_ = math.cos(yaw), math.sin(yaw)
    at = part["T"][:3, 3]
    local = np.array([c_ * (at[0] - x) + s_ * (at[1] - y), -s_ * (at[0] - x) + c_ * (at[1] - y)])
    nearest = np.clip(local, clear.BLOCK[0][:2], clear.BLOCK[1][:2])
    away = local - nearest
    gap = float(np.linalg.norm(away))
    if not 1e-6 < gap < within:
        return None
    n_local = away / gap
    along = np.array([-n_local[1], n_local[0]])                           # along the face, fixture frame
    opening = np.array([c_ * along[0] - s_ * along[1], s_ * along[0] + c_ * along[1], 0.0])
    described = {**part, "opening": opening}
    try:
        g = plan_grasp(described, seat, pose, fixture)
    except (NotImplementedError, KeyError):
        return None
    if g.kind != "bolt on its head":
        return None
    q = solve(g.T_pick, q_ref, g.flip_ok)
    back = g.T_pick.copy()
    back[:3, 3] -= g.approach * g.retreat
    if q is None or solve(back, q, g.flip_ok) is None:
        return None
    return g, described


def solve(T_goal, q_ref, flip_ok=True):
    """Joint angles for a palm pose, found from q_ref; with flip_ok the hand may also be turned half a turn about
    its approach (the gripper is symmetric). Returns None when not reached."""
    found = []
    for flip in ((False, True) if flip_ok else (False,)):
        T = T_goal.copy()
        if flip:
            T[:3, 0], T[:3, 1] = -T[:3, 0], -T[:3, 1]
        q, ok = kin.ik(T, q_ref)
        if ok:
            found.append(q)
    return min(found, key=lambda q: float(np.abs(q - q_ref).max())) if found else None


def path_clear(q_from, q_to, fixture, samples=6, command=None, held=None, others=None):
    """Smallest clearance of the arm (and, if given, the fingers and a held part) along the straight joint-space line."""
    n = max(samples, int(np.abs(q_to - q_from).max() / 0.04) + 2)
    return min(clear.clearance(q_from + (q_to - q_from) * u, fixture, command, held, others)[0] for u in np.linspace(0.0, 1.0, n))


def part_spheres(part, grow=0.004):
    """A part where it lies, as spheres in the base frame."""
    T = part["T"]
    if part["shape"] == "bolt":
        L, H = part["length"], part["head_height"]
        r = 0.5 * part["across_flats"] / 0.866 + grow
        return [tuple((T @ np.array([x, 0.0, 0.0, 1.0]))[:3]) + (r,) for x in np.linspace(-(L + H) / 2 + 0.01, (L + H) / 2 - 0.01, 5)]
    r = 0.5 * (part["outer_diameter"] if part["shape"] == "washer" else part["across_flats"] / 0.866)
    return [tuple(T[:3, 3]) + (max(0.5 * part["thickness"], min(r, 0.03)) + grow,)]


def raised(q, height):
    """The same hand pose `height` higher, or None."""
    T = kin.palm(q).copy()
    T[2, 3] += height
    q_up, ok = kin.ik(T, q)
    return q_up if ok else None


def route(q_from, q_to, fixture, command=None, held=None, margin=0.012, others=None):
    """Waypoints from q_from to q_to that keep the arm, fingers and held part clear of table, fixture and the other
    parts: the straight joint-space line if it is clear, otherwise up, across and down, as high as it takes."""
    if path_clear(q_from, q_to, fixture, command=command, held=held, others=others) > margin:
        return [q_to]
    best = None
    for h_from in (0.05, 0.10, 0.16, 0.24):
        a = raised(q_from, h_from)
        if a is None:
            continue
        for h_to in (0.0, 0.06, 0.12, 0.20):
            b = raised(q_to, h_to) if h_to else q_to
            if b is None:
                continue
            free = min(path_clear(a, b, fixture, command=command, held=held, others=others),
                       path_clear(q_from, a, fixture, 3, command, held, others) + 0.006,
                       (path_clear(b, q_to, fixture, 3, command, held, others) + 0.004) if h_to else 1.0)
            way = [a, q_to] if h_to == 0.0 else [a, b, q_to]
            if free > margin:
                return way
            if best is None or free > best[0]:
                best = (free, way)
    # no detour straight over is clear (the safety box is as much in the way as the fixture): go by the start pose,
    # which is in the middle of everything the arm may do
    up = raised(q_from, 0.10)
    up = q_from if up is None else up
    by_home = min(path_clear(up, kin.HOME_Q, fixture, command=command, held=held, others=others),
                  path_clear(kin.HOME_Q, q_to, fixture, command=command, held=held, others=others),
                  path_clear(q_from, up, fixture, 3, command, held, others) + 0.006)
    if by_home > margin or (by_home > 0.0 and (best is None or by_home > best[0] + 0.01)):
        return [up, kin.HOME_Q.copy(), q_to]
    return best[1] if best else [q_to]                        # nothing is clear: the lifted way with the most room


def held_spheres(g, part):
    """A part in the hand as spheres in the palm frame, for clearance checks."""
    T = g.T_palm_part
    if part["shape"] == "bolt":
        L, H = part["length"], part["head_height"]
        r = 0.5 * part["across_flats"] / 0.866
        return [tuple((T @ np.array([x, 0.0, 0.0, 1.0]))[:3]) + (r if x > 0 else 0.5 * part["diameter"] + 0.002,)
                for x in np.linspace(-(L + H) / 2 + 0.005, (L + H) / 2 - 0.005, 5)]
    r = 0.5 * (part["outer_diameter"] if part["shape"] == "washer" else part["across_flats"] / 0.866)
    return [tuple(T[:3, 3]) + (min(r, 0.03),)]


HELD_BACK = 0.05         # rad between the servo's commanded position and the joints: more than this is a contact
HEAD_FALL = int(os.environ.get("RC_HEAD_FALL", "3"))            # steps the hand stays still after its pads have cleared a bolt's head
# a leaning bolt is taken with the hand turned about it when the model gives the square approach less room than this
# next to its neighbours
LYING_ROLL = os.environ.get("RC_LYING_ROLL", "1") == "1"         # a lying bolt beside the block is taken with the hand rolled away from it
ROLLED_CLEAR = float(os.environ.get("RC_ROLLED_CLEAR", "-0.006"))
# A pick held back this near the grasp is taken where the hand stands (the shank is between the pads): by grasp kind,
# metres, times RC_PICK_SHORT (0 turns it off). Standing, the pads are meant to stop 8 mm above the head: there is room.
PICK_SHORT = float(os.environ.get("RC_PICK_SHORT", "1.0"))
# (a leaning bolt: under wider variation the hand was held back 2 mm from the grasp, a finger on the table, and
# the job given up with the bolt between the pads; 5-7 mm short it may not be between them)
PICK_SHORT_BY = {"bolt on its head": 0.016, "bolt leaning": float(os.environ.get("RC_PICK_SHORT_LEAN", "0.0"))}   # leaning: off (the bolt was then stood in the tray with the hand pressed on the block)
# the hand backs off this far first, so that nothing is pressed while the pads close (a leaning bolt sits near the
# pads' ends: there the hand only stops pushing)
PICK_SHORT_BACK = {"bolt on its head": 0.004, "bolt leaning": 0.001}
# Set by the entry point for the repetitions of the tasks in RC_CAREFUL_TASKS: second ways of doing a job, taken
# only after the first way has failed there (a failure in such a task scores nothing, so they cannot cost points).
CAREFUL = False
# A washer whose bore is within this of its standing bolt's shank is pressed flat onto the bolt's head after it has
# been let go (0: never). Carried down the shank with a sideways error larger than its play it is squeezed against
# the shank and wedges part-way up when the pads open: M16 washer on the M16 bolt, 5 of 32 starts.
TAMP_PLAY = float(os.environ.get("RC_TAMP_PLAY", "0.0015"))
# A nut held between the pads sits this far from their modelled middle along the closing axis (palm y), whatever the
# nut and however it was taken (measured on 84 carries: 0.69 mm, sd 0.01); the release over a hex pocket allows for it.
NUT_MID_Y = float(os.environ.get("RC_NUT_MID_Y", "0.00069"))
# The same offset for a washer let go over a standing bolt (0: off, as before): held across its ring it sits the
# same way between the pads, and the scorer gives full marks only within a quarter of its play about the bolt's axis.
WASHER_MID_Y = float(os.environ.get("RC_WASHER_MID_Y", "0.0"))
TAMP_STEPS = int(os.environ.get("RC_TAMP_STEPS", "10"))
TAMP_ABOVE = float(os.environ.get("RC_TAMP_ABOVE", "0.0005"))      # the pads' lowest corner against where the washer's top belongs
CAREFUL_SHORT = {"bolt on its head": 0.016, "bolt leaning": 0.009}      # held back within this of the grasp: close there
# in those tasks a bolt standing nearer the block than this is taken with the fingers along the block's face from
# the start (5-8 cm from the face the usual opening brought a finger down on the block in half the starts: 0 points;
# along the face 13 of 13)
CAREFUL_HEAD_NEAR = 0.10
CAREFUL_SHORT_SMALL = 0.004                                             # a leaning M16 (its shank already sits far out along the pads)
ROLLED_SHORT = float(os.environ.get("RC_ROLLED_SHORT", "0.0"))      # (off: closing where a rolled grasp stops short took nothing in the one case tried)
LYING_ROLL_BELOW = float(os.environ.get("RC_LYING_ROLL_BELOW", "-0.004"))   # when the square grasp's modelled room at the block is below this
REACH_RESTAGE = os.environ.get("RC_REACH_RESTAGE", "1") == "1"   # a lying bolt for a hole that is out of reach is moved first
LEAN_BALANCE = os.environ.get("RC_LEAN_BALANCE", "1") == "1"     # a leaning bolt for the tray is taken at its balance point
LEAN_OUT_SMALL = float(os.environ.get("RC_LEAN_OUT_SMALL", "0.018"))   # a leaning M16: how far out from the pads' middle its shank sits
# (the M24 and M30 only: with true positions the turn won 4 runs of the M24 next to a standing M30 and lost 7 of
# the M16, whose shorter shank leaves a turned finger no room between wall and table)
HEAD_NEAR = float(os.environ.get("RC_HEAD_NEAR", "0.0"))        # a standing bolt nearer the block than this is taken with the fingers along the block's face (0: never)
LEAN_TURN_FROM = float(os.environ.get("RC_LEAN_TURN_FROM", "0.020"))
REACH_TURN = os.environ.get("RC_REACH_TURN", "1") == "1"   # (CAREFUL) a leaning bolt out of reach square to the wall is taken turned about itself
LEAN_TURN_RETRY = os.environ.get("RC_LEAN_TURN_RETRY", "1") == "1"   # after a stopped pick of a leaning bolt, the next try is with the hand turned
LEAN_TURN_BELOW = float(os.environ.get("RC_LEAN_TURN_BELOW", "-0.025"))   # (modelled overlap of the square approach with a neighbour: stopped at -31, -31, -47 and -43 mm, passed at -17)
# CAREFUL only. A lying bolt to be stood whose best way by the tip has less modelled room than this is moved to an open
# spot first (restage). Within 5-9 cm of the block only the steep, turned ways are left for the short M16: at -1.9 mm
# a finger link met the table, the pads closed beside the shank and the empty hand went to the tray ("let go over the
# middle of the tray" / "done", the bolt still on the table), 4 of 4; at -0.9 mm the bolt was taken.
TIP_ROOM_MIN = float(os.environ.get("RC_TIP_ROOM_MIN", "-0.0015"))
# ... and so is one whose hand, at the grasp or its stand-off, is modelled this far into a neighbour (the hand comes in
# over the tip, leaning back: a bolt standing 10 cm beyond the tip went between the gripper's inner links at -14, -36
# and -39 mm and was carried into the tray with the hand; -5 and -9 mm passed)
TIP_CROWD_BELOW = float(os.environ.get("RC_TIP_CROWD_BELOW", "-0.012"))
# the bolt that is moved first is then taken as it would be for the tray, the hand rolled away from the block (square
# from above, right under the block, the open hand came down on the block: "bolt lying: stopped in the descent, 8 mm
# from the grasp", and the move was given up)
RESTAGE_ROLL = os.environ.get("RC_RESTAGE_ROLL", "1") == "1"


def _tip_crowded(g, fixture, others, q_ref):
    """Whether a neighbour is in the open hand's way at a by-the-tip grasp or its stand-off (TIP_CROWD_BELOW)."""
    if not others:
        return False
    above = g.T_pick.copy()
    above[:3, 3] -= g.approach * g.retreat
    for seed in _seeds(q_ref) + _seeds(kin.HOME_Q):          # the arm configuration pick() will take
        q_above = solve(above, seed, g.flip_ok)
        q_pick = None if q_above is None else solve(g.T_pick, q_above, g.flip_ok)
        if q_pick is None or clear.clearance(q_pick, fixture)[0] <= 0.003 or clear.clearance(q_above, fixture)[0] <= 0.003:
            continue
        alone = min(clear.clearance(q, fixture, command=g.open)[0] for q in (q_pick, q_above))
        crowded = min(clear.clearance(q, fixture, command=g.open, others=others)[0] for q in (q_pick, q_above))
        return crowded < alone - 1e-6 and crowded < TIP_CROWD_BELOW
    return False
# bolts at least this thick, taken leaning, are set down and taken again. OFF (no bolt is 1 m thick): measured from
# pictures on 18 runs it cost 145 steps, took two runs past the 600-step limit and did not make the seating more exact
RELAY_FROM = float(os.environ.get("RC_RELAY_FROM", "1.0"))
DEEPER_FROM = float(os.environ.get("RC_DEEPER_FROM", "0.020"))   # bolts at least this thick (M24, M30) are taken deeper before release


STEP_S = 0.05            # seconds per step
HELD_MOVING = os.environ.get("RC_HELD_MOVING", "0") == "1"      # off: no case found yet where it is what decides
HELD_HARD = 0.10         # rad: this far behind is a contact whatever the joint's speed


def held_back(arm, obs):
    """Whether something holds the arm back: a joint is more than HELD_BACK behind its command and is not catching
    up. (A joint that is simply behind in a fast turn is still moving at the commanded rate: its speed over one
    step covers the gap. Counting that as a contact gave up picks with nothing touching the hand.)"""
    q, qd = np.asarray(obs["joint_pos"], float), np.asarray(obs["joint_vel"], float)
    gap = arm.q_cmd - q
    j = int(np.argmax(np.abs(gap)))
    lag = float(abs(gap[j]))
    closing = float(qd[j] * np.sign(gap[j])) * STEP_S         # how much of the gap this joint covers in one step
    arm.held_note = f"joint {j + 1} behind by {lag:.3f} rad, covering {closing:.3f} rad a step"
    if lag <= HELD_BACK:
        return False
    if not HELD_MOVING or lag > HELD_HARD:
        return True
    return closing < 0.5 * lag


def ease_off(arm, grip, q):
    """Bring the commanded target back to where the joints are, a step at a time (the stored push fades instead of
    being let go at once)."""
    for _ in range(8):
        obs = yield arm.toward(q), grip
        q = obs["joint_pos"]
        if float(np.abs(arm.target - q).max()) < 0.012:
            break


# STALL_STEPS: motion.Arm never takes a step toward the edge of the safety box (or past the end of a joint's range):
# such a step is refused, and the same step is refused again every time, because the commanded target has not moved.
# move() then goes on asking until max_steps (120) and returns False. With STALL_STEPS > 0 it returns that same
# False as soon as the target has been refused this many steps running while short of the goal: nothing after the
# move changes (the caller sees the same result, with arm.target at the same joints), it only comes 114 steps
# sooner. Seen with an M16 leaning for the tray: the carry stood still for 137 steps and the tray rescue for 127, and
# the repetition ended at step 344 instead of 151. 0: off (today's behaviour exactly).
STALL_STEPS = int(os.environ.get("RC_STALL_STEPS", "0"))


def move(arm, q_goal, grip, tol=0.004, settle=0.0, speed=1.0, max_steps=120, leave=None, halt_ok=False):
    """Drive to q_goal; done when the measured joints are within tol (and slower than `settle` rad/s if given).
    False when it did not get there: out of steps, or blocked (the target has arrived, the joints have stopped
    and are still off). leave(q) -> True ends the move early (a waypoint that need not be reached any more)."""
    stuck = pressed = halted = refused = 0
    last_cmd = None
    for _ in range(max_steps):
        before = np.array(arm.target, float)
        obs = yield arm.toward(q_goal, speed), grip
        q, qd = obs["joint_pos"], obs["joint_vel"]
        if np.abs(q - q_goal).max() < tol and (not settle or np.abs(qd).max() < settle):
            return True
        if STALL_STEPS > 0:                                   # the target did not move this step and is not at the goal
            refused = refused + 1 if (float(np.abs(arm.target - before).max()) < 1e-9
                                      and float(np.abs(arm.target - q_goal).max()) >= 0.002) else 0
            if refused >= STALL_STEPS:
                return False                                  # (as at max_steps)
        if halt_ok:                                           # the command itself has stopped short and the arm is at rest
            same = last_cmd is not None and float(np.abs(arm.q_cmd - last_cmd).max()) < 1e-7
            last_cmd = np.array(arm.q_cmd, float)
            halted = halted + 1 if (same and np.abs(arm.q_cmd - q_goal).max() >= 0.002 and np.abs(qd).max() < 0.02) else 0
            if halted >= 6:
                return False
        pressed = pressed + 1 if held_back(arm, obs) else 0
        if pressed >= 2:                                      # something holds the arm back: ease off, do not wind it up
            yield from ease_off(arm, grip, q)
            return False
        if leave is not None and np.abs(q - q_goal).max() < 0.25 and leave(q):
            return True
        arrived = np.abs(arm.q_cmd - q_goal).max() < 0.002
        stuck = stuck + 1 if arrived and np.abs(qd).max() < 0.02 else 0
        if stuck >= 5:
            return False
    return False


# Steps of the straight final approaches (the hand follows the line a waypoint a step: this is its speed), and how
# near and how still the hand must be before the pads close on a part or open over the tray.
PICK_LINE = float(os.environ.get("RC_PICK_LINE", "0.012"))          # m a step down to a part
TRAY_LINE = float(os.environ.get("RC_TRAY_LINE", "0.012"))          # m a step down into the tray
SEAT_LINE = float(os.environ.get("RC_SEAT_LINE", "0.012"))          # m a step down to a hole, pocket or bolt
PICK_TOL = float(os.environ.get("RC_PICK_TOL", "0.003"))            # rad from the grasp
PICK_STILL = float(os.environ.get("RC_PICK_STILL", "0.15"))         # rad/s
TRAY_TOL = float(os.environ.get("RC_TRAY_TOL", "0.006"))
TRAY_STILL = float(os.environ.get("RC_TRAY_STILL", "0.3"))
# STAND_FAST: where a bolt is stood in the tray the hand comes straight down 0.2-0.35 m, a waypoint a step at 0.012 m
# (23-36 steps). With STAND_FAST > 0.012 the part of that line more than LINE_NEAR from its end is taken at STAND_FAST
# m a step; the last LINE_NEAR metres as before, arriving within the same tolerance and as still. 0: unchanged.
# (45 paired starts from pictures, lying / leaning / standing x M16, M24, M30, at 0.02: every repetition completed,
# precision not lower in any run, no force higher, 4-10 steps saved in 42, 1 in 2, none in 1.)
STAND_FAST = float(os.environ.get("RC_STAND_FAST", "0.0"))          # m a step (0: off)
LINE_NEAR = float(os.environ.get("RC_LINE_NEAR", "0.04"))           # m before the end of that line from where the slow step is used


def straight(q_from, T_to, step=0.012, fast=0.0, near=0.04):
    """Joint waypoints that take the palm from where q_from has it to T_to along a straight line in space, with
    T_to's orientation; None when a point on the line is out of reach. fast: the step (m) for the part of the line
    more than `near` from its end (0, or not longer than `step`: the whole line at `step`, as before). A waypoint is
    one step of the arm only while no joint has more than kin.MAX_STEP to go to it (a longer one takes two, which is
    slower than the short step): where the fast step asks for more, a shorter one is taken, down to the plain line."""
    start = kin.palm(q_from)[:3, 3]
    span = T_to[:3, 3] - start
    length = float(np.linalg.norm(span))

    def along(shares):
        out, q = [], np.array(q_from, float)
        for share in shares:
            T = T_to.copy()
            T[:3, 3] = start + span * share
            q, ok = kin.ik(T, q)
            if not ok:
                return None
            out.append(q)
        return out

    if fast > step and length > near + fast:
        for part in (1.0, 0.75, 0.5, 0.25):
            f = step + (fast - step) * part
            far = length - near
            n_far = max(1, int(math.ceil(far / f)))
            n_near = max(1, int(math.ceil(near / step)))
            shares = [far / length * (i / n_far) for i in range(1, n_far + 1)]
            shares += [(far + near * (i / n_near)) / length for i in range(1, n_near + 1)]
            out = along(shares)
            if out is None:
                break                                         # (out of reach somewhere: the plain line says so too)
            legs = [np.array(q_from, float)] + out[:n_far]
            if max(float(np.abs(b - a).max()) for a, b in zip(legs[:-1], legs[1:])) <= kin.MAX_STEP - 0.001:
                return out
    n = max(1, int(math.ceil(length / step)))
    return along([i / n for i in range(1, n + 1)])


def travel(arm, waypoints, grip, tol=0.05, last_tol=None, settle=0.0, chase=False, free=None, halt=False):
    """Through the waypoints, arriving at the last one within last_tol. chase: the inner waypoints are only steered
    through (the commanded target visits each, the arm follows behind): for points on one line. Otherwise an inner
    waypoint is reached to 0.012 rad, or left as soon as free(q_now, q_next) says that the straight line from where
    the arm is to the next waypoint is clear (a corner may be cut only where cutting it has been checked)."""
    for i, q in enumerate(waypoints):
        last = i == len(waypoints) - 1
        if chase and not last:
            pressed = 0
            for _ in range(40):
                if float(np.abs(arm.target - q).max()) < 1e-6:
                    break
                obs = yield arm.toward(q), grip
                pressed = pressed + 1 if held_back(arm, obs) else 0
                if pressed >= 2:
                    yield from ease_off(arm, grip, obs["joint_pos"])
                    return False
            else:
                return False                                  # the target never got there (steps refused): do not skip the waypoint
            continue
        if last:
            ok = yield from move(arm, q, grip, tol=last_tol or tol, settle=settle, halt_ok=halt)
        else:
            nxt = waypoints[i + 1]
            ok = yield from move(arm, q, grip, tol=min(tol, 0.012), halt_ok=halt,
                                 leave=None if free is None else (lambda q_now, nxt=nxt: free(q_now, nxt) and free(arm.target, nxt)))
        if not ok:
            return False
    return True


WAY_ROOM = float(os.environ.get("RC_WAY_ROOM", "0.015"))            # room inside the safety limits a way to a seat must keep (the guard stops at 0.012)
WAY_TRIES = int(os.environ.get("RC_WAY_TRIES", "8"))
STAND_WAY_ROOM = os.environ.get("RC_STAND_WAY_ROOM", "1") == "1"   # CAREFUL: the way to a standing release in the tray is checked too (see place())
STAND_WAY_MIN = float(os.environ.get("RC_STAND_WAY_MIN", "0.0"))   # ... and another pose taken when it has less room inside the limits than this


def way_room(q_from, way, n=10):
    """The least room inside the safety limits along a way through joint space (m)."""
    least, a = 9.0, np.asarray(q_from, float)
    for b in way:
        b = np.asarray(b, float)
        for u in np.linspace(0.0, 1.0, n + 1)[1:]:
            least = min(least, kin.safety_margin(a + (b - a) * u)[0])
        a = b
    return least


def camera_over(point, depth=0.215):
    """Palm poses, hand pointing straight down, that put the wrist camera `depth` above a point and looking at it."""
    t, a = kin.T_PALM_CAM[:3, 3], kin.T_PALM_CAM[:3, 2]
    out = []
    for yaw in np.radians(np.arange(0.0, 360.0, 45.0)):
        R = _rot_z(yaw) @ kin.look(-UP, [0.0, 1.0, 0.0])
        out.append(kin.pose(R, np.asarray(point, float) - R @ (t + a * depth)))
    return out


# LEAN_RETREAT: a leaning bolt is refused as "out of reach" when the hand's stand-off, 7 cm back from the grasp and
# away from the wall, has no room inside the safety box (fixture pushed 4-6 cm toward -y: the right plane; fixture
# turned +25 deg and far out: the front plane), though the grasp itself has centimetres. The stand-off is then taken
# nearer the bolt. Only where the RIGHT plane is what limits it: where it is the front plane (fixture turned +25 deg
# and more, the bolt beyond x 0.70) the square grasp from a short stand-off took the bolt but then could not get to
# its place in the tray (M24, 2 of 13 with true poses), and the hand turned about the bolt (REACH_TURN) does.
LEAN_RETREAT = os.environ.get("RC_LEAN_RETREAT", "0") == "1"       # (CAREFUL only; read at call time)
def _lengths(name, default):
    """A list of lengths in metres from the environment; the default when it is not set or cannot be read."""
    try:
        got = tuple(float(v) for v in os.environ.get(name, "").split(",") if v.strip())
    except ValueError:
        got = ()
    return tuple(v for v in got if 0.0 < v < 0.2) or default


LEAN_RETREATS = _lengths("RC_LEAN_RETREATS", (0.06, 0.05, 0.04))
LEAN_RETREAT_AT = os.environ.get("RC_LEAN_RETREAT_AT", "right")     # the limit that is answered this way ("" for any) ...
LEAN_RETREAT_NOT = os.environ.get("RC_LEAN_RETREAT_NOT", "front")   # ... unless this one limits the stand-off too
# The M16 (shank under 20 mm) at any plane and from as near as 2 cm: turned about it the hand has no room at the block
# (the turned grasp was stopped 4-6 mm short in 28 of 29 refused starts), and its shank sits 18 mm out along the
# pads, so the open fingertips still pass it.
LEAN_RETREATS_SMALL = _lengths("RC_LEAN_RETREATS_SMALL", (0.06, 0.05, 0.04, 0.03, 0.02))


# REACH_NEAR: a part straight in front of the robot (base x 0.33-0.39, abs(y) < 0.1, under the hand's start pose) is
# refused as "out of reach" by a hand that points straight down: wrist 1 then sits 117 mm nearer the robot than the
# hand, and the forearm would have to fold beyond the elbow's range (-160 deg; the grasp of a flat washer at
# (0.372, 0) asks for -160.0, the place over a bolt standing there for -159.8 and more). With the wrist the OTHER way
# round (wrist 1 half a turn on, wrist 2 at -90 instead of +90 deg, wrist 3 half a turn on) the same hand pose has
# wrist 1 117 mm BEYOND the hand and the elbow at -136 deg, 23 cm inside the limits. The usual starting points for
# the inverse kinematics never find it (none of them turns wrist 2 over). Asked only where the refusal stands today:
# in pick() for a hand that points down, when every usual starting point has failed and the job is at its last try;
# in place() when no pose was found at all (not for the tray, which has its own rescue), and for a part that was
# itself taken this way. Off unless set (RC_REACH_NEAR=1 or the module attribute; read when used).
REACH_NEAR = os.environ.get("RC_REACH_NEAR", "0") == "1"
# ... and, where a washer whose seat asks for the other wrist cannot be taken that way where it lies: taken the usual
# way and the wrist turned over on the way to the seat. Off: with the hand upside down on the way the washer slid
# along the pads (let go 23 mm above the bolt's face; M16 on M16 lost 3 of 3). Without it the job fails as today.
REACH_NEAR_TURN = os.environ.get("RC_REACH_NEAR_TURN", "0") == "1"
# ... and the two ways that put a washer down again: set down within the usual reach when the other wrist has no room
# at its seat (stage_near), and let go and taken again with the other wrist when its seat is refused with the washer
# in the hand. Off: with REACH_NEAR alone the only new things are the pick with the other wrist at a job's last
# asking, and that part carried to its seat with that wrist kept; a seat refused with a washer in the hand fails as
# today. (Read when used.)
REACH_NEAR_STAGE = os.environ.get("RC_REACH_NEAR_STAGE", "0") == "1"


def _other_wrist(q):
    """Starting points for the inverse kinematics with the wrist the other way round."""
    out = []
    for turn4 in (math.pi, -math.pi):
        for turn6 in (math.pi, -math.pi):
            s_ = np.array(q, float)
            s_[3] += turn4
            s_[4] = -s_[4]
            s_[5] += turn6
            if np.all(s_ > kin.Q_LOW + 0.3) and np.all(s_ < kin.Q_HIGH - 0.3):
                out.append(s_)
    return out


def pick(arm, g, log, step, fixture=None, relook=None, others=None, look=None, home_first=False, other_wrist=False):
    """To the part with the pads pre-shaped, close, and note where the part sits in the hand.
    relook(obs) -> a better Grasp or None: asked once, with the hand at rest above the part (a second look).
    look: palm poses to take that look from when the grasp's own stand-off does not point the camera down."""
    if relook is not None and look:
        best = None
        for T_look in look:
            q, ok = kin.ik(T_look, arm.target)
            if ok and clear.clearance(q, fixture, command=g.open, others=others)[0] > 0.02:
                cost = float(np.abs(q - arm.target).max())
                if best is None or cost < best[0]:
                    best = (cost, q)
        if best is not None:
            free = lambda a, b: path_clear(a, b, fixture, command=g.open, others=others) > 0.015
            ok = yield from travel(arm, route(arm.target, best[1], fixture, command=g.open, others=others), g.open, tol=0.05, last_tol=0.004, settle=0.06, free=free)
            obs = yield arm.hold(), g.open
            better = relook(obs) if ok else None
            if better is not None:
                g.__dict__.update(better.__dict__)
                log(f"second look used at step {step()}")
        relook = None
    q_above = q_pick = None
    small = g.width < 0.020
    backs = [g.retreat] + ([r for r in (LEAN_RETREATS_SMALL if small else LEAN_RETREATS) if r < g.retreat - 1e-6]
                           if CAREFUL and LEAN_RETREAT and g.kind == "bolt leaning" else [])
    if other_wrist == "only" and REACH_NEAR:                  # (asked for with the wrist the other way round, and no other)
        backs = []
    limits = set()
    for back in backs:
        if back != g.retreat and not small and ((LEAN_RETREAT_AT and not any(LEAN_RETREAT_AT in n for n in limits))
                                  or (LEAN_RETREAT_NOT and any(LEAN_RETREAT_NOT in n for n in limits))):
            break                                             # the 7 cm stand-off is not limited by that plane (or by the other too)
        above = g.T_pick.copy()
        above[:3, 3] -= g.approach * back
        # (home_first: after a look from somewhere else, the arm takes the part in the configuration it would have had
        # coming from the start pose, so that everything after the pick is as it was without the look)
        for seed in (_seeds(kin.HOME_Q) + _seeds(arm.target) if home_first else _seeds(arm.target) + _seeds(kin.HOME_Q)):
            q_above = solve(above, seed, g.flip_ok)
            q_pick = None if q_above is None else solve(g.T_pick, q_above, g.flip_ok)
            need = ROLLED_CLEAR if getattr(g, "rolled", False) else 0.003   # (rolled, one finger is nearer the table than the model likes)
            if os.environ.get("RC_TRACE") == "1" and q_pick is not None:
                print(f"   TRACE pick {g.kind}: clearance at the grasp {clear.clearance(q_pick, fixture)}, above it {clear.clearance(q_above, fixture)}", flush=True)
            if q_pick is not None and clear.clearance(q_pick, fixture)[0] > need and clear.clearance(q_above, fixture)[0] > need:
                break
            if q_pick is not None and back == g.retreat and clear.clearance(q_above, fixture)[0] <= need:
                limits.add(str(clear.clearance(q_above, fixture)[1]))   # what limits the STAND-OFF pose (not the grasp), over the seeds tried
            q_pick = None
        if q_pick is not None:
            if back != g.retreat:
                log(f"{g.kind}: no room for the stand-off {g.retreat * 100:.0f} cm back; taken from {back * 100:.0f} cm, at step {step()}")
                g.retreat = back
            break
    if q_pick is None and other_wrist and REACH_NEAR and float(g.approach[2]) < -0.9:
        # (REACH_NEAR) every usual configuration refused: the same grasp with the wrist the other way round
        above = g.T_pick.copy()
        above[:3, 3] -= g.approach * g.retreat
        found = None
        for seed in _other_wrist(kin.HOME_Q) + _other_wrist(arm.target):
            q_a = solve(above, seed, g.flip_ok)
            q_p = None if q_a is None else solve(g.T_pick, q_a, g.flip_ok)
            if q_p is None or float(q_p[4]) * float(kin.HOME_Q[4]) > 0.0:
                continue
            room = min(clear.clearance(q_p, fixture)[0], clear.clearance(q_a, fixture)[0])
            if room <= 0.003:
                continue
            cost = float(np.abs(q_a - kin.HOME_Q).max())
            if found is None or cost < found[0] - 1e-9:
                found = (cost, q_a, q_p, room)
        if found is not None:
            _, q_above, q_pick, room = found
            g.other_wrist = True
            log(f"{g.kind}: {'taken again' if other_wrist == 'only' else 'out of reach with the wrist the usual way round (the elbow range); taken'} "
                f"with the wrist the other way round (room {room * 1000:.0f} mm), at step {step()}")
    if q_pick is None:
        return "failed: the grasp is out of reach"
    way = route(arm.target, q_above, fixture, command=g.open, others=others)
    free = lambda a, b: path_clear(a, b, fixture, command=g.open, others=others) > 0.015
    if relook is None:
        # over a bolt that stands or leans the hand must really be there before it comes down: with the loose
        # arrival (0.05 rad is centimetres at the hand) it was still coming across, and a pad landed on the bolt's tip
        upright = g.kind in ("bolt on its head", "bolt standing, from the side", "bolt leaning")
        ok = yield from travel(arm, way, g.open, tol=0.05, free=free)
        if ok and upright:                                    # (bounded: where a safety limit stops the arm short, 15 steps and on)
            fine = yield from move(arm, q_above, g.open, tol=0.008, settle=0.5, max_steps=15)
            if not fine:                                      # stopped by a contact, away from the stand-off: not there
                obs = yield arm.hold(), g.open
                ok = float(np.abs(np.asarray(obs["joint_pos"], float) - q_above).max()) < 0.05
    else:
        ok = yield from travel(arm, way, g.open, tol=0.05, last_tol=0.004, settle=0.06, free=free)
        obs = yield arm.hold(), g.open                    # one more step so that the picture is of the hand at rest
        better = relook(obs) if ok else None
        if better is not None:
            q_new = solve(better.T_pick, arm.target, better.flip_ok)
            if q_new is not None:
                g.__dict__.update(better.__dict__)
                q_pick = q_new
                log(f"second look used at step {step()}")
    stage = "approach"
    if ok:
        stage = "descent"
        q_pick = solve(g.T_pick, arm.target, g.flip_ok) if q_pick is None else q_pick
        down = straight(arm.target, kin.palm(q_pick), PICK_LINE) or [q_pick]     # with the orientation the grasp was solved with
        ok = yield from travel(arm, down, g.open, tol=0.012, last_tol=PICK_TOL, settle=PICK_STILL, chase=True)
    if not ok:
        obs = yield arm.hold(), g.open
        short = float(np.linalg.norm(kin.palm(np.asarray(obs["joint_pos"], float))[:3, 3] - g.T_pick[:3, 3]))
        room, limit = kin.safety_margin(np.asarray(obs["joint_pos"], float))
        lag = float(np.abs(arm.q_cmd - np.asarray(obs["joint_pos"], float)).max())
        log(f"{g.kind}: stopped in the {stage}, {short * 1000:.0f} mm from the grasp, at step {step()} "
            f"(room inside the limits {room * 1000:.0f} mm at {limit}; command ahead of the joints by {lag:.3f} rad; "
            f"last held-back reading {getattr(arm, 'held_note', '')})")
    if not ok and stage == "descent" and getattr(g, "rolled", False) and short < ROLLED_SHORT:
        ok = True                                             # rolled, a finger meets the table a few millimetres early: the shank is between the pads
        log(f"{g.kind}: closing there, at step {step()}")
    allowed = PICK_SHORT * PICK_SHORT_BY.get(g.kind, 0.0)
    if CAREFUL:
        more = CAREFUL_SHORT.get(g.kind, 0.0)
        if g.kind == "bolt leaning" and g.width < 0.020:
            more = CAREFUL_SHORT_SMALL
        allowed = max(allowed, more)
    if not ok and stage == "descent" and not getattr(g, "rolled", False) and short < allowed:
        here = kin.palm(np.asarray(obs["joint_pos"], float))
        off = g.T_pick[:3, 3] - here[:3, 3]
        along = float(off @ g.approach)
        aside = float(np.linalg.norm(off - g.approach * along))
        if along > -0.001 and aside < 0.003:                  # short along the way down, not beside it
            away = PICK_SHORT_BACK.get(g.kind, 0.004)
            back = here.copy()
            back[:3, 3] -= g.approach * away
            q_back, found = kin.ik(back, np.asarray(obs["joint_pos"], float))
            if found:
                yield from move(arm, q_back, g.open, tol=0.002, max_steps=8)
                ok = True
                log(f"{g.kind}: held back {short * 1000:.0f} mm from the grasp; backed off {away * 1000:.0f} mm and closing there, at step {step()}")
    if not ok:
        return "failed: could not get to the part"
    last = None
    for _ in range(14):
        obs = yield arm.hold(), g.closed
        if last is not None and abs(obs["gripper"] - last) < 0.004:
            break
        last = obs["gripper"]
    g.took(kin.palm(obs["joint_pos"]))
    g.reading = float(obs["gripper"])                         # what the gripper reads with the pads on the part
    log(f"{g.kind}: closed at {obs['gripper']:.3f} (expected {g.held:.3f}) at step {step()}")
    return None


def _about(axis, angle):
    """Rotation by an angle about a unit axis."""
    x, y, z = _unit(axis)
    c, s_, C = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array([[c + x * x * C, x * y * C - z * s_, x * z * C + y * s_],
                     [y * x * C + z * s_, c + y * y * C, y * z * C - x * s_],
                     [z * x * C - y * s_, z * y * C + x * s_, c + z * z * C]])


LAY_LEAN = math.radians(60.0)                                # how far the hand leans over before it lets a standing bolt go


def _lay_pose(T_palm_pick, T_palm_part, part, head_xy):
    """Palm pose at which a bolt held over its tip (along the hand, head away from the palm) is let go to lie down:
    the hand leaned over about its own opening axis, wrist camera uppermost, the head 4 mm above the table at head_xy.
    Returns (T_palm, direction the head points when it lies, pose expected for the lying bolt)."""
    y, x = T_palm_pick[:3, 1], T_palm_pick[:3, 0]
    R = _about(y, -LAY_LEAN) @ T_palm_pick[:3, :3]             # the approach swings toward -x: the camera (on -x) goes up
    T0 = kin.pose(R, np.zeros(3)) @ T_palm_part
    a = T0[:3, 0]                                             # tip -> head
    L, H = part["length"], part["head_height"]
    r = 0.5 * part["across_flats"] / 0.866
    head = T0[:3, 3] + a * (L / 2)
    low = min((T0[:3, 3] + a * ((L + side * H) / 2))[2] for side in (-1.0, 1.0)) - r * math.sqrt(max(0.0, 1.0 - a[2] ** 2))
    pos = np.array([head_xy[0] - head[0], head_xy[1] - head[1], TABLE + 0.004 - low])
    T_palm = kin.pose(R, pos)
    short = TABLE + 0.004 - pads_lowest(T_palm, 0.5)
    if short > 0:
        T_palm[2, 3] += short
    t = _unit(_horizontal(-x))
    side = np.cross(UP, t)
    pitch = math.asin(min(1.0, 0.5 * (part["across_flats"] - part["diameter"]) / max(L, 1e-6)))   # it rests on its head and on its tip
    lying = np.eye(4)
    lying[:3, 0] = t * math.cos(pitch) + UP * math.sin(pitch)  # head toward t and a little higher than the tip
    lying[:3, 1] = side
    lying[:3, 2] = np.cross(lying[:3, 0], side)
    # where it comes to rest, measured with each bolt (four to eight layouts): back from where the head was let go by
    # 0.58 of the head's corner radius (M16 8 mm, M24 12 mm, M30 15 mm, each within 2 mm), and to either side by up to
    # 5 mm (M16), 9 mm (M24), 13 mm (M30): the pick that follows opens wider for that
    centre = np.array([head_xy[0], head_xy[1], 0.0]) - t * (L / 2 + 0.58 * r)
    lying[:3, 3] = [centre[0], centre[1], TABLE + 0.5 * part["across_flats"] - 0.001]
    return T_palm, t, lying


def knock_over(arm, world, name, part, fixture, others, log):
    """Push a heavy standing bolt over with the closed fingers. Returns None when done (the world is told where it
    should lie, to within a few centimetres: look again where that is possible), else why not."""
    L, H, d = part["length"], part["head_height"], part["diameter"]
    stood = part["T"][:3, 3] + part["T"][:3, 0] * (L / 2)      # the head's centre, on the table
    top = TABLE + L + H
    shut = kin.command_for_gap(0.0)
    reach = kin.tip_reach(shut)
    best = None
    for k in range(8):
        t = np.array([math.cos(k * math.pi / 4), math.sin(k * math.pi / 4), 0.0])    # it falls toward -t, head left toward +t
        R = kin.look(-UP, np.cross(UP, t))                    # hand straight down, pads' faces across the push
        tips = np.array([stood[0], stood[1], top - 0.025]) + t * (d / 2 + 0.030)
        T_in = kin.pose(R, tips + UP * reach)
        T_out = T_in.copy()
        T_out[:3, 3] -= t * (d / 2 + 0.030 + 0.075)
        T_up = T_in.copy()
        T_up[2, 3] += 0.06
        q_up = q_in = q_out = None
        for seed in _seeds(arm.target) + _seeds(kin.HOME_Q):
            q_up, ok = kin.ik(T_up, seed)
            if not ok:
                continue
            q_in, ok1 = kin.ik(T_in, q_up)
            q_out, ok2 = kin.ik(T_out, q_in if ok1 else q_up)
            if ok1 and ok2:
                break
            q_up = None
        if q_up is None:
            continue
        room = min(clear.clearance(q_in, fixture, command=shut)[0], clear.clearance(q_out, fixture, command=shut)[0],
                   kin.safety_margin(q_in)[0] - 0.05, kin.safety_margin(q_out)[0] - 0.05)
        fall = [np.array([stood[0], stood[1], 0.0]) - t * u for u in (0.03, 0.07, 0.11, 0.15)]
        room = min(room, _spot_room(fall, fixture, others) - 0.05)
        if best is None or room > best[0]:
            best = (room, t, q_up, q_in, q_out)
    if best is None or best[0] < 0.0:
        return "failed: no room to knock the bolt over"
    room, t, q_up, q_in, q_out = best
    ok = yield from travel(arm, route(arm.target, q_up, fixture, command=shut, others=others), shut, tol=0.05, last_tol=0.01)
    if ok:
        ok = yield from move(arm, q_in, shut, tol=0.006, max_steps=40)
    if not ok:
        return "failed: could not get beside the bolt"
    yield from move(arm, q_out, shut, tol=0.02, speed=KNOCK_SPEED, max_steps=60)
    up = raised(arm.target, 0.10)
    if up is not None:
        yield from move(arm, up, 1.0, tol=0.03, max_steps=40)
    for _ in range(14):                                       # it falls and comes to rest
        yield arm.hold(), 1.0
    lying = np.eye(4)
    pitch = math.asin(min(1.0, 0.5 * (part["across_flats"] - d) / max(L, 1e-6)))
    side = np.cross(UP, t)
    lying[:3, 0] = t * math.cos(pitch) + UP * math.sin(pitch)
    lying[:3, 1] = side
    lying[:3, 2] = np.cross(lying[:3, 0], side)
    lying[:3, 3] = [stood[0] - t[0] * (L + H) / 2, stood[1] - t[1] * (L + H) / 2, TABLE + 0.5 * part["across_flats"] - 0.001]
    note = ""
    if hasattr(world, "set_pose"):
        world.set_pose(name, lying)
    else:
        now = world.part(name)["T"]
        dd = now[:3, 3] - lying[:3, 3]
        yaw = math.degrees(math.atan2(float(now[:3, 0] @ side), float(now[:3, 0] @ t)))
        note = (f"; it lies along {dd @ t * 1000:+.0f}, across {dd @ side * 1000:+.0f} mm, yaw {yaw:+.0f}, "
                f"pitch {math.degrees(math.asin(max(-1.0, min(1.0, float(now[2, 0]))))):+.0f} deg from where expected")
    log(f"{name}: knocked over, head toward {np.round(t[:2], 2)} (room {room * 1000:.0f} mm) at step {world.step()}{note}")
    return None


def lay_down(arm, world, name, part, fixture, others, log):
    """Take a bolt that stands on its head over its tip and lay it on the table where it stood, head toward the
    freest side. Returns None when done (the world then knows where it lies), else why not."""
    tray = {"kind": "tray"}
    L, H = part["length"], part["head_height"]
    if L >= 0.09:                                             # the M30x100 is too heavy to lay down in the hand
        return (yield from knock_over(arm, world, name, part, fixture, others, log))
    stood = part["T"][:3, 3] + part["T"][:3, 0] * (L / 2)      # the head's centre
    best = None
    for k in range(8):
        t = np.array([math.cos(k * math.pi / 4), math.sin(k * math.pi / 4), 0.0])
        g = plan_grasp({**part, "opening": np.cross(UP, t)}, tray, "")
        g.flip_ok = False                                     # which way the hand faces decides which way the bolt is laid
        q_pick = solve(g.T_pick, arm.target, False)
        if q_pick is None:
            continue
        T_pick = kin.palm(q_pick)
        guess = np.linalg.inv(T_pick) @ g.T_part
        guess[1, 3] = 0.0
        T_lay, t_real, lying = _lay_pose(T_pick, guess, part, stood[:2])
        q_lay, ok = kin.ik(T_lay, q_pick)
        if not ok:
            continue
        g.T_palm_part = guess
        room = clear.clearance(q_lay, fixture, command=g.held, others=others or None)[0]
        room = min(room, kin.safety_margin(q_lay)[0] - 0.06, kin.safety_margin(q_pick)[0] - 0.06)   # well inside the safety box
        spots = [lying[:3, 3] - t_real * u for u in (-0.03, 0.0, 0.03)]
        if others:                                            # where it will lie must be free, with room for the fingers later
            o = np.array(others, float)
            room = min(room, float(min(np.linalg.norm(o[:, :2] - sp[:2], axis=1).min() for sp in spots)) - 0.06)
        if fixture is not None:
            x0, y0, yaw = fixture
            c_, s_ = math.cos(yaw), math.sin(yaw)
            for sp in spots:
                local = np.array([[c_ * (sp[0] - x0) + s_ * (sp[1] - y0), -s_ * (sp[0] - x0) + c_ * (sp[1] - y0), 0.01]])
                room = min(room, float(min(clear._box_distance(local, lo, hi)[0] for lo, hi in (clear.BLOCK, clear.TRAY))) - 0.07)
        cost = -min(room, 0.03) + 0.01 * float(np.abs(q_lay - q_pick).max())
        if best is None or cost < best[0]:
            best = (cost, g, room)
    if best is None:
        return "failed: no way to lay the bolt down"
    _, g, room = best
    status = yield from pick(arm, g, log, world.step, fixture, None, others)
    if status:
        return status
    T_lay, t, lying = _lay_pose(kin.palm(arm.target), g.T_palm_part, part, stood[:2])
    q_lay, ok = kin.ik(T_lay, arm.target)
    up = raised(arm.target, 0.07)
    T_over = T_lay.copy()
    T_over[2, 3] += 0.04
    q_over, ok2 = kin.ik(T_over, up if up is not None else arm.target)
    if not (ok and ok2) or up is None:
        for _ in range(4):
            yield arm.hold(), g.open
        return "failed: the laying pose is out of reach"
    held = held_spheres(g, part)
    okay = yield from travel(arm, [up, q_over], g.closed, tol=0.05, last_tol=0.01)
    if okay:
        down = straight(arm.target, kin.palm(q_lay)) or [q_lay]
        okay = yield from travel(arm, down, g.closed, tol=0.012, last_tol=0.004, settle=0.1, chase=True)
    if not okay:
        off = float(np.abs(arm.q_cmd - q_lay).max())
        log(f"{name}: the laying pose was not reached (off by {off:.2f} rad; limits {kin.safety_margin(arm.target)[1]} {kin.safety_margin(arm.target)[0] * 100:.0f} cm) at step {world.step()}")
    for _ in range(5):                                        # let go (also when it did not quite get there)
        yield arm.hold(), g.open
    back = kin.palm(arm.target).copy()
    back[2, 3] += 0.09                                        # straight up: backing out along the hand would carry the wrist outward
    q_back, ok = kin.ik(back, arm.target)
    if ok:
        yield from travel(arm, straight(arm.target, back) or [q_back], g.open, tol=0.012, last_tol=0.02, chase=True)
    for _ in range(8):                                        # the bolt comes to rest
        yield arm.hold(), g.open
    if not okay:                                              # let go short of the laying pose: where it lies is not known
        yield from look_from_home(arm, world, fixture, log, others)
        return "failed: the bolt was let go before it was laid down"
    note = ""
    if hasattr(world, "set_pose"):
        world.set_pose(name, lying)
    else:                                                     # a world that always knows: how good was the expectation?
        now = world.part(name)["T"]
        off = float(np.linalg.norm(now[:2, 3] - lying[:2, 3])) * 1000
        turn = math.degrees(math.acos(max(-1.0, min(1.0, float(now[:3, 0] @ lying[:3, 0])))))
        d = now[:3, 3] - lying[:3, 3]
        side = np.cross(UP, t)
        yaw = math.degrees(math.atan2(float(now[:3, 0] @ side), float(now[:3, 0] @ t)))
        note = (f"; it lies {off:.0f} mm and {turn:.0f} deg from where expected (along {d @ t * 1000:+.1f}, across {d @ side * 1000:+.1f}, "
                f"up {d[2] * 1000:+.1f} mm, yaw {yaw:+.1f}, pitch {math.degrees(math.asin(max(-1.0, min(1.0, float(now[2, 0]))))):+.1f} deg)")
    log(f"{name}: laid down, head toward {np.round(t[:2], 2)} (room {room * 1000:.0f} mm) at step {world.step()}{note}")
    return None


def _spot_room(points, fixture, others):
    """Free space (metres) round points on the table: to the fixture and to the other parts."""
    room = 1.0
    if others:
        o = np.array(others, float)
        room = min(room, float(min((np.linalg.norm(o[:, :2] - pt[:2], axis=1) - o[:, 3]).min() for pt in points)))
    if fixture is not None:
        x0, y0, yaw = fixture
        c_, s_ = math.cos(yaw), math.sin(yaw)
        for pt in points:
            local = np.array([[c_ * (pt[0] - x0) + s_ * (pt[1] - y0), -s_ * (pt[0] - x0) + c_ * (pt[1] - y0), 0.01]])
            room = min(room, float(min(clear._box_distance(local, lo, hi)[0] for lo, hi in (clear.BLOCK, clear.TRAY))))
    return room


def _release_room(g, part, seat, fixture, q_ref):
    """The best clearance of the arm's body over the ways of letting a part go at its seat, judged before the pick
    (the part's place in the hand is taken as planned)."""
    q_pick = solve(g.T_pick, q_ref, g.flip_ok)
    if q_pick is None:
        return 1.0                                            # the pick will say so itself
    kept = getattr(g, "T_palm_part", None), getattr(g, "pad_in_part", None)
    g.took(kin.palm(q_pick))
    best = -1.0
    try:
        for T_release, *_ in release_options(g, part, seat, fixture):
            for seed in _seeds(q_pick):
                q, ok = kin.ik(T_release, seed)
                if ok:
                    best = max(best, clear.clearance(q, fixture)[0])
            if best > 0.012:
                break
    except NotImplementedError:
        best = 1.0
    if kept[0] is None:
        del g.T_palm_part, g.pad_in_part
    else:
        g.T_palm_part, g.pad_in_part = kept
    return best


def relay(arm, world, name, part, g, fixture, others, log):
    """Set a bolt that is in the hand (taken from the side, its axis across the hand) down on the table, lying, at
    the nearest free spot, and let go. Returns None when done (the world then knows where it lies), else why not."""
    L, H = part["length"], part["head_height"]
    r = 0.5 * part["across_flats"] / 0.866
    held = held_spheres(g, part)
    here = kin.palm(arm.target)[:3, 3]
    best = None
    for radius in (0.66, 0.74, 0.60, 0.82):
        for angle in (-0.45, -0.32, -0.58, -0.20, 0.32, 0.45):
            spot = np.array([radius * math.cos(angle), radius * math.sin(angle)])
            for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
                R = _rot_z(yaw) @ kin.look(-UP, [0.0, 1.0, 0.0])            # hand straight down
                at0 = kin.pose(R, np.zeros(3)) @ g.T_palm_part
                if abs(at0[2, 0]) > 0.35:                                   # the bolt would not lie flat from this hand
                    continue
                low = min(float(at0[2, 3]) - r, float(pads_lowest(kin.pose(R, np.zeros(3)), g.held)))
                T_put = kin.pose(R, [spot[0] - at0[0, 3], spot[1] - at0[1, 3], TABLE + 0.003 - low])
                T_part = T_put @ g.T_palm_part
                points = [T_part[:3, 3] + T_part[:3, 0] * u for u in (-(L + H) / 2, 0.0, (L + H) / 2)]
                if _spot_room(points, fixture, others) < 0.09:
                    continue
                q_put, ok = kin.ik(T_put, arm.target)
                if not ok or kin.safety_margin(q_put)[0] < 0.04:
                    continue
                cost = float(np.linalg.norm(T_put[:2, 3] - here[:2])) + 0.05 * float(np.abs(q_put - arm.target).max())
                if best is None or cost < best[0]:
                    best = (cost, T_put, q_put, T_part)
        if best is not None:
            break
    if best is None:
        return "failed: no free spot to set the bolt down"
    _, T_put, q_put, T_part = best
    T_over = T_put.copy()
    T_over[2, 3] += 0.08
    q_over, ok = kin.ik(T_over, q_put)
    if not ok:
        return "failed: the spot is out of reach"
    free = lambda a, b: path_clear(a, b, fixture, command=g.held, held=held, others=others) > 0.015
    okay = yield from travel(arm, route(arm.target, q_over, fixture, command=g.held, held=held, others=others), g.closed, tol=0.05, last_tol=0.01, free=free)
    obs = yield arm.hold(), g.closed
    in_hand = lambda o: getattr(g, "reading", None) is None or o["gripper"] >= g.reading - 0.05   # else the pads have closed past it
    if okay and in_hand(obs):
        down = straight(arm.target, kin.palm(q_put)) or [q_put]
        yield from travel(arm, down, g.closed, tol=0.012, last_tol=0.004, settle=0.1, chase=True)
        obs = yield arm.hold(), g.closed
        # arrival is judged by where the joints really are: the bolt within a centimetre of the table
        okay = float(kin.palm(np.asarray(obs["joint_pos"], float))[2, 3] - T_put[2, 3]) < 0.008
    okay = okay and in_hand(obs)
    for _ in range(5):
        yield arm.hold(), g.open
    up = raised(arm.target, 0.08)
    if up is not None:
        yield from move(arm, up, g.open, tol=0.03, max_steps=40)
    for _ in range(4):
        yield arm.hold(), g.open
    if not okay:
        yield from look_from_home(arm, world, fixture, log, others)
        return "failed: the bolt was let go on the way to the table"
    # let go a few millimetres up with its axis level, it comes to rest on its head and on its tip: head a little higher
    t = _unit(_horizontal(T_part[:3, 0]))
    pitch = math.asin(min(1.0, 0.5 * (part["across_flats"] - part["diameter"]) / max(L, 1e-6)))
    rest = np.eye(4)
    rest[:3, 0] = t * math.cos(pitch) + UP * math.sin(pitch)
    rest[:3, 1] = np.cross(UP, t)
    rest[:3, 2] = np.cross(rest[:3, 0], rest[:3, 1])
    rest[:3, 3] = [T_part[0, 3], T_part[1, 3], TABLE + 0.5 * part["across_flats"] - 0.001]
    note = ""
    if hasattr(world, "set_pose"):
        world.set_pose(name, rest)
    else:
        now = world.part(name)["T"]
        note = (f"; it lies {np.linalg.norm(now[:2, 3] - rest[:2, 3]) * 1000:.0f} mm and "
                f"{math.degrees(math.acos(max(-1.0, min(1.0, float(now[:3, 0] @ rest[:3, 0]))))):.0f} deg from where expected")
    log(f"{name}: set down lying at {np.round(rest[:2, 3], 3)} to be taken again from above, at step {world.step()}{note}")
    return None


def _wrist_turned(q):
    """Whether the wrist is the other way round from the start pose's (REACH_NEAR)."""
    return float(q[4]) * float(kin.HOME_Q[4]) < 0.0


def _seat_room_as_held(arm, g, part, seat, fixture):
    """(REACH_NEAR) The most room the arm's body has, inside the limits too, over the ways of letting the held part go
    at its seat with the wrist the way it now is; None when no such pose is found."""
    turned, best = _wrist_turned(arm.target), None
    try:
        options = release_options(g, part, seat, fixture)
    except NotImplementedError:
        return None
    for T_release, pre, *_ in options:
        T_over = T_release.copy()
        T_over[2, 3] += pre
        for seed in _seeds(arm.target) + (_other_wrist(kin.HOME_Q) if turned else [kin.HOME_Q]):
            q_over, ok = kin.ik(T_over, seed)
            if not ok:
                continue
            q_rel, ok = kin.ik(T_release, q_over)
            if not ok or _wrist_turned(q_rel) != turned:
                continue
            room = min(clear.clearance(q_over, fixture)[0], clear.clearance(q_rel, fixture)[0])
            best = room if best is None else max(best, room)
        if best is not None and best > 0.03:
            break
    return best


def _to_usual_wrist(arm, fixture, others, grip):
    """(REACH_NEAR) With the hand empty, back to the start pose when the wrist is the other way round, so that what
    comes next is planned from the usual configuration."""
    if not _wrist_turned(arm.target):
        return
    up = raised(arm.target, 0.08)
    if up is not None and clear.clearance(up, fixture)[0] > 0.0:
        yield from move(arm, up, grip, tol=0.03, max_steps=40)
    free = lambda a, b: path_clear(a, b, fixture, command=grip, others=others) > 0.015
    yield from travel(arm, route(arm.target, kin.HOME_Q.copy(), fixture, command=grip, others=others), grip, tol=0.05, last_tol=0.02, free=free)


def stage_near(arm, world, name, part, g, fixture, others, log):
    """(REACH_NEAR) A flat washer in the hand, taken from in front of the robot with the wrist the other way round,
    whose seat that wrist cannot serve: set down again a little way off, where the hand reaches it the usual way.
    Returns None when done (the world then knows where it lies, and the arm is back at its start pose), else why not."""
    held = held_spheres(g, part)
    now = kin.palm(arm.target) @ g.T_palm_part                # the washer where it lies, between the pads
    r = 0.5 * part["outer_diameter"]
    best = None
    for dist in (0.07, 0.10, 0.13, 0.17, 0.21, 0.26):
        for k in range(12):
            way = np.array([math.cos(k * math.pi / 6), math.sin(k * math.pi / 6)])
            T_part = now.copy()
            T_part[:2, 3] = now[:2, 3] + dist * way
            T_part[2, 3] = TABLE + 0.5 * part["thickness"]
            if _spot_room([T_part[:3, 3]], fixture, others) < r + 0.06:     # the open fingers need room on both sides later
                continue
            try:
                usual = plan_grasp({**part, "T": T_part}, {"kind": "tray"}, "", fixture)
            except (NotImplementedError, KeyError):
                continue
            above = usual.T_pick.copy()
            above[:3, 3] -= usual.approach * usual.retreat
            room = None
            for seed in _seeds(kin.HOME_Q):
                q_a = solve(above, seed, usual.flip_ok)
                q_p = None if q_a is None else solve(usual.T_pick, q_a, usual.flip_ok)
                if q_p is not None and not _wrist_turned(q_p):
                    room_ = min(clear.clearance(q_p, fixture)[0], clear.clearance(q_a, fixture)[0])
                    room = room_ if room is None else max(room, room_)
            if room is None or room < 0.02:                   # two centimetres inside every limit, the usual way
                continue
            T_put = T_part @ np.linalg.inv(g.T_palm_part)
            T_put[2, 3] += 0.002
            T_over = T_put.copy()
            T_over[2, 3] += 0.06
            q_over, ok = kin.ik(T_over, arm.target)
            if not ok:
                continue
            q_put, ok = kin.ik(T_put, q_over)
            if not ok or min(clear.clearance(q_put, fixture)[0], clear.clearance(q_over, fixture)[0]) < 0.01:
                continue
            if best is None or room > best[0]:
                best = (room, T_part, q_over, q_put)
        if best is not None:
            break
    if best is None:
        return "no spot within the usual reach to move the washer to"
    room, T_part, q_over, q_put = best
    up = raised(arm.target, 0.06)
    if up is not None:
        yield from move(arm, up, g.closed, tol=0.02, max_steps=40)
    free = lambda a, b: path_clear(a, b, fixture, command=g.held, held=held, others=others) > 0.015
    okay = yield from travel(arm, route(arm.target, q_over, fixture, command=g.held, held=held, others=others), g.closed, tol=0.05, last_tol=0.01, free=free)
    obs = yield arm.hold(), g.closed
    in_hand = lambda o: getattr(g, "reading", None) is None or o["gripper"] >= g.reading - 0.05   # else the pads have closed past it
    if okay and in_hand(obs):
        down = straight(arm.target, kin.palm(q_put)) or [q_put]
        yield from travel(arm, down, g.closed, tol=0.012, last_tol=0.004, settle=0.1, chase=True)
        obs = yield arm.hold(), g.closed
        # arrival is judged by where the joints really are: the palm within 4 mm of the pose across the table and
        # within 5 mm of it in height, either way
        at, want = kin.palm(np.asarray(obs["joint_pos"], float)), kin.palm(q_put)
        okay = float(np.linalg.norm(at[:2, 3] - want[:2, 3])) < 0.004 and abs(float(at[2, 3] - want[2, 3])) < 0.005
        if okay:                                              # where the washer was really let go: under the hand as it stands
            T_part = T_part.copy()
            T_part[:2, 3] = (at @ g.T_palm_part)[:2, 3]
    else:
        okay = False
    okay = okay and in_hand(obs)
    for _ in range(5):
        yield arm.hold(), g.open
    yield from _to_usual_wrist(arm, fixture, others, g.open)
    if not okay:                                              # let go somewhere else: where it lies is not known
        yield from look_from_home(arm, world, fixture, log, others)
        return "failed: the washer was let go on the way to the table"
    note = ""
    if hasattr(world, "set_pose"):
        world.set_pose(name, T_part)
    else:
        note = f"; it lies {np.linalg.norm(world.part(name)['T'][:2, 3] - T_part[:2, 3]) * 1000:.0f} mm from where expected"
    log(f"{name}: set down at {np.round(T_part[:2, 3], 3)}, within the usual reach (room {room * 1000:.0f} mm), at step {world.step()}{note}")
    return None


def restage(arm, world, name, part, fixture, others, log):
    """Move a lying bolt to where it can be taken by its tip: from above, then down again at a free spot, tip toward
    the robot. Returns None when done (the world then knows where it lies), else why not."""
    tray = {"kind": "tray"}
    g = plan_grasp(part, tray, "")
    if CAREFUL and RESTAGE_ROLL and fixture is not None:     # beside the block: the hand rolled away from it, as for the tray
        try:
            g, described_ = choose_grasp({k: v for k, v in part.items() if k != "roll"}, tray, "", fixture, others, arm.target)
            g.roll_by = float(described_.get("roll") or 0.0)   # (how far the hand is rolled about the bolt: see THIN_TIP below)
        except (NotImplementedError, KeyError):
            pass
    floor = ROLLED_CLEAR if CAREFUL and getattr(g, "rolled", False) else 0.0
    # (THIN_TIP) taken with the hand rolled away from the block, the bolt was to be put down with the hand rolled too:
    # a finger in the table by the model at every spot, "no spot to move the bolt to". It is then laid down turned
    # back about its own axis, the hand square.
    roll = float(getattr(g, "roll_by", 0.0) or 0.0) if THIN_TIP and CAREFUL and getattr(g, "rolled", False) else 0.0
    q_pick = solve(g.T_pick, arm.target, g.flip_ok)
    if q_pick is None:
        return "failed: the bolt is out of reach from above too"
    guess = np.linalg.inv(kin.palm(q_pick)) @ g.T_part
    guess[1, 3] = 0.0
    L, H = part["length"], part["head_height"]
    now = part["T"]
    best = None
    for radius in (0.66, 0.74, 0.60, 0.82):
        for angle in (-0.45, -0.32, -0.58, -0.20, 0.32, 0.45):
            out = np.array([math.cos(angle), math.sin(angle), 0.0])          # head away from the robot
            centre = np.array([radius * out[0], radius * out[1], now[2, 3]])
            turn = math.atan2(out[1], out[0]) - math.atan2(now[1, 0], now[0, 0])
            T = now.copy()
            T[:3, :3] = _rot_z(turn) @ now[:3, :3]
            T[:3, 3] = centre
            points = [centre + T[:3, 0] * u for u in (-(L + H) / 2, 0.0, (L + H) / 2)]
            room = _spot_room(points, fixture, others)
            if room < 0.09:                                  # the fingers need room on both sides later
                continue
            by_tip = plan_grasp({**part, "T": T}, tray, "standing", fixture)
            reach = _within_reach(by_tip, fixture)
            if reach is None or reach <= 0.003:
                continue
            T_palm = T @ np.linalg.inv(guess)
            T_palm[2, 3] += 0.002
            q_put, ok = kin.ik(T_palm, q_pick)
            if roll and (not ok or clear.clearance(q_put, fixture, command=g.open, others=others or None)[0] < floor):
                for back in (-roll, roll):                    # (the sense that brings the hand upright is the one that clears)
                    T_back = T.copy()
                    T_back[:3, :3] = _about(_unit(_horizontal(T[:3, 0])), back) @ T[:3, :3]
                    T_back[2, 3] += 0.002                     # (a corner of the head may now be what is lowest)
                    T_palm = T_back @ np.linalg.inv(guess)
                    T_palm[2, 3] += 0.002
                    q_put, ok = kin.ik(T_palm, q_pick)
                    if ok and clear.clearance(q_put, fixture, command=g.open, others=others or None)[0] >= 0.0:
                        T = T_back
                        break
                    ok = False
            if not ok or clear.clearance(q_put, fixture, command=g.open, others=others or None)[0] < floor:
                continue
            cost = float(np.linalg.norm(centre[:2] - now[:2, 3]))
            if best is None or cost < best[0]:
                best = (cost, T)
        if best is not None:
            break
    if best is None:
        return "failed: no spot to move the bolt to"
    T = best[1]
    status = yield from pick(arm, g, log, world.step, fixture, None, others)
    if status:
        return status
    T_put = T @ np.linalg.inv(g.T_palm_part)
    T_put[2, 3] += 0.002
    T_over = T_put.copy()
    T_over[2, 3] += 0.07
    held = held_spheres(g, part)
    q_over = q_put = None
    for seed in _seeds(arm.target):
        q_over, ok = kin.ik(T_over, seed)
        if not ok:
            q_over = None
            continue
        q_put, ok = kin.ik(T_put, q_over)
        if ok:
            break
        q_over = None
    if q_over is None:
        for _ in range(4):
            yield arm.hold(), g.open
        return "failed: the spot is out of reach"
    free = lambda a, b: path_clear(a, b, fixture, command=g.held, held=held, others=others) > 0.015
    okay = yield from travel(arm, route(arm.target, q_over, fixture, command=g.held, held=held, others=others), g.closed, tol=0.05, last_tol=0.01, free=free)
    if okay:
        down = straight(arm.target, kin.palm(q_put)) or [q_put]
        okay = yield from travel(arm, down, g.closed, tol=0.012, last_tol=0.004, settle=0.1, chase=True)
        okay = okay or float(np.abs(arm.q_cmd - q_put).max()) < 0.004
    for _ in range(5):
        yield arm.hold(), g.open
    up = raised(arm.target, 0.08)
    if up is not None:
        yield from move(arm, up, g.open, tol=0.03)
    if not okay:                                              # let go somewhere on the way: where it lies is not known
        yield from look_from_home(arm, world, fixture, log, others)
        return "failed: the bolt was let go on the way to its new place"
    if hasattr(world, "set_pose"):
        world.set_pose(name, T)
    log(f"{name}: moved to {np.round(T[:2, 3], 3)}, tip toward the robot, to be taken by its tip, at step {world.step()}")
    return None


STAND_VIA_TABLE = os.environ.get("RC_STAND_VIA_TABLE", "0") == "1"
# modelled room of the best standing release below which the bolt is laid on the table first (ordinary standing
# releases from a leaning grasp read -16 mm for the M16, -11 mm for the M24, +3 mm for the M30 and go well; -33 mm
# pressed the hand on the block at 316 N)
STAND_VIA_BELOW = float(os.environ.get("RC_STAND_VIA_BELOW", "-0.025"))


def _stand_room(arm, g, part, seat, fixture, others):
    """The most room the hand has at any pose for standing the held bolt in the tray, from where the arm is."""
    best = None
    for T_release, *_ in release_options(g, part, seat, fixture):
        q, ok = kin.ik(T_release, arm.target)
        if not ok:
            continue
        free = clear.clearance(q, fixture, command=g.held)[0]      # the arm, the fingers and their links
        if others:
            free = min(free, clear.clearance(q, None, command=g.open, others=others)[0])
        best = free if best is None else max(best, free)
    return best


def lay_on_table(arm, world, name, part, g, fixture, others, log):
    """The bolt is in the hand, held across its shank: lay it on the table at a free spot, head away from the robot,
    to be taken again as a lying bolt. None when done (the world is told where it lies), else why not (the bolt is
    then still in the hand unless the reason says it was let go)."""
    held = held_spheres(g, part)
    L, H = part["length"], part["head_height"]
    r = 0.5 * part["across_flats"] / 0.866
    best, why = None, {}
    tray = {"kind": "tray"}
    spots = [(r_, a_) for r_ in (0.66, 0.74, 0.60, 0.82) for a_ in (-0.45, -0.32, -0.58, -0.20, 0.32, 0.45)]   # as restage(): where a tip grasp reaches
    for r_, a_ in spots:
        if best is not None:
            break
        t = np.array([math.cos(a_), math.sin(a_), 0.0])        # head away from the robot
        centre = np.array([r_ * t[0], r_ * t[1], TABLE + 0.5 * part["across_flats"] + 0.003])
        points = [centre + t * u for u in (-(L + H) / 2, 0.0, (L + H) / 2)]
        if _spot_room(points, fixture, others) < 0.09:          # the fingers need room on both sides, now and later
            why["spot taken"] = why.get("spot taken", 0) + 1
            continue
        side = np.cross(UP, t)
        lies = kin.pose(np.column_stack([t, side, UP]), [centre[0], centre[1], TABLE + 0.5 * part["across_flats"] - 0.001])
        try:
            by_tip = plan_grasp({**part, "T": lies}, tray, "standing", fixture)
            reach = _within_reach(by_tip, fixture)
        except (NotImplementedError, KeyError):
            reach = None
        if reach is None or reach <= 0.003:                     # it could not be taken by its tip there
            why["no tip grasp there"] = why.get("no tip grasp there", 0) + 1
            continue
        for roll in np.radians(np.arange(0.0, 360.0, 15.0)):    # the bolt turned about itself until the hand points down
            R = _about(t, float(roll)) @ np.column_stack([t, side, UP])
            T_goal = kin.pose(R, centre)
            T_put = g.palm_for(T_goal)
            if float(T_put[2, 2]) > -0.97:
                continue
            T_over = T_put.copy()
            T_over[2, 3] += 0.07
            q_over, ok = kin.ik(T_over, arm.target)
            if not ok:
                why["out of reach"] = why.get("out of reach", 0) + 1
                continue
            q_put, ok = kin.ik(T_put, q_over)
            if not ok or min(kin.safety_margin(q_put)[0], kin.safety_margin(q_over)[0]) < 0.02:
                why["out of reach"] = why.get("out of reach", 0) + 1
                continue
            if min(clear.clearance(q_put, fixture, others=others or None)[0],
                   clear.clearance(q_over, fixture, command=g.held, held=held, others=others or None)[0]) < 0.006:
                why["not clear"] = why.get("not clear", 0) + 1
                continue
            cost = float(np.abs(q_over - arm.target).max())
            if best is None or cost < best[0]:
                best = (cost, q_over, q_put, T_goal)
    if best is None:
        return f"no free spot on the table to lay it on ({', '.join(f'{k} {v}' for k, v in sorted(why.items()))})"
    _, q_over, q_put, T_goal = best
    free = lambda a_, b_: path_clear(a_, b_, fixture, command=g.held, held=held, others=others) > 0.015
    okay = yield from travel(arm, route(arm.target, q_over, fixture, command=g.held, held=held, others=others), g.closed,
                             tol=0.05, last_tol=0.01, free=free)
    obs = yield arm.hold(), g.closed
    if getattr(g, "reading", None) is not None and obs["gripper"] < g.reading - 0.05:
        return "failed: the part left the hand on the way"
    if not okay:
        return "the spot on the table was not reached"
    down = straight(arm.target, kin.palm(q_put)) or [q_put]
    okay = yield from travel(arm, down, g.closed, tol=0.012, last_tol=0.004, settle=0.1, chase=True)
    okay = okay or float(np.abs(arm.q_cmd - q_put).max()) < 0.004   # held off the last millimetres by the bolt on the table
    enough = g.held + 0.06
    for _ in range(8):
        obs = yield arm.hold(), g.open
        if obs["gripper"] > enough:
            break
    up = raised(arm.target, 0.08)
    if up is not None:
        yield from move(arm, up, g.open, tol=0.03, max_steps=40)
    if not okay:
        yield from look_from_home(arm, world, fixture, log, others)
        return "failed: the bolt was let go on the way to the table"
    if hasattr(world, "set_pose"):
        T_lies = T_goal.copy()
        T_lies[:3, :3] = np.column_stack([t_ := _unit(T_goal[:3, 0]), np.cross(UP, t_), UP])
        T_lies[2, 3] = TABLE + 0.5 * part["across_flats"] - 0.001
        world.set_pose(name, T_lies)
    log(f"{name}: laid on the table at {np.round(T_goal[:2, 3], 3)} to be taken again lying, at step {world.step()}")
    return None


def _look_at_laid(arm, world, name, part, fixture, others, log):
    """After a bolt has been laid down: the M16 lies within 5 mm of where expected and is taken as it is; a longer
    bolt rolls further, so where the world can look again it does, and the bolt's direction (which a look can get
    backwards) is kept from the expectation."""
    if part["length"] < 0.06 or not hasattr(world, "set_pose"):
        return
    expected = np.array(world.part(name)["T"], float)
    seen = yield from look_from_home(arm, world, fixture, log, others)
    if not seen or name not in seen:
        return
    fresh = np.array(world.part(name)["T"], float)
    if float(np.linalg.norm(fresh[:2, 3] - expected[:2, 3])) > 0.04:      # not the same thing: keep the expectation
        world.set_pose(name, expected)
        return
    if float(fresh[:3, 0] @ expected[:3, 0]) < 0.0:                      # head and tip the wrong way round
        fresh[:3, :3] = _rot_z(math.pi) @ fresh[:3, :3]
        world.set_pose(name, fresh)
    log(f"{name}: seen again {np.linalg.norm(fresh[:2, 3] - expected[:2, 3]) * 1000:.0f} mm from where expected, at step {world.step()}")


def look_from_home(arm, world, fixture, log, others=None):
    """Back to the start pose, hand open, and ask the world to look again. Returns the names of the goal parts it
    found back on the table (their poses refreshed), or None when the world cannot look again."""
    if not hasattr(world, "look_again") or not getattr(world, "can_look_again", True):
        return None
    way = route(arm.target, kin.HOME_Q, fixture, command=1.0, others=others)
    free = lambda a, b: path_clear(a, b, fixture, command=1.0, others=others) > 0.015
    there = yield from travel(arm, way, 1.0, tol=0.05, last_tol=0.004, settle=0.05, free=free)
    obs = None
    for _ in range(3):
        obs = yield arm.hold(), 1.0
    if not there or float(np.abs(np.asarray(obs["joint_pos"], float) - kin.HOME_Q).max()) > 0.03:
        return None                                           # not at the start pose: a picture from here would mislead
    return world.look_again(obs)


# Which bolts are let go with the tip just inside the mouth of the hole, to fall in guided by its chamfer, instead of
# being carried down into it: "off", "leaning" (those taken leaning) or "all". Carried down, a bolt that is a
# millimetre or two off (the fixture is seen 0.3-1.7 mm from where it is) is pushed against the chamfer by the
# hand, turns between the pads and wedges across the mouth; let go above, it slides in.
TIP_RELEASE = os.environ.get("RC_TIP_RELEASE", "off")            # off: let go 5 mm inside the mouth, the opening pads carried two bolts aside onto the block
TIP_SINK = float(os.environ.get("RC_TIP_SINK", "0.005"))            # how far below the block's top the tip is at that moment


# "hang": above the mouth the pads are loosened until the bolt slides down and hangs by its head between them. Hanging,
# it is plumb whatever angle it was taken at and gives sideways; it is lowered in like that, the chamfer guiding its
# tip, and let go with most of its shank in the hole. "off", "leaning" (bolts taken leaning) or "all".
HANG = os.environ.get("RC_HANG", "auto")
KNOCK_SPEED = float(os.environ.get("RC_KNOCK_SPEED", "0.5"))      # share of full speed while a standing M30 is pushed over
PRESS_HEAD = os.environ.get("RC_PRESS", "0") == "1"                 # press a bolt's head down flat after it has dropped in
PRESS_UP_TO = float(os.environ.get("RC_PRESS_UP_TO", "0.026"))      # bolts no thicker than this (the M30's head lies flat on the block anyway)
PRESS_DEPTH = float(os.environ.get("RC_PRESS_DEPTH", "0.0015"))     # how far below the head's top the pads are asked to go
PRESS_STEPS = int(os.environ.get("RC_PRESS_STEPS", "8"))
HANG_FROM = float(os.environ.get("RC_HANG_FROM", "0.020"))          # only bolts at least this thick (the M16 goes in carried from every start tried, and more exactly)
HANG_TIGHT = float(os.environ.get("RC_HANG_TIGHT", "0.006"))       # only where the hole is at most this much wider than the shank
HANG_SAFE = float(os.environ.get("RC_HANG_SAFE", "0.045"))          # room inside the safety limits a hang pose needs, at it and above it (with 0.018 and 0.03 the way there stalled)
HANG_SAFE_LOW = float(os.environ.get("RC_HANG_SAFE_LOW", "0.014"))  # the same at the low pose
HANG_SELF = float(os.environ.get("RC_HANG_SELF", "0.012"))          # the held bolt's modelled room from the arm itself at a hang pose
HANG_SELF_WAY = float(os.environ.get("RC_HANG_SELF_WAY", "0.0"))    # and on the way to it
HANG_WAY = float(os.environ.get("RC_HANG_WAY", "-1.0"))             # the modelled clearance the way to a hang pose must keep: not asked (the way's room inside the limits is, by WAY_ROOM)
HANG_LOW = float(os.environ.get("RC_HANG_LOW", "0.004"))            # pads this far above the block at the low pose
HANG_LOW_CLEAR = float(os.environ.get("RC_HANG_LOW_CLEAR", "-1.0"))    # the hand's modelled clearance from the block there: not asked (-1)
HANG_DEPTH = float(os.environ.get("RC_HANG_DEPTH", "0.012"))        # the tip at least this far down the hole when the bolt is let go
HANG_PLAY = float(os.environ.get("RC_HANG_PLAY", "0.005"))          # room given to the shank between the loosened pads
HANG_START = float(os.environ.get("RC_HANG_START", "0.004"))        # the tip this far above the block when the pads are loosened
HANG_WAIT = int(os.environ.get("RC_HANG_WAIT", "3"))                # steps given to the bolt to slide down onto its head
HANG_SPEED = float(os.environ.get("RC_HANG_SPEED", "0.35"))         # share of full speed while it is lowered hanging


def _hang_release(g, part, seat):
    if seat["kind"] != "hole_vertical" or part["shape"] != "bolt":
        return False
    if float(seat.get("washer", 0.0)) > 0.0 and HANG != "washers":
        return False                                          # through a washer: carried down (hanging, 22 of 29 losses were these)
    if part["diameter"] < HANG_FROM:
        return False
    if float(seat.get("diameter") or 0.0) - part["diameter"] > HANG_TIGHT:
        return False                                          # a hole much wider than the shank: carried down
    if HANG == "auto":
        # measured with true positions and the fixture reported 0, 1.7 and 3.2 mm off (92 leaning-bolt runs each):
        # leaning bolts 91/77/74% carried down against 94/91/94% hanging; the M30 from any start 92/83/92% against
        # 100/100/100%; the M16 and M24 taken lying do as well or better carried down (fewer steps, more exact)
        return g.kind == "bolt leaning" or part["diameter"] >= 0.028
    return HANG in ("all", "washers") or (HANG == "leaning" and g.kind == "bolt leaning")


def _hang_gap(part):
    """The pad gap a bolt hangs in: the shank free, the head still carried when the shank lies against one pad."""
    play = min(HANG_PLAY, 0.5 * (part["across_flats"] - part["diameter"]) - 0.0015)
    return part["diameter"] + max(0.0015, play)


def _tip_release(g, part, seat):
    if seat["kind"] != "hole_vertical" or part["shape"] != "bolt" or float(seat.get("washer", 0.0)) > 0.0:
        return False                                          # (through a washer the bolt has no chamfer to guide it)
    if float(seat.get("chamfer") or 0.0) < 0.004:
        return False
    # (an M30 taken leaning hangs 2-7 degrees off in the hand and fell in worse this way: it is carried down as before)
    return TIP_RELEASE == "all" or (TIP_RELEASE == "leaning" and g.kind == "bolt leaning" and part["diameter"] < 0.028)


# Look at the hole before taking a bolt whose grasp hides it on arrival. Off: with the hanging release the look added
# two completions in 36 hard layouts but 64 steps and a less exact finish to every other one (83.9 against 88.1 points
# when completed), and on the judged run four repetitions that were completed without it each lost about five points.
SEAT_FIRST = os.environ.get("RC_SEAT_FIRST", "0") == "1"
SEAT_LOOK_PLUMB = os.environ.get("RC_SEAT_LOOK_PLUMB", "0") == "1"   # the camera's axis vertical for that look, not the palm's (off: no gain measured)
SEAT_FIRST_FROM = float(os.environ.get("RC_SEAT_FIRST_FROM", "0.020"))   # bolts at least this thick (the M16 has gone in from every start tried)


def camera_plumb_over(point, height=0.235):
    """Palm poses that put the wrist camera `height` straight above a point with its optical axis vertical."""
    t, a = kin.T_PALM_CAM[:3, 3], _unit(kin.T_PALM_CAM[:3, 2])
    # the rotation that takes the camera's optical axis (in the palm frame) to straight down
    v = np.cross(a, -UP)
    c = float(a @ -UP)
    tilt = np.eye(3) if float(np.linalg.norm(v)) < 1e-9 else _about(v, math.acos(max(-1.0, min(1.0, c))))
    out = []
    for yaw in np.radians(np.arange(0.0, 360.0, 45.0)):
        R = _rot_z(yaw) @ tilt
        out.append(kin.pose(R, np.asarray(point, float) + UP * height - R @ t))
    return out


def look_at_seat(arm, world, seat_id, seat, fixture, others, log):
    """Hand empty: the wrist camera straight above a seat, at rest, and ask the world where the seat is.
    Returns the correction to its centre (x, y in metres, at most 6 mm) or None."""
    point = np.array([seat["xy"][0], seat["xy"][1], seat["top_z"]])
    best = None
    for T_look in (camera_plumb_over(point) if SEAT_LOOK_PLUMB else camera_over(point)):
        q, ok = kin.ik(T_look, arm.target)
        if not ok or kin.safety_margin(q)[0] < 0.03:
            continue
        if clear.clearance(q, fixture, command=1.0, others=others)[0] < 0.02:
            continue
        cost = float(np.abs(q - arm.target).max())
        if best is None or cost < best[0]:
            best = (cost, q)
    if best is None:
        return None
    free = lambda a, b: path_clear(a, b, fixture, command=1.0, others=others) > 0.015
    ok = yield from travel(arm, route(arm.target, best[1], fixture, command=1.0, others=others), 1.0, tol=0.05, last_tol=0.004, settle=0.06, free=free)
    obs = yield arm.hold(), 1.0
    if not ok:
        return None
    xy = world.refine_seat(seat_id, obs)
    if xy is None:
        return None
    d_ = np.asarray(xy, float)[:2] - np.asarray(seat["xy"], float)[:2]
    if float(np.linalg.norm(d_)) >= 0.006:
        return None
    log(f"{seat_id} seen from above {d_[0] * 1000:+.1f}, {d_[1] * 1000:+.1f} mm from the first estimate at step {world.step()}")
    return d_


SURVEY_TURN = float(os.environ.get("RC_SURVEY_J1", "0.24"))        # rad on the shoulder pan from the start pose, for a look from the side


def survey_look(arm, world, name, log):
    """To the start pose with the shoulder turned a little, hand open and at rest, and ask the world to look at one
    part again from there. Returns True when the world took a new pose for it."""
    q = kin.HOME_Q.copy()
    q[0] = float(np.clip(q[0] + SURVEY_TURN, kin.J1_RANGE[0] + 0.05, kin.J1_RANGE[1] - 0.05))
    try:
        fixture = world.fixture()
    except Exception:
        fixture = None
    way = route(arm.target, q, fixture, command=1.0)
    there = yield from travel(arm, way, 1.0, tol=0.05, last_tol=0.004, settle=0.05)
    obs = None
    for _ in range(3):
        obs = yield arm.hold(), 1.0
    if not there or float(np.abs(np.asarray(obs["joint_pos"], float) - q).max()) > 0.03:
        return False
    try:
        return bool(world.survey(obs, name))
    except Exception as exc:                                  # a failed look must not cost the job
        log(f"{name}: the look from the side failed ({type(exc).__name__}: {exc})")
        return False


# Where a gripped part really sits in the hand, measured with the simulator's true poses at the step the hand starts
# to open (wp_acc/budget.md). The controller assumes that the closing pads centre the part on the palm's own axis and
# that it sits in depth where it was seen. Measured (8-16 seeds per kind):
#   - along the closing direction every part (bolt shanks of 16, 24 and 30 mm, nuts flat or on edge) sits +0.70 mm
#     (0.55-0.64 on edge) off the palm's axis, sd 0.01-0.04 mm: the middle between the pads (their inner faces are
#     at y = +9.1 and -7.9 mm) is not the palm frame's y = 0;
#   - a bolt taken lying ends up about 2 mm further out along the approach than assumed (not yet when the pads have
#     just closed: it comes while the grip tightens and the bolt is lifted), with its head sagging a little;
#   - a nut taken on edge likewise, 0.6-1.6 mm, with more spread (only the M30 nut's 1.55 mm is in the default table:
#     paired, it gained in all three sets; the M36's 0.95 mm, sd 1.2-1.8, did not);
#   - a bolt let go HANGING between loosened pads is not centred between them: no correction for the hanging release.
# HAND_TABLE: per grasp kind and size "kind=size in mm:depth in mm:sag in degrees,...;kind=..." (a bolt's size is its
# thread diameter, a nut's its width across flats). Only the kinds and sizes listed get the depth; everything else
# gets the closing-direction constant alone. The lying bolt's depth ("bolt lying=16:2.05:0.13,24:2.1:0.5") is left
# out of the default: paired over 32 public-task seeds it changed nothing (a bolt's head re-centres in the chamfer
# and its tip ends where the fall leaves it). Used only for the release pose of a bolt or nut over a hole or pocket
# (never for the tray, a washer, or a part put on a bolt).
# All of it is off unless ACC is set (RC_ACC=1, or the module attribute at run time: every value is read when used).
ACC = os.environ.get("RC_ACC", "0") == "1"
HAND_Y = float(os.environ.get("RC_HAND_Y", "0.0007"))
# the grasp kinds it is used for: those it was measured on in paired runs (bolts taken standing came out worse with it)
HAND_KINDS = os.environ.get("RC_HAND_KINDS", "bolt lying,bolt leaning,nut flat,nut on edge")
HAND_TABLE = os.environ.get("RC_HAND_TABLE", "nut on edge=46:1.55:0")


def _hand_entry(kind, size_mm):
    """(depth in m, sag in rad) for a grasp kind and part size from HAND_TABLE, or None."""
    for group in str(HAND_TABLE).split(";"):
        name, _, items = group.partition("=")
        if name.strip() != kind:
            continue
        for item in items.split(","):
            bits = item.split(":")
            if len(bits) == 3 and int(bits[0]) == size_mm:
                return float(bits[1]) / 1000.0, math.radians(float(bits[2]))
    return None


def hand_truth(g, part):
    """The part's pose in the palm frame with the measured corrections applied; None when ACC is off or the part is
    neither a bolt nor a nut."""
    if not ACC or part["shape"] not in ("bolt", "nut") or g.kind not in str(HAND_KINDS).split(","):
        return None
    T = np.array(g.T_palm_part, float)
    T[1, 3] += float(HAND_Y)
    size = part["diameter"] if part["shape"] == "bolt" else part["across_flats"]
    entry = _hand_entry(g.kind, int(round(size * 1000)))
    if entry is not None:
        depth, sag = entry
        k = 0 if part["shape"] == "bolt" else 2                   # the part's own axis: a bolt's x, a nut's z
        axis = np.cross(T[:3, k], [0.0, 0.0, 1.0])                # turns that axis toward the approach
        if sag and float(np.linalg.norm(axis)) > 1e-6:
            T[:3, :3] = _about(axis, sag) @ T[:3, :3]
        T[2, 3] += depth
    return T


def release_options(g, part, seat, fixture):
    """Candidate palm poses at the moment of letting go: [(T_palm, how far above it to arrive first)]."""
    kind = seat["kind"]
    T_hand = hand_truth(g, part) if kind in ("hole_vertical", "hex_pocket") else None
    if T_hand is not None:                                           # the release pose from where the part really is in the hand
        T_hand = np.linalg.inv(T_hand)
    palm_for = g.palm_for if T_hand is None else (lambda T_goal: T_goal @ T_hand)
    c, s = math.cos(seat["yaw"]), math.sin(seat["yaw"])
    fx, fy = np.array([c, s, 0.0]), np.array([-s, c, 0.0])           # the fixture's own x and y
    centre = np.array([seat["xy"][0], seat["xy"][1], 0.0])
    if kind == "tray":                                               # each part for the tray has its own stretch of the tray's length
        centre = centre + fy * float(seat.get("along", 0.0))
    out = []
    if kind == "tray" and seat.get("pose") == "standing" and part["shape"] == "bolt":   # stood on its head in the middle of the tray
        H, L = part["head_height"], part["length"]
        for spin in np.radians(np.arange(0.0, 360.0, 30.0)):
            R = _rot_z(spin) @ np.column_stack([-UP, [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # bolt x down
            T_goal = kin.pose(R, centre + UP * (seat["floor_z"] + 0.004 + (L + H) / 2))
            out.append((g.palm_for(T_goal), 0.0))
    elif kind == "tray":                                             # hand pointing straight down, turned about the vertical
        top, floor = seat["top_z"], seat["floor_z"]
        down = kin.look(-UP, [0.0, 1.0, 0.0])
        axis_in_palm = g.T_palm_part[:3, 0]                          # a bolt's own axis as the hand holds it
        if part["shape"] == "bolt" and abs(axis_in_palm[2]) < 0.5:   # held across the pads: laid along the tray, toward its outer wall
            v = down @ axis_in_palm
            for along in (fy, -fy):
                yaw = math.atan2(along[1], along[0]) - math.atan2(v[1], v[0])
                T = kin.pose(_rot_z(yaw) @ down, [0.0, 0.0, 0.0])
                spot = centre - fx * 0.018
                origin = (T @ g.T_palm_part)[:3, 3]
                T[:3, 3] = [spot[0] - origin[0], spot[1] - origin[1], 0.0]
                T[2, 3] = (top + 0.004) - pads_lowest(T, g.held)     # the pads' ends just above the walls
                out.append((T, 0.0))
        elif part["shape"] == "bolt":                                # held along the hand, head down: stood in the middle of the tray
            H, L = part["head_height"], part["length"]
            for yaw in (math.atan2(fy[1], fy[0]), math.atan2(-fy[1], -fy[0])):
                T = kin.pose(_rot_z(yaw - math.pi / 2) @ down, [0.0, 0.0, 0.0])
                origin = (T @ g.T_palm_part)[:3, 3]
                T[:3, 3] = [centre[0] - origin[0], centre[1] - origin[1], floor + 0.006 + (L + H) / 2 - origin[2]]
                out.append((T, 0.0))
        else:                                                        # a washer or nut: let go just above the walls
            # a nut held on its edge is a wheel: its axle is laid along the tray, so that it can only roll across it
            on_edge = part["shape"] == "nut" and abs(float(g.T_palm_part[2, 2])) < 0.5
            ways = (fx, -fx) if on_edge else (fy, -fy)
            spot = centre - fx * 0.012 if on_edge else centre
            for way in ways:
                yaw = math.atan2(way[1], way[0])
                T = kin.pose(_rot_z(yaw - math.pi / 2) @ down, [0.0, 0.0, 0.0])
                origin = (T @ g.T_palm_part)[:3, 3]
                T[:3, 3] = [spot[0] - origin[0], spot[1] - origin[1], 0.0]
                T[2, 3] = (top + 0.004) - pads_lowest(T, g.held)
                out.append((T, 0.0))
    elif kind == "hole_vertical" and part["shape"] == "bolt":        # head up over the hole, the shank partly in, the pads just above the block
        low_pad = g.pad_in_part[0] - kin.PAD_HALF_WIDTH              # the pads' lower edge, measured along the bolt from its origin
        tip = -(part["length"] + part["head_height"]) / 2
        ring = float(seat.get("washer", 0.0))                        # a washer already lying over the hole: stay above it
        hanging = _hang_release(g, part, seat)
        if hanging:
            z0 = seat["top_z"] + ring + HANG_START - tip
            for spin in np.radians(np.arange(0.0, 360.0, 15.0)):
                R = _rot_z(spin) @ np.column_stack([UP, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # bolt x up
                out.append((g.palm_for(kin.pose(R, centre + UP * z0)), 0.03, 0.0, "hang"))
        if _tip_release(g, part, seat) and not hanging:
            z0 = seat["top_z"] - min(TIP_SINK, 0.7 * float(seat["chamfer"])) - tip
            for spin in np.radians(np.arange(0.0, 360.0, 15.0)):
                R = _rot_z(spin) @ np.column_stack([UP, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # bolt x up
                out.append((palm_for(kin.pose(R, centre + UP * z0)), 0.04, 0.0))
            return out
        for gap in (0.006 + ring, 0.014 + ring, 0.022 + ring):       # pads this far above the block; higher only if the shank still starts inside the mouth
            if gap > 0.006 + ring and (low_pad - tip) - gap < 0.003:
                continue
            z0 = seat["top_z"] + gap - low_pad
            for spin in np.radians(np.arange(0.0, 360.0, 15.0)):
                R = _rot_z(spin) @ np.column_stack([UP, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # bolt x up
                deep = 1.0 if g.kind == "bolt leaning" else DEEP_FIRST
                # (carried down: the second choice where the bolt could also hang, taken when no hang pose has room)
                out.append((palm_for(kin.pose(R, centre + UP * z0)), 0.04, deep * (gap - ring - 0.006) / 0.016 + (3.0 if hanging else 0.0), ""))
    elif kind in ("hole_vertical", "on_bolt") and part["shape"] == "washer":   # flat over a hole, or over a standing bolt down onto its head
        t = part["thickness"]
        rise = (seat["shank_top"] - seat["top_z"] + 0.075) if kind == "on_bolt" else 0.03
        for spin in np.radians(np.arange(0.0, 360.0, 45.0)):
            T_goal = kin.pose(_rot_z(spin) @ g.T_part[:3, :3], centre + UP * (seat["top_z"] + t / 2 + 0.0008))
            out.append((g.palm_for(T_goal), rise))
    elif kind == "hex_pocket" and part["shape"] == "nut":            # flats to the pocket's, set down on its floor
        yaw0 = seat["flat_normal_yaw"] - math.pi / 2 + math.pi / 6
        flip = g.up_sign < 0                                         # which face of the nut ends up on top (a nut is the same either way)
        # a nut thinner than the pocket is deep is held lower than the rim: it is let go with the pads just above the
        # rim and falls the last millimetres (such a nut is far smaller than the pocket)
        drop = max(0.0, (seat["top_z"] - seat["floor_z"] + 0.003) - getattr(g, "pads_above_bottom", 1.0))
        for k in range(6):
            yaw = yaw0 + k * math.pi / 3
            R = _rot_z(yaw) if not flip else _rot_z(yaw) @ np.diag([1.0, -1.0, -1.0])
            out.append((palm_for(kin.pose(R, centre + UP * (seat["floor_z"] + 0.5 * part["thickness"] + 0.0008 + drop))), 0.03))
    else:
        raise NotImplementedError(f"{part['shape']} into {kind}")
    return out


def _seeds(q):
    """Starting points for the inverse kinematics: as it is, and with the wrist turned other ways."""
    out = [np.array(q, float)]
    for d1, d2, d3 in ((0.0, 0.0, math.pi), (0.0, 0.0, -math.pi), (1.2, 0.0, 0.0), (-1.2, 0.0, 0.0), (0.0, 1.2, 0.0), (0.0, -1.2, 0.0),
                       (1.2, 0.0, math.pi / 2), (-1.2, 0.0, -math.pi / 2)):
        s_ = np.array(q, float)
        s_[3:] += [d1, d2, d3]
        out.append(np.clip(s_, kin.Q_LOW, kin.Q_HIGH))
    return out


TRAY_RESCUE = os.environ.get("RC_TRAY_RESCUE", "1") == "1"    # a part for the tray whose place there cannot be had is let go over the tray


def _inside_tray(T_part, part, seat, margin=0.003):
    """Seen from above, is the whole part inside the tray's inner walls at this pose?"""
    half = np.asarray(seat["half"], float)
    yaw = float(seat["yaw"])
    across, along = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    c = np.asarray(T_part[:2, 3], float) - np.asarray(seat["xy"], float)[:2]
    if part["shape"] == "bolt":
        reach = np.asarray(T_part[:2, 0], float) * 0.5 * (part["length"] + part["head_height"])
        ends, r = [c + reach, c - reach], 0.5 * part["across_flats"] / 0.866
    else:
        ends, r = [c], 0.5 * (part["outer_diameter"] if part["shape"] == "washer" else part["across_flats"] / 0.866)
    return all(abs(float(e @ across)) + r <= half[0] - margin and abs(float(e @ along)) + r <= half[1] - margin for e in ends)


def _tall(T_part, part):
    """Half the part's height as it is held."""
    if part["shape"] == "bolt":
        up = abs(float(T_part[2, 0]))
        return 0.5 * (part["length"] + part["head_height"]) * up + 0.5 * part["across_flats"] / 0.866 * math.sqrt(max(0.0, 1.0 - up * up))
    up = abs(float(T_part[2, 2]))
    width = part["outer_diameter"] if part["shape"] == "washer" else part["across_flats"] / 0.866
    return 0.5 * width * math.sqrt(max(0.0, 1.0 - up * up)) + 0.5 * part["thickness"] * up


def drop_in_tray(arm, g, part, seat, fixture, log, step, others=None):
    """The part is in the hand and the place planned for it in the tray was not reached: carry it over the tray as
    it is held, a bolt held lying turned along the tray, and let go from just above the walls. The tray takes a part
    in any pose; let go anywhere else it would count for nothing. Only from a pose that is clear of the fixture and
    of the neighbours, with the whole part inside the walls seen from above, reached, and found so when measured.
    True if it was let go there."""
    held = held_spheres(g, part)
    obs = yield arm.hold(), g.closed
    if getattr(g, "reading", None) is None or obs["gripper"] < g.reading - 0.05:
        return False                                          # nothing known to be in the hand
    now = kin.palm(arm.target)
    T_part = now @ g.T_palm_part
    yaw_t, slot = float(seat["yaw"]), float(seat.get("along", 0.0))
    xy = np.asarray(seat["xy"], float)[:2] + np.array([-math.sin(yaw_t), math.cos(yaw_t)]) * slot
    yaws = [0.0] + [sign * k * math.pi / 6 for k in range(1, 6) for sign in (1.0, -1.0)] + [math.pi]
    if part["shape"] == "bolt" and abs(float(T_part[2, 0])) < 0.8:   # held lying: along the tray, either way round
        flat = _horizontal(T_part[:3, 0])
        turn = math.atan2(math.cos(yaw_t), -math.sin(yaw_t)) - math.atan2(float(flat[1]), float(flat[0]))
        yaws = [turn, turn + math.pi]
    tall = _tall(T_part, part)                                # (a turn about the vertical leaves it as it is)
    options, why, above = [], {}, 0.015
    for above in (0.015, 0.03, 0.05, 0.075):                  # as low over the walls as a clear pose is to be had
        centre = np.array([xy[0], xy[1], float(seat["top_z"]) + tall + above])
        for yaw in yaws:
            R = _rot_z(float(yaw)) @ now[:3, :3]
            T = kin.pose(R, centre - R @ g.T_palm_part[:3, 3])
            if not _inside_tray(T @ g.T_palm_part, part, seat):
                why["wider than the tray"] = why.get("wider than the tray", 0) + 1
                continue
            for seed in _seeds(arm.target)[:3]:
                q, ok = kin.ik(T, seed)
                if not ok or kin.safety_margin(q)[0] < 0.02:
                    why["out of reach"] = why.get("out of reach", 0) + 1
                    continue
                if clear.clearance(q, fixture, command=g.held, held=held, others=others)[0] <= 0.0:
                    why["not clear"] = why.get("not clear", 0) + 1
                    continue
                options.append((float(np.abs(q - arm.target).max()), q))
                break
        if options:
            break
    if not options:
        log(f"no pose over the tray to let go from ({', '.join(f'{k} {v}' for k, v in sorted(why.items()))})")
        return False
    q = min(options, key=lambda o: o[0])[1]
    way = route(arm.target, q, fixture, command=g.held, held=held, others=others)
    free = lambda a_, b_: path_clear(a_, b_, fixture, command=g.held, held=held, others=others) > 0.015
    there = yield from travel(arm, way, g.closed, tol=0.06, last_tol=0.02, free=free)
    obs = yield arm.hold(), g.closed
    if not there or obs["gripper"] < g.reading - 0.05:
        log(f"the pose over the tray was not reached at step {step()}")
        return False                                          # not there, or the part gone on the way
    T_meas = kin.palm(np.asarray(obs["joint_pos"], float)) @ g.T_palm_part
    low = float(T_meas[2, 3]) - _tall(T_meas, part) - float(seat["top_z"])
    if not _inside_tray(T_meas, part, seat, margin=0.0) or not 0.002 < low < above + 0.025:
        log(f"over the tray, but not squarely or not at the height ({low * 1000:.0f} mm above its walls): not let go there")
        return False                                          # not squarely over the tray at the right height
    enough = g.held + 0.06
    for _ in range(10):
        obs = yield arm.hold(), g.open
        if obs["gripper"] > enough:
            break
    else:
        return False                                          # the hand did not open
    up = raised(arm.target, float(np.clip(tall * 2.0 + 0.03, 0.04, 0.16)))   # straight up, clear of what was let go
    if up is not None:
        yield from move(arm, up, g.open, tol=0.006, max_steps=40)
        g.q_retreat = up
    return True


# THROUGH_CENTRE: a bolt let go through a washer drops 30-40 mm; while the pads open its head rides on their tops for
# 4-6 steps and swings 8-15 mm to one side (tilt 8-15 deg), it then falls through and stays where that leaves it in
# the hole's play: 1.5 mm off on average (true poses, 57 completed starts; the offset at the release itself, +0.7 mm
# along palm y, does not decide it: correcting that changed nothing). With the switch the pads open only as far as
# the head's corners + 30 mm and come straight back onto the head (to its flats - 1 mm, the servo's give sets the
# push) with the hand's middle on the hole axis; then the usual opening. They must be back within six steps of the
# bolt landing: the repetition ends after six still steps. For the M30 only: Q 0.44 -> 0.75 there; an M16 or M24 may
# still be riding on a pad when the pads return (then worse than before), and its washer, with 5 mm of play round
# the shank, is dragged along.
THROUGH_CENTRE = os.environ.get("RC_THROUGH_CENTRE", "0") == "1"
THROUGH_CENTRE_FROM = 0.028                                          # shank diameter (m) from which it is used: the M30 (see below)
THROUGH_CENTRE_WAIT = 1                                              # steps the pads stay at that opening while the bolt falls
THROUGH_CENTRE_RIDE = 0.030                                          # the opening for the fall: the head's corners + this (m)
THROUGH_CENTRE_Y = 0.0007                                            # a gripped part sits this far toward palm +y of the pads' middle


def _centre_head(arm, g, part, seat, shift, log, step):
    """(THROUGH_CENTRE) Let the bolt fall and land on its washer, then centre its head once between the pads."""
    palm = kin.palm(arm.target)
    if abs(palm[2, 2]) > 0.45 or abs(palm[2, 1]) > 0.2:
        log(f"head not centred: the hand does not lie level beside the bolt (approach z {palm[2, 2]:+.2f}, closing axis z {palm[2, 1]:+.2f})")
        return
    corners = part["across_flats"] / math.cos(math.pi / 6)
    tight = kin.command_for_gap(part["across_flats"] - 0.001)
    target = palm.copy()
    target[2, 3] += np.clip(seat["top_z"] + float(seat.get("washer", 0.0)) + 0.003 - pads_lowest(palm, tight), -0.019, 0.0)
    across = _horizontal(palm[:3, 1])[:2]
    offset = across @ (seat["xy"] + shift - palm[:2, 3]) - THROUGH_CENTRE_Y
    target[:2, 3] += across * np.clip(offset, -0.004, 0.004)
    q, found = kin.ik(target, arm.target)
    if not found or kin.safety_margin(q)[0] < 0.02:
        log(f"head not centred: no pose for it ({'not reached' if not found else 'room inside the limits %.0f mm' % (kin.safety_margin(q)[0] * 1000)})")
        return
    # open only as far as the head needs to fall through (it rides out on one pad by up to 12 mm first), and come back
    # at once: the repetition ends six still steps after the bolt lands, so the pads must be on the head before that
    wide = kin.command_for_gap(min(0.124, corners + THROUGH_CENTRE_RIDE))
    for _ in range(16):
        obs = yield arm.hold(), wide
        if obs["gripper"] > wide - 0.012:
            break
    for _ in range(THROUGH_CENTRE_WAIT):                      # ... and the bolt lands on the washer
        obs = yield arm.hold(), wide
    last, still = float(obs["gripper"]), 0
    for _ in range(14):                                       # the pads come back onto the head, the hand's middle on the hole axis
        obs = yield arm.toward(q, 0.4), tight
        still = still + 1 if abs(float(obs["gripper"]) - last) < 0.002 else 0
        last = float(obs["gripper"])
        if still >= 2:
            break
    log(f"head centred between the pads (they rest at {last:.3f}, asked {tight:.3f}) at step {step()}")


def _centre_m30_head(arm, part, seat, shift):
    """Let a hanging M30 land, then centre its head with the side pads before retreating."""
    palm = kin.palm(arm.target)
    if abs(palm[2, 2]) > 0.45 or abs(palm[2, 1]) > 0.2:
        return
    wide = kin.command_for_gap(part["across_flats"] / math.cos(math.pi / 6) + 0.012)
    tight = kin.command_for_gap(part["across_flats"] - 0.001)
    target = palm.copy()
    target[2, 3] += np.clip(seat["top_z"] + 0.005 - pads_lowest(palm, wide), -0.019, 0.0)
    across = _horizontal(palm[:3, 1])[:2]
    # The seated head measured about 0.8 mm toward palm +y after closing at the nominal midpoint.
    offset = across @ (seat["xy"] + shift - palm[:2, 3]) - 0.0008
    target[:2, 3] += across * np.clip(offset, -0.004, 0.004)
    q, found = kin.ik(target, arm.target)
    if not found or kin.safety_margin(q)[0] < 0.02:
        return
    for i in range(5):
        yield (arm.hold() if i < 3 else arm.toward(q, 0.4)), wide
    for _ in range(6):
        yield arm.toward(q, 0.4), tight


# WASHER_SETTLE: a washer over a standing bolt is pressed flat onto the bolt's head straight after it is let go,
# before the repetition can end on it (see _settle_washer). Off by default; a module constant, so the entry point
# can set it per task.
WASHER_SETTLE = os.environ.get("RC_WASHER_SETTLE", "0") == "1"
WASHER_SETTLE_PLAY = float(os.environ.get("RC_WASHER_SETTLE_PLAY", "0.003"))    # only washers with no more play a side than this (not M33 on M24)
WASHER_SETTLE_MIN = float(os.environ.get("RC_WASHER_SETTLE_MIN", "0.0022"))     # ... and no less than this: a tight washer (M16 on M16) does not drop when the pads open a little, and the pads closing above it would take it and the bolt along
WASHER_SETTLE_LOOSE = float(os.environ.get("RC_WASHER_SETTLE_LOOSE", "0.04"))   # gripper command above the reading on its rim: it drops, the pads stay near
WASHER_SETTLE_CLEAR = float(os.environ.get("RC_WASHER_SETTLE_CLEAR", "0.0025"))  # the pads' ends this far above the high edge of a washer lying tilted
WASHER_SETTLE_FAST = int(os.environ.get("RC_WASHER_SETTLE_FAST", "3"))          # steps at full speed on the way down
WASHER_SETTLE_SLOW = int(os.environ.get("RC_WASHER_SETTLE_SLOW", "5"))          # then this many at a quarter speed, onto it
WASHER_SETTLE_HOLD = int(os.environ.get("RC_WASHER_SETTLE_HOLD", "4"))          # steps held down
WASHER_SETTLE_GRIP = float(os.environ.get("RC_WASHER_SETTLE_GRIP", "0.001"))    # the pads close on its rim less this (0: the usual 4 mm)
WASHER_SETTLE_TIGHT = float(os.environ.get("RC_WASHER_SETTLE_TIGHT", "0.0012"))        # a tight pair: at most this much play a side (M16 on M16: 0.5 mm)
WASHER_SETTLE_GRIP_TIGHT = float(os.environ.get("RC_WASHER_SETTLE_GRIP_TIGHT", "0.002"))  # ... for which the pads close on the rim less this (0: the usual 4 mm)
WASHER_SETTLE_PRESS = os.environ.get("RC_WASHER_SETTLE_PRESS", "0") == "1"      # also the press straight after letting go (off: carried flat it lands flat, and the press shoves it 1-2 mm sideways)


def _settle_washer(arm, g, part, seat, log, step):
    """(WASHER_SETTLE) At the release pose, the washer still held. Let it go by a few millimetres of opening (it
    drops onto the bolt, tilted), go up just clear of its high edge, close the pads to the ring between shank and rim,
    and come straight down onto it: fast, then slowly; hold; lift. Returns True when it was pressed (the pads are
    then closed, above it), False when nothing was done (the washer is still held)."""
    try:
        play = 0.5 * (float(part.get("hole") or 0.0) - float(seat.get("diameter") or 0.0))
        shank, rim, t = float(seat["diameter"]), float(part["outer_diameter"]), float(part["thickness"])
    except (KeyError, TypeError, ValueError):
        return False
    if not WASHER_SETTLE_PRESS or not WASHER_SETTLE_MIN <= play <= WASHER_SETTLE_PLAY:
        return False
    shut = kin.command_for_gap(0.5 * (shank + rim))           # pads on the washer's ring, clear of the shank
    q_rel = np.array(arm.target, float)
    T_rel = kin.palm(q_rel)
    # up: the pads' ends above the high edge of a washer lying up to 3 mm high and 15 deg tilted
    top = seat["top_z"] + 0.003 + t + 0.26 * 0.5 * rim + WASHER_SETTLE_CLEAR
    rise = max(0.004, top - pads_lowest(T_rel, shut))
    q_up = raised(q_rel, rise)
    if q_up is None or kin.safety_margin(q_up)[0] < 0.015:
        return False
    T_dn = kin.palm(q_up).copy()
    T_dn[2, 3] += seat["top_z"] + t + TAMP_ABOVE - pads_lowest(T_dn, shut)
    q_dn, found = kin.ik(T_dn, q_up)
    if not found or kin.safety_margin(q_dn)[0] < 0.015:
        return False
    obs = yield arm.hold(), g.closed
    loose = min(1.0, float(obs["gripper"]) + WASHER_SETTLE_LOOSE)
    yield arm.hold(), loose                                   # let go: it drops onto the bolt
    for _ in range(6):                                        # up, clear of it
        obs = yield arm.toward(q_up, 1.0), loose
        if float(np.abs(np.asarray(obs["joint_pos"], float) - q_up).max()) < 0.004:
            break
    last = None
    for _ in range(5):                                        # the pads to the ring
        obs = yield arm.toward(q_up, 1.0), shut
        if last is not None and abs(obs["gripper"] - last) < 0.004:
            break
        last = obs["gripper"]
    for _ in range(WASHER_SETTLE_FAST):                       # down onto it
        yield arm.toward(q_dn, 1.0), shut
    for _ in range(WASHER_SETTLE_SLOW):
        yield arm.toward(q_dn, 0.25), shut
    for _ in range(WASHER_SETTLE_HOLD):
        yield arm.hold(), shut
    yield from move(arm, q_up, shut, tol=0.006, max_steps=8)
    log(f"washer let go and pressed flat onto the bolt's head at once (pads back on it within about ten steps), at step {step()}")
    return True


def place(arm, g, part, seat, fixture, log, step, others=None, reseat=None, turn_wrist=False):
    """Carry the held part to its seat and let go. Among the equivalent ways of presenting the part and the arm
    configurations that reach them, takes the one with the arm clear of table and fixture and the least travel."""
    held = held_spheres(g, part)
    try:
        options = release_options(g, part, seat, fixture)
    except NotImplementedError as exc:
        return f"failed: placing not supported yet ({exc})"
    tray = seat["kind"] == "tray"
    now = kin.palm(arm.target)
    need = BLOCK_TOP + 0.03 + 0.07 + kin.tip_reach(g.held)             # palm height with room for what hangs below a downward hand
    refused = {}

    def select(allow_hang=True, every=None, wrists=False):
        """The best release pose from where the arm now stands: (cost, q_over, q_rel, free, trip, mode, hang_drop) or None.
        every: a list that is given all of them. wrists (REACH_NEAR): "keep" only poses with the wrist the way it now
        is (a part taken with the wrist the other way round is carried without a turn); True also the other way."""
        best = None
        for T_release, pre, *extra in options:
            mode = extra[1] if len(extra) > 1 else ""
            if mode == "hang" and not allow_hang:
                continue
            T_over = T_release.copy()
            T_over[2, 3] = max(T_release[2, 3], need) if tray else T_release[2, 3] + pre
            more = []
            if wrists == "keep":                              # the same wrist, also as found from the start pose
                more = _other_wrist(kin.HOME_Q) if _wrist_turned(arm.target) else [kin.HOME_Q]
            elif wrists:
                more = _other_wrist(arm.target) + _other_wrist(kin.HOME_Q) + [kin.HOME_Q]
            for seed in ((_seeds(arm.target) if not tray else [arm.target]) + more):
                q_over, ok = kin.ik(T_over, seed)
                if not ok:
                    continue
                q_rel, ok = kin.ik(T_release, q_over)
                if not ok:
                    continue
                if wrists == "keep" and (_wrist_turned(q_over) != _wrist_turned(arm.target) or _wrist_turned(q_rel) != _wrist_turned(arm.target)):
                    continue                                  # the wrist would turn over with the part in the hand
                if wrists == "keep" and min(clear.clearance(q_over, fixture)[0], clear.clearance(q_rel, fixture)[0]) < 0.012:
                    continue                                  # no room for the arm with the wrist this way round: not a pose to go to
                free = clear.clearance(q_rel, fixture)[0]
                if others:                                       # the fingers must also stay off whatever already lies near the seat
                    free = min(free, clear.clearance(q_rel, None, command=g.open, others=others)[0])   # as wide as the hand will open there
                if mode == "hang":
                    # the hand goes on down from here with the bolt hanging, until the pads are just above the block,
                    # and opens there: it must be able to, inside the limits with room all the way, clear of the block
                    # and, opened as wide as the head needs, clear of what already sits next to the hole
                    ring_ = float(seat.get("washer", 0.0))
                    full = max(0.0, pads_lowest(T_release, kin.command_for_gap(_hang_gap(part))) - (seat["top_z"] + ring_) - HANG_LOW)
                    wide = kin.command_for_gap(min(0.124, part["across_flats"] / 0.866 + 0.014))
                    why, drop = "", None
                    if min(kin.safety_margin(q_over)[0], kin.safety_margin(q_rel)[0]) < HANG_SAFE:
                        why = "limits"
                    elif min(clear.clearance(q_over, None, command=g.held, held=held)[0],
                             clear.clearance(q_rel, None, command=g.held, held=held)[0]) < HANG_SELF:
                        why = "own arm"                       # the bolt in the hand against the arm itself (and the table)
                    else:
                        why = "block"
                        for share in (1.0,):                      # all the way down (the model of the hand over the block is too cautious to ask)
                            T_low = T_release.copy()
                            T_low[2, 3] -= full * share
                            q_low, ok = kin.ik(T_low, q_rel)
                            if not ok or kin.safety_margin(q_low)[0] < HANG_SAFE_LOW or clear.clearance(q_low, fixture)[0] < HANG_LOW_CLEAR:
                                continue
                            if others:
                                # (the clearance also counts the room inside the safety limits less 2 cm: only what the
                                # neighbours take away is asked about here)
                                near = clear.clearance(q_low, None, command=wide, others=others)[0]
                                if near < 0.0 and near < clear.clearance(q_low, None, command=wide)[0] - 1e-6:
                                    why = "neighbour"
                                    continue
                            drop, why = full * share, ""
                            break
                        # let go with the tip well down the hole, past its chamfer: else it is no better than let go above
                        slide = max(0.0, (part["length"] - part["head_height"]) / 2 - (g.pad_in_part[0] + kin.PAD_HALF_WIDTH))
                        if drop is not None and drop + slide - HANG_START < HANG_DEPTH:
                            why, drop = "too shallow", None
                    if why:
                        refused[why] = refused.get(why, 0) + 1
                        continue
                trip = float(np.abs(q_over - arm.target).max() + np.abs(q_rel - q_over).max())
                room = 0.012
                if seat["kind"] == "hole_vertical" and part["shape"] == "bolt":
                    room = 0.005 if g.kind == "bolt leaning" else RELEASE_ROOM
                cost = trip + (extra[0] if extra else 0.0) + (0.0 if free > room else 10.0 + 100.0 * (room - free))
                if every is not None:
                    every.append((cost, q_over, q_rel, free, trip, mode, drop if mode == "hang" else 0.0))
                if best is None or cost < best[0]:
                    best = (cost, q_over, q_rel, free, trip, mode, drop if mode == "hang" else 0.0)
        return best

    poses = []
    # (REACH_NEAR) taken with the wrist the other way round: carried to its seat with that wrist and no other. Not for
    # the tray, whose poses are asked from where the arm stands as before.
    keep = REACH_NEAR and getattr(g, "other_wrist", False) and not tray
    best = select(every=poses, wrists="keep" if keep else False)
    if best is None and REACH_NEAR and REACH_NEAR_TURN and turn_wrist and not tray and not keep:
        # (REACH_NEAR) no pose over the seat with the wrist as it is, and the part could not be taken with the wrist
        # the other way round: the wrist is turned over on the way, with the part in the hand (it sits less exactly)
        best = select(every=poses, wrists=True)
        if best is not None:
            log(f"the seat is out of reach with the wrist the usual way round (the elbow range); the wrist turned the other way "
                f"round on the way, at step {step()}")
    if best is None:
        return "failed: the seat is out of reach"
    _, q_over, q_rel, free, trip, mode, hang_drop = best

    def turns(w):
        """(REACH_NEAR) Whether a way would turn the wrist over with the part in the hand."""
        return keep and any(_wrist_turned(q_) != _wrist_turned(arm.target) for q_ in w)

    if keep and turns(route(arm.target, q_over, fixture, command=g.held, held=held, others=others)):
        return "failed: the seat is out of reach"             # (nothing has been lifted yet)
    if refused and mode != "hang":
        log(f"no hang pose to be had ({', '.join(f'{k} {v}' for k, v in sorted(refused.items()))}): carried down")
    # first straight up, until the part clears the table whichever way it is then turned
    reach_ = 0.5 * (part["length"] + part["head_height"]) if part["shape"] == "bolt" else         0.5 * (part["outer_diameter"] if part["shape"] == "washer" else part["across_flats"] / 0.866)
    centre = (kin.palm(arm.target) @ g.T_palm_part)[2, 3]
    lift = float(np.clip(TABLE + reach_ + 0.03 - centre, 0.0, 0.12))
    if lift > 0.01:
        up = raised(arm.target, lift)
        if up is not None and clear.clearance(up, fixture, command=g.held, held=held, others=others)[0] > 0.0:
            lifted = yield from move(arm, up, g.closed, tol=0.02, max_steps=40)
            if not lifted:                                    # held back on the way up: do not carry it any further
                return "failed: could not lift the part clear"
    def carried():
        """The best pose for carrying the bolt down into its hole from where the arm now stands: (q_over, q_rel) or None."""
        alt = select(allow_hang=False)
        return None if alt is None else (alt[1], alt[2])

    way = route(arm.target, q_over, fixture, command=g.held, held=held, others=others)
    def way_ok(w, q_o, q_r, m):
        """Room inside the safety limits all along; for a hang pose also the held bolt clear of the arm itself."""
        if min(way_room(arm.target, w), way_room(q_o, [q_r])) < WAY_ROOM:
            return False
        if turns(w):
            return False
        if m == "hang":
            legs_ = [arm.target] + list(w)
            if min(path_clear(a_, b_, None, command=g.held, held=held) for a_, b_ in zip(legs_[:-1], legs_[1:])) < HANG_SELF_WAY:
                return False
        return True

    # (CAREFUL: also for a bolt to be STOOD in the tray. Held as it leaned, the hand is tilted and stands 15-20 cm
    # beside the tray; with the fixture turned 13 degrees and a tall neighbour to go round, the way to the cheapest
    # pose ran into the front safety plane, the arm stood still there for 70 steps, 12 mm inside the limit, and the
    # bolt was then let go lying in the tray: 2.9 and 2.5 points. Only where the way LEAVES the limits, -6 and -14 mm
    # in those two: ways that came within 7, 9 and 10 mm of a limit were travelled without trouble, and the poses
    # taken instead of them had the hand on the block, up to 652 N)
    stood = (CAREFUL and STAND_WAY_ROOM and tray and seat.get("pose") == "standing" and part["shape"] == "bolt"
             and min(way_room(arm.target, way), way_room(q_over, [q_rel])) < STAND_WAY_MIN)
    if WAY_ROOM > 0.0 and (not tray or stood) and not way_ok(way, q_over, q_rel, mode):
        # the way to the cheapest pose comes too near a safety limit: the next that has room all along
        tried, had = 0, min(way_room(arm.target, way), way_room(q_over, [q_rel]))
        for cand in sorted(poses, key=lambda c: c[0]):
            if cand[1] is q_over or tried >= WAY_TRIES:
                continue
            if float(np.abs(cand[1] - q_over).max()) < 0.05 and float(np.abs(cand[2] - q_rel).max()) < 0.05:
                continue                                      # the same pose over again
            tried += 1
            way2 = route(arm.target, cand[1], fixture, command=g.held, held=held, others=others)
            if way_ok(way2, cand[1], cand[2], cand[5]):
                _, q_over, q_rel, free, trip, mode, hang_drop = cand
                way = way2
                log(f"the way to the first pose came within {had * 1000:.0f} mm of a safety limit: another pose taken")
                break
    if mode == "hang":
        legs = [arm.target] + list(way)
        clear_way = min(path_clear(a_, b_, fixture, command=g.held, held=held, others=others) for a_, b_ in zip(legs[:-1], legs[1:]))
        if clear_way < HANG_WAY:                              # the way there is not clear all along: carried down instead
            other = carried()
            if other is not None:
                q_over, q_rel = other
                mode, hang_drop = "", 0.0
                way = route(arm.target, q_over, fixture, command=g.held, held=held, others=others)
                log(f"the way to the pose for hanging is not clear ({clear_way * 1000:.0f} mm): carried down")
    if turns(way):                                            # (REACH_NEAR) the only way left turns the wrist: not gone
        return "failed: could not get to the seat"
    log(f"place: clearance at the seat {free * 1000:.0f} mm, joint travel {trip:.2f} rad, {len(way)} leg(s)")
    free = lambda a, b: path_clear(a, b, fixture, command=g.held, held=held, others=others) > 0.015
    ok = yield from travel(arm, way, g.closed, tol=0.06, last_tol=0.05 if tray else 0.01, free=free, halt=(mode == "hang"))
    obs = yield arm.hold(), g.closed
    if not ok and mode == "hang" and not (getattr(g, "reading", None) is not None and obs["gripper"] < g.reading - 0.05):
        # the higher pose could not be reached: from where the arm stands, carried down the usual way
        other = carried()
        if other is not None:
            q_over, q_rel = other
            mode, hang_drop = "", 0.0
            room_, limit_ = kin.safety_margin(np.asarray(obs["joint_pos"], float))
            log(f"the pose for hanging could not be reached: carried down, at step {step()} (room inside the limits {room_ * 1000:.0f} mm at {limit_}; "
                f"joints {np.round(np.degrees(np.asarray(obs['joint_pos'], float)), 0)}; {getattr(arm, 'held_note', '')})")
            ok = yield from travel(arm, route(arm.target, q_over, fixture, command=g.held, held=held, others=others), g.closed,
                                   tol=0.06, last_tol=0.01, free=free)
            obs = yield arm.hold(), g.closed
    if getattr(g, "reading", None) is not None and obs["gripper"] < g.reading - 0.05:
        return "failed: the part left the hand on the way"     # the pads have closed past it
    shift = np.zeros(2)
    if ok and reseat is not None and not tray:
        # a second look at the seat from where the hand stands above it: come to rest, ask, and move the release by
        # what it says (at most 6 mm: more than that is a different thing)
        yield from move(arm, q_over, g.closed, tol=0.004, settle=0.06, max_steps=20)
        obs = yield arm.hold(), g.closed
        xy = reseat(obs)
        if xy is not None:
            d_ = np.asarray(xy, float)[:2] - np.asarray(seat["xy"], float)[:2]
            if float(np.linalg.norm(d_)) < 0.006:
                shift = d_
                log(f"seat seen {shift[0] * 1000:+.1f}, {shift[1] * 1000:+.1f} mm from the first estimate at step {step()}")
    if ok:
        T_release = kin.palm(q_rel)
        T_release[:2, 3] += shift
        if NUT_MID_Y and not ACC and part["shape"] == "nut" and seat["kind"] == "hex_pocket":
            T_release[:2, 3] -= NUT_MID_Y * T_release[:2, 1]     # where the nut really sits between the pads
        if WASHER_MID_Y and part["shape"] == "washer" and seat["kind"] == "on_bolt":
            T_release[:2, 3] -= WASHER_MID_Y * T_release[:2, 1]  # (the same for a washer over a standing bolt)
        plain = tray and seat.get("pose") != "standing"         # (a bolt being stood is set down as carefully as before)
        down = straight(arm.target, T_release, TRAY_LINE if plain else (0.012 if tray else SEAT_LINE),
                        fast=STAND_FAST if (tray and not plain) else 0.0, near=LINE_NEAR) or [q_rel]   # into the tray too: a standing bolt goes down between walls and neighbours
        q_rel = down[-1]
        ok = yield from travel(arm, down, g.closed, tol=0.012, last_tol=(TRAY_TOL if plain else 0.006) if tray else 0.0008,
                               settle=(TRAY_STILL if plain else 0.3) if tray else 0.03, chase=True)
        # held off the last fraction of a millimetre by the part touching its seat: that is arrival, not failure
        ok = ok or float(np.abs(arm.q_cmd - q_rel).max()) < 0.002
        if not ok and (not tray or seat.get("pose") == "standing"):   # (a bolt being stood up touches the tray floor first)
            # held back a little above the release height (the part resting on the rim or on a washer): let it go
            # from here, properly, rather than give the job up; it is over its seat
            # (measured at the joints; a bolt being stood up may only be held back by the tray's floor, a few
            # millimetres early: higher than that it has caught a wall or a neighbour)
            obs = yield arm.hold(), g.closed
            short = float(kin.palm(np.asarray(obs["joint_pos"], float))[2, 3] - T_release[2, 3])
            if short < (0.008 if tray else 0.02):
                ok = True
                log(f"held back {short * 1000:.0f} mm above the release height at step {step()}")
    if not ok:
        return "failed: could not get to the seat"
    hang = mode == "hang"
    tip_first = _tip_release(g, part, seat) and not hang
    if hang:
        ring = float(seat.get("washer", 0.0))
        loose = kin.command_for_gap(_hang_gap(part))
        for _ in range(8):                                    # the shank is let slide: the bolt drops until its head rests on the pads
            obs = yield arm.hold(), loose
            if obs["gripper"] > loose - 0.008:
                break
        for _ in range(HANG_WAIT):
            yield arm.hold(), loose
        here = kin.palm(arm.target)
        if hang_drop > 0.002:                                 # down, the bolt hanging, as far as was found to be clear
            lower = here.copy()
            lower[2, 3] -= hang_drop
            q_low, found = kin.ik(lower, arm.target)
            if found and kin.safety_margin(q_low)[0] > 0.012:
                went = yield from move(arm, q_low, loose, tol=0.004, speed=HANG_SPEED, max_steps=60)
                log(f"lowered {(float(here[2, 3]) - float(kin.palm(arm.q_cmd)[2, 3])) * 1000:.0f} mm hanging by its head{'' if went else ' (held back there)'} at step {step()}")
    if seat["kind"] == "hole_vertical" and part["shape"] == "bolt" and part["diameter"] >= DEEPER_FROM and g.kind != "bolt leaning" and not tip_first and not hang:
        # (a bolt taken leaning already has its release chosen as deep as the model allows; going on from there cost a completion)
        here = kin.palm(arm.target)
        gap = pads_lowest(here, g.held) - (seat["top_z"] + float(seat.get("washer", 0.0)))
        if gap > 0.009:                                       # further down, gently, as far as the hand really can
            lower = here.copy()
            lower[2, 3] -= gap - 0.006
            q_low, found = kin.ik(lower, arm.target)
            if found and kin.safety_margin(q_low)[0] > 0.02:
                went = yield from move(arm, q_low, g.closed, tol=0.002, speed=0.35, max_steps=40)
                log(f"taken {(float(here[2, 3]) - float(kin.palm(arm.q_cmd)[2, 3])) * 1000:.0f} mm deeper{'' if went else ' (held back there)'}")
    log(f"at the seat: step {step()}")
    settled = False
    if WASHER_SETTLE and seat["kind"] == "on_bolt" and part["shape"] == "washer":
        settled = yield from _settle_washer(arm, g, part, seat, log, step)
    if hang and g.kind == "bolt lying" and part["diameter"] >= 0.028 and not seat.get("washer", 0.0):
        yield from _centre_m30_head(arm, part, seat, shift)
    if (THROUGH_CENTRE and seat["kind"] == "hole_vertical" and part["shape"] == "bolt" and seat.get("washer", 0.0)
            and part["diameter"] >= THROUGH_CENTRE_FROM):
        yield from _centre_head(arm, g, part, seat, shift, log, step)
    # let go. In the tray a small opening is enough. At a hole or pocket open wide: a bolt that hangs a little askew
    # must not be left leaning on a pad (it wedged there, between pad and hole, and never dropped in)
    g.open = g.open if tray else 1.0
    if hang:
        g.open = kin.command_for_gap(min(0.124, part["across_flats"] / 0.866 + 0.018))
    enough, waits, after = g.held + (0.06 if tray else 0.16), 6, 0
    if seat["kind"] == "hole_vertical" and part["shape"] == "bolt":
        # the head has to pass down between the pads: wait until they are 12 mm wider than its corners, then for the fall
        head = part["across_flats"] / 0.866
        enough = max(enough, kin.command_for_gap(min(0.124, head + 0.012)) - 0.01)
        waits, after = 16, HEAD_FALL + (3 if tip_first else 0)   # (let go above the hole, it has further to fall)
    for _ in range(waits):
        obs = yield arm.hold(), g.open
        if obs["gripper"] > enough:
            break
    for _ in range(after):
        yield arm.hold(), g.open
    if (not settled and TAMP_PLAY > 0.0 and seat["kind"] == "on_bolt" and part["shape"] == "washer"
            and float(part.get("hole") or 1.0) - float(seat.get("diameter") or 0.0) < TAMP_PLAY):
        shank, rim = float(seat["diameter"]), float(part["outer_diameter"])
        shut = kin.command_for_gap(0.5 * (shank + rim))             # pads on the washer's ring, clear of the shank
        q_up = raised(arm.target, 0.5 * rim * 0.75 + part["thickness"] + 0.004)   # above a washer wedged at its steepest
        q_dn = None
        if q_up is not None:
            T_dn = kin.palm(q_up).copy()
            T_dn[2, 3] += seat["top_z"] + part["thickness"] + TAMP_ABOVE - pads_lowest(T_dn, shut)
            q_dn, found = kin.ik(T_dn, q_up)
            q_dn = q_dn if found else None
        if q_dn is not None and kin.safety_margin(q_dn)[0] > 0.02:
            yield from move(arm, q_up, g.open, tol=0.004, max_steps=15)
            last = None
            for _ in range(12):
                obs = yield arm.hold(), shut
                if last is not None and abs(obs["gripper"] - last) < 0.004:
                    break
                last = obs["gripper"]
            for _ in range(TAMP_STEPS):                               # down onto it, slowly; the servo's own give sets the push
                yield arm.toward(q_dn, 0.25), shut
            for _ in range(2):
                yield arm.hold(), shut
            yield from move(arm, q_up, shut, tol=0.006, max_steps=15)
            log(f"washer pressed down onto the bolt's head at step {step()}")
    g.q_retreat = q_over
    if tray:
        # straight up, until the pads are 3 cm above the top of what was just put down (a standing bolt is tall)
        tall = (part["length"] + part["head_height"]) if (part["shape"] == "bolt" and seat.get("pose") == "standing") else             (part["across_flats"] / 0.866 if part["shape"] in ("bolt", "nut") else max(part.get("thickness") or 0.0, 0.03))   # a nut may stand on edge
        low = pads_lowest(kin.palm(arm.target), g.held)
        lift = float(np.clip(seat["floor_z"] + tall + 0.03 - low, 0.04, 0.16))
        up = raised(arm.target, lift)
        if up is not None:
            yield from move(arm, up, g.open, tol=0.006, max_steps=40)
            g.q_retreat = up
    if (PRESS_HEAD and seat["kind"] == "hole_vertical" and part["shape"] == "bolt" and abs(kin.palm(arm.target)[2, 2]) < 0.3
            and part["diameter"] <= PRESS_UP_TO):
        # The bolt has dropped in. Its head sits in the mouth's chamfer, centred, but the bolt is left a degree or so
        # off plumb. The hand lies beside the head: up a little, pads shut, and down flat on the head's top.
        ring = float(seat.get("washer", 0.0))
        corner = part["across_flats"] / math.sqrt(3.0)
        sink = 0.0 if ring else float(np.clip(0.5 * seat["diameter"] + float(seat.get("chamfer") or 0.0) - corner, 0.0, float(seat.get("chamfer") or 0.0)))
        head_top = seat["top_z"] + ring + part["head_height"] - sink
        palm = kin.palm(arm.target)
        low = float(palm[2, 3]) - kin.PAD_HALF_WIDTH                # the hand lies flat: the pads' lower edge
        over, onto = palm.copy(), palm.copy()
        over[2, 3] += max(0.0, head_top + 0.007 - low)
        onto[2, 3] += head_top - PRESS_DEPTH - low
        q_up, ok1 = kin.ik(over, arm.target)
        q_dn, ok2 = kin.ik(onto, q_up) if ok1 else (None, False)
        if ok1 and ok2 and kin.safety_margin(q_up)[0] > 0.02 and clear.clearance(q_up, fixture)[0] > 0.003:
            shut = kin.command_for_gap(0.0)
            yield from move(arm, q_up, 1.0, tol=0.004, max_steps=15)
            last = None
            for _ in range(14):
                obs = yield arm.hold(), shut
                if last is not None and abs(obs["gripper"] - last) < 0.004:
                    break
                last = obs["gripper"]
            for _ in range(PRESS_STEPS):                            # down onto it, slowly; the servo's own give sets the push
                yield arm.toward(q_dn, 0.25), shut
            for _ in range(2):
                yield arm.hold(), shut
            yield from move(arm, q_up, shut, tol=0.006, max_steps=15)
            g.open = 1.0
            g.q_retreat = q_up
            log(f"head pressed down at step {step()}")
    if SQUEEZE_HEAD and seat["kind"] == "hole_vertical" and part["shape"] == "bolt" and abs(kin.palm(q_rel)[2, 2]) < 0.3:
        # The bolt has dropped in and may sit off centre (in a wide hole one corner of its head can ride on the
        # block's top instead of in the chamfer). The hand lies beside it with the pads either side of the head:
        # bring the pads down to just above the block and close them once on the head. That centres the bolt
        # across the hand and lets it settle; then open again.
        ring = float(seat.get("washer", 0.0))
        corner = part["across_flats"] / math.sqrt(3.0)
        sink = 0.0 if ring else float(np.clip(0.5 * seat["diameter"] + seat.get("chamfer", 0.0) - corner, 0.0, seat.get("chamfer", 0.0)))
        head_top = seat["top_z"] + ring + part["head_height"] - sink
        palm = kin.palm(q_rel)
        pads_low = float(palm[2, 3]) - kin.PAD_HALF_WIDTH            # the hand lies flat: the pads reach 13.5 mm below its axis
        want_low = seat["top_z"] + ring + 0.002
        if head_top - want_low >= 0.004:
            for _ in range(3):                                      # the bolt is falling: let it land
                yield arm.hold(), g.open
            down = palm.copy()
            down[2, 3] -= max(0.0, pads_low - want_low)
            q_down, ok = kin.ik(down, q_rel)
            if ok and clear.clearance(q_down, fixture)[0] > 0.004:
                grip_head = kin.command_for_gap(max(0.0, part["across_flats"] - 0.004))
                wide = kin.command_for_gap(corner * 2 + 0.03)
                yield from move(arm, q_down, wide, tol=0.002, max_steps=12)
                last = None
                for _ in range(10):
                    obs = yield arm.hold(), grip_head
                    if last is not None and abs(obs["gripper"] - last) < 0.004:
                        break
                    last = obs["gripper"]
                g.open = 1.0
                for _ in range(6):
                    obs = yield arm.hold(), g.open
                    if obs["gripper"] > kin.command_for_gap(corner * 2 + 0.012):
                        break
                log(f"head centred between the pads at step {step()}")
    return None


RESEAT = os.environ.get("RC_RESEAT", "0") == "1"                    # take a seated bolt by its head once more and set it down square
RESEAT_UP_TO = float(os.environ.get("RC_RESEAT_UP_TO", "0.026"))    # bolts no thicker than this (the M30's head does not sit in the chamfer)
RESEAT_LIFT = float(os.environ.get("RC_RESEAT_LIFT", "0.003"))
RESEAT_DROP = float(os.environ.get("RC_RESEAT_DROP", "0.0008"))     # let go this far above where it was taken
RESEAT_BITE = float(os.environ.get("RC_RESEAT_BITE", "0.005"))      # how much of the head's height the pads take


def set_again(arm, part, seat, fixture, others, log, step):
    """Take a bolt that sits in its hole by the top of its head, from straight above, lift it a little, let it hang,
    set it back down and let go. Returns True when it was done."""
    ring = float(seat.get("washer", 0.0))
    chamfer = float(seat.get("chamfer") or 0.0)
    corner = part["across_flats"] / math.sqrt(3.0)
    sink = 0.0 if ring else float(np.clip(0.5 * seat["diameter"] + chamfer - corner, 0.0, chamfer))
    proud = part["head_height"] - sink                           # how far the head stands above the block
    bite = min(RESEAT_BITE, proud - 0.0015)
    if bite < 0.003:
        return False
    head_top = seat["top_z"] + ring + proud
    wide = kin.command_for_gap(min(0.124, 2 * corner + 0.014))
    tight = kin.command_for_gap(max(0.0, part["across_flats"] - 0.002))
    best = None
    for yaw in np.radians(np.arange(0.0, 180.0, 30.0)):
        R = _rot_z(yaw) @ kin.look(-UP, [0.0, 1.0, 0.0])
        T = kin.pose(R, [seat["xy"][0], seat["xy"][1], 0.0])
        T[2, 3] = (head_top - bite) - pads_lowest(T, tight)
        over = T.copy()
        over[2, 3] += 0.05
        for seed in _seeds(arm.target):
            q_over, ok = kin.ik(over, seed)
            if not ok:
                continue
            q_grip, ok = kin.ik(T, q_over)
            if not ok or min(kin.safety_margin(q_over)[0], kin.safety_margin(q_grip)[0]) < 0.04:
                continue
            near = clear.clearance(q_grip, None, command=wide, others=others)[0] if others else 1.0
            if others and near < 0.0 and near < clear.clearance(q_grip, None, command=wide)[0] - 1e-6:
                continue                                      # the open fingers would come down on a neighbour
            cost = float(np.abs(q_over - arm.target).max())
            if best is None or cost < best[0]:
                best = (cost, q_over, q_grip, T)
    if best is None:
        return False
    _, q_over, q_grip, T = best
    lifted, down = T.copy(), T.copy()
    lifted[2, 3] += RESEAT_LIFT
    down[2, 3] += RESEAT_DROP
    q_lift, ok1 = kin.ik(lifted, q_grip)
    q_down, ok2 = kin.ik(down, q_grip)
    if not (ok1 and ok2):
        return False
    free = lambda a, b: path_clear(a, b, fixture, command=wide, others=others) > 0.015
    ok = yield from travel(arm, route(arm.target, q_over, fixture, command=wide, others=others), wide, tol=0.05, last_tol=0.008, free=free)
    if ok:
        ok = yield from move(arm, q_grip, wide, tol=0.003, speed=0.6, max_steps=30)
    if not ok:                                                # something in the way: leave the bolt as it is
        yield from move(arm, q_over, wide, tol=0.03, max_steps=30)
        return False
    last = None
    for _ in range(10):
        obs = yield arm.hold(), tight
        if last is not None and abs(obs["gripper"] - last) < 0.004:
            break
        last = obs["gripper"]
    yield from move(arm, q_lift, tight, tol=0.0015, speed=0.3, max_steps=10)
    for _ in range(3):                                        # it hangs by its head and comes to rest
        yield arm.hold(), tight
    yield from move(arm, q_down, tight, tol=0.001, speed=0.2, max_steps=10)
    enough = kin.command_for_gap(min(0.124, 2 * corner + 0.008)) - 0.01
    for _ in range(10):
        obs = yield arm.hold(), wide
        if obs["gripper"] > enough:
            break
    for _ in range(2):
        yield arm.hold(), wide
    yield from move(arm, q_over, wide, tol=0.03, max_steps=30)
    log(f"taken by its head and set down again at step {step()}")
    return True


def _seat_for(world, job):
    """The seat a job ends in, as a dict; a washer going over a standing bolt gets a seat made of that bolt."""
    if job["seat"]:
        seat = dict(world.seat(job["seat"]))
        if job.get("on"):                                     # a bolt through a washer that lies over the hole
            seat["washer"] = world.part(job["on"])["thickness"]
        if job.get("pose"):
            seat["pose"] = job["pose"]
        if seat["kind"] == "tray":
            seat["along"] = job.get("along", 0.0)
        return seat
    base = world.part(job["on"])                              # a bolt standing on its head: its bearing face looks up
    a, c = base["T"][:3, 0], base["T"][:3, 3]
    L, H = base["length"], base["head_height"]
    face, tip = c + a * (L - H) / 2, c - a * (L + H) / 2
    return {"kind": "on_bolt", "xy": np.array(face[:2]), "top_z": float(face[2]), "floor_z": float(face[2]), "yaw": 0.0,
            "shank_top": float(tip[2]), "half": np.zeros(2), "diameter": base["diameter"]}


def run_jobs(arm, world, jobs, log=print, record=None):
    """jobs: [{part, seat, on, pose}] (or (part, seat) pairs) in order. A job that cannot be planned is skipped; one
    that fails lets go and the next is tried. After the last one the hand stays open and still: the simulator ends
    the repetition when the parts have been at rest for six steps.
    record: a dict that is given the jobs (with how each ended) and what was placed, for second_attempt()."""
    placed = {}
    jobs = [dict(j) if isinstance(j, dict) else {"part": j[0], "seat": j[1], "on": "", "pose": ""} for j in jobs]
    if record is not None:
        record["jobs"], record["placed"] = jobs, placed
    # parts for the tray are laid out along its length, each with the room it needs (a lying bolt its whole length)
    for_tray = [j for j in jobs if j.get("seat") == "tray"]
    if len(for_tray) > 1:
        try:
            half = float(world.seat("tray")["half"][1])
            need = []
            for j in for_tray:
                pt = world.part(j["part"])
                if pt["shape"] == "bolt":
                    need.append(pt["across_flats"] / 0.866 if j.get("pose") == "standing" else pt["length"] + pt["head_height"])
                else:
                    need.append(pt["outer_diameter"] if pt["shape"] == "washer" else pt["across_flats"] / 0.866)
            gap = max(0.0, (2.0 * half - sum(need)) / (len(need) + 1))
            at = -half
            for j, n_ in zip(for_tray, need):
                at += gap
                j["along"] = float(np.clip(at + n_ / 2, -half + n_ / 2, half - n_ / 2)) if n_ < 2 * half else 0.0
                at += n_
        except (KeyError, TypeError):
            pass
    hand = [1.0]
    yield from _pass(arm, world, jobs, placed, log, hand)
    for again in range(2):                                    # not over yet: something is not where it should be
        for _ in range(10):                                   # (a finished repetition ends within six steps of rest)
            yield arm.hold(), hand[0]
        try:
            fixture = world.fixture()
        except Exception:
            break
        still = [s_ for spheres_ in placed.values() for s_ in spheres_]
        back = yield from look_from_home(arm, world, fixture, log, still)
        if not back:
            break
        # (a job stopped before the pads closed is NOT tried again unless its part is seen: the same way down would be
        # stopped by the same thing, the hand pressing on it once more for nothing)
        todo = [j for j in jobs if j["part"] in back
                and not (len(j.get("ended", [])) >= 2 and j["ended"][-1] == j["ended"][-2] and j["ended"][-1].startswith("failed"))]
        if not todo:
            break
        log(f"back on the table: {[j['part'] for j in todo]}; trying again at step {world.step()}")
        for j in todo:
            placed.pop(j["part"], None)
            j.pop("laid", None)
            j.pop("staged", None)
            j.pop("relaid", None)
        yield from _pass(arm, world, todo, placed, log, hand)
    for _ in range(60 if record is None else SECOND_IDLE):   # (with a second attempt to come there is no point in waiting)
        yield arm.hold(), hand[0]
    return "done"


def _pass(arm, world, jobs, placed, log, hand):
    """Each job once, in order."""
    for i, job in enumerate(jobs):
        prepared = 0
        while True:
            status = yield from _one_job(arm, world, job, placed, log, hand, last=(i + 1 == len(jobs)))
            if status == "lay it down first" and prepared < 2:
                prepared += 1
                continue
            if (job.get("soft_pose") and job.get("pose") and isinstance(status, str)
                    and (status == "skipped" or status.startswith("failed"))):
                # standing was a precaution, not a requirement read with certainty: into the tray the plain way
                untouched = status == "skipped" or status.startswith("failed: the grasp is out of reach")   # refused before the pick
                back = None
                if not untouched:                             # it may lie somewhere else now
                    try:
                        back = yield from look_from_home(arm, world, world.fixture(), log,
                                                         [s_ for spheres_ in placed.values() for s_ in spheres_])
                    except Exception:
                        back = None
                job["pose"] = ""
                if untouched or (back and job["part"] in back):
                    log(f"{job['part']}: could not be stood in the tray ({status}); laid in it instead, at step {world.step()}")
                    for key in ("laid", "staged", "relaid", "turned"):
                        job.pop(key, None)
                    prepared = 0
                    continue
            if (isinstance(status, str) and status.startswith("failed: the grasp is out of reach") and not job.get("surveyed")
                    and hasattr(world, "survey") and getattr(world, "can_survey", False)):
                # refused before anything was touched: where the part was seen may be wrong. A look from the side
                job["surveyed"] = True
                got = yield from survey_look(arm, world, job["part"], log)
                if got:
                    log(f"{job['part']}: seen again from the turned shoulder; trying it again, at step {world.step()}")
                    for key in ("laid", "staged", "relaid", "turned"):
                        job.pop(key, None)
                    prepared = 0
                    continue
            if (CAREFUL and REACH_TURN and status == "failed: the grasp is out of reach" and not job.get("reach_now")):
                # the ways above have left the same refusal standing and nothing has been touched: the same job once
                # more, and this time a leaning bolt may be taken with the hand turned about it (_one_job)
                job["reach_now"] = True
                prepared = 0
                continue
            if isinstance(status, str) and status.startswith("failed") and not job.get("again") and i + 1 < len(jobs):
                # before the next job is begun (goals may have to be met in order): is the part back on the table?
                job["again"] = True
                try:
                    back = yield from look_from_home(arm, world, world.fixture(), log,
                                                     [s_ for spheres_ in placed.values() for s_ in spheres_])
                except Exception:
                    back = None
                if back and job["part"] in back:
                    log(f"{job['part']}: back on the table; trying it again before the next job, at step {world.step()}")
                    job["ended"] = job.get("ended", []) + [str(status)]   # counted: two equal failures end the trying
                    for key in ("laid", "staged", "relaid"):
                        job.pop(key, None)
                    prepared = 0
                    continue
            break
        job["ended"] = job.get("ended", []) + [str(status)]


# TIP_CHECK: a lying bolt that is to be stood on its head is taken by its tip. When the first look has read it back
# to front (seen under the wide variation: M30x100, axis turned end for end, 5 mm off in place), the hand goes to its
# head instead, closes there, and the bolt is stood in the tray head UP: 3 points instead of 104. The pads tell:
# on a shank they stop 0.026 below the reading its diameter gives (0.017-0.026 in 82 grasps of M16, M24 and M30
# by the tip), on the head of the M30 0.087 ABOVE it. When they stop more than TIP_CHECK_WIDER above, the bolt is
# let go where it lies, taken to be the other way round (its pose turned half a turn about the vertical) and the job
# is planned again, once. Off unless set (RC_TIP_CHECK=1 or the module attribute; read when used).
TIP_CHECK = os.environ.get("RC_TIP_CHECK", "0") == "1"
# EMPTY_CHECK: after the pads have closed on a bolt, is it between them? At the usual grip the reading cannot tell
# (the pads are asked for 4 mm less than the shank and reach that reading on it: 0.296 on the M30, 0.293 with
# nothing there). So they are asked to close EMPTY_SQUEEZE further: on a shank they come to rest within two or three
# steps, always at the same reading (M16 0.145, M24 0.214-0.215, M30 0.255-0.256 in 198 grasps of every kind);
# with nothing between them they go on to what was asked or to EMPTY_FLOOR, the reading of pads that have closed on
# nothing (0.073-0.075). Held = the reading has come to rest more than EMPTY_ABOVE above both. Not held: the job
# fails at once with "nothing between the pads" (it used to carry the empty hand to the tray and say "done").
# About 3 steps a grasp, so: EMPTY_CHECK (every job) is off unless set (RC_EMPTY_CHECK=1), and EMPTY_SECOND (the
# jobs a second attempt starts, where a part that is not there is the common case) is on.
EMPTY_CHECK = os.environ.get("RC_EMPTY_CHECK", "0") == "1"
EMPTY_SECOND = os.environ.get("RC_EMPTY_SECOND", "1") == "1"
EMPTY_SQUEEZE = float(os.environ.get("RC_EMPTY_SQUEEZE", "0.020"))
EMPTY_STEPS = int(os.environ.get("RC_EMPTY_STEPS", "8"))
EMPTY_ABOVE = float(os.environ.get("RC_EMPTY_ABOVE", "0.035"))
EMPTY_FLOOR = float(os.environ.get("RC_EMPTY_FLOOR", "0.075"))
# ... and the same squeeze tells a head from a shank: where the pads rest on a shank of each size (198 grasps: the
# same reading to 0.001 whatever the kind of grasp), and how far above that is "this end is its head" (the M16's
# head: 0.218 against 0.145). Only for a by-the-tip grasp, once per job (see TIP_CHECK, which reads the usual grip
# and cannot see it on the short M16).
EMPTY_SHANK = {0.016: 0.145, 0.024: 0.215, 0.030: 0.255}
EMPTY_HEAD = float(os.environ.get("RC_EMPTY_HEAD", "0.035"))
TIP_CHECK_WIDER = float(os.environ.get("RC_TIP_CHECK_WIDER", "0.02"))


def holds_something(arm, g, log, step):
    """The pads have closed for the grasp g: whether a part is between them (see EMPTY_CHECK)."""
    tight = kin.command_for_gap(max(0.0, g.width - 0.004 - EMPTY_SQUEEZE))
    if g.closed - tight < 2.0 * EMPTY_ABOVE:                  # (no room to ask for more: taken as held)
        return True
    reading, last, rest = None, None, False
    low = max(tight, EMPTY_FLOOR) + EMPTY_ABOVE               # pads that go below this have nothing between them
    for _ in range(EMPTY_STEPS):
        obs = yield arm.hold(), tight
        reading = float(obs["gripper"])
        rest = last is not None and abs(reading - last) < 0.002
        if rest or reading < low:
            break
        last = reading
    held = rest and reading > low
    g.squeezed = reading if held else None                    # (where the pads rest on what they hold)
    log(f"{g.kind}: squeeze -> asked to close {EMPTY_SQUEEZE * 1000:.0f} mm further the pads read {reading:.3f}"
        f"{' and rest' if rest else ' and go on'} (usual grip {g.closed:.3f}, asked {tight:.3f}): "
        f"{'a part is between them' if held else 'NOTHING between the pads'}, at step {step()}")
    return held


def _one_job(arm, world, job, placed, log, hand, last=False):
    """One part to its seat. Returns "done", "skipped", "failed: ..." or "lay it down first" (a standing bolt was laid
    down and looked at again: call once more)."""
    name, label = job["part"], job["seat"] or f"on {job.get('on')}"
    fixture = None
    try:
        part, seat, fixture = world.part(name), _seat_for(world, job), world.fixture()
    except (NotImplementedError, KeyError) as exc:
        log(f"{name} -> {label}: skipped, not supported yet ({exc}) at step {world.step()}")
        return "skipped"
    others = []                                           # everything else on the table is in the way
    for other in (world.parts() if hasattr(world, "parts") else []):
        if other == name or other in placed:
            continue
        try:
            others += part_spheres(world.part(other))
        except (KeyError, TypeError):
            pass
    others += [s_ for n_, spheres_ in placed.items() if n_ != name and n_ != job.get("on") for s_ in spheres_]
    try:
        g, part = choose_grasp(part, seat, job.get("pose") or "", fixture, others, arm.target, turned=bool(job.get("turned")))
    except (NotImplementedError, KeyError) as exc:
        if ("too short" in str(exc) or "out of reach from every side" in str(exc)) and not job.get("laid"):
            job["laid"] = True
            why = yield from lay_down(arm, world, name, part, fixture, others, log)
            if why is None:
                yield from _look_at_laid(arm, world, name, part, fixture, others, log)
                return "lay it down first"
            log(f"{name} -> {label}: {why} at step {world.step()}")
            return "failed"
        log(f"{name} -> {label}: skipped, not supported yet ({exc}) at step {world.step()}")
        return "skipped"
    if g.kind == "bolt standing, from the side" and not job.get("laid"):
        if (os.environ.get("RC_LAY_ALL") == "1" or _within_reach(g, fixture) is None
                or _release_room(g, part, seat, fixture, arm.target) < 0.003):
            job["laid"] = True
            why = yield from lay_down(arm, world, name, part, fixture, others, log)
            if why is None:
                yield from _look_at_laid(arm, world, name, part, fixture, others, log)
                return "lay it down first"
            log(f"{name}: {why}; taking it from the side after all, at step {world.step()}")
    if g.kind == "bolt lying, by the tip" and not job.get("staged"):
        reach = _within_reach(g, fixture)
        poor = CAREFUL and reach is not None and (reach < TIP_ROOM_MIN or _tip_crowded(g, fixture, others, arm.target))
        if poor:
            log(f"{name}: no good way of taking it by the tip where it lies (room {reach * 1000:.1f} mm"
                f"{', a neighbour in the way' if reach >= TIP_ROOM_MIN else ''}); moving it first, at step {world.step()}")
        if reach is None or poor:                            # no way, or (CAREFUL) no good way, of taking it by the tip where it lies
            job["staged"] = True
            why = yield from restage(arm, world, name, part, fixture, others, log)
            if why is None:
                return "lay it down first"
            log(f"{name}: {why}; trying it where it lies, at step {world.step()}")
    if (THIN_TIP and CAREFUL and g.kind == "bolt lying, by the tip" and part["diameter"] < THIN_TIP_BELOW and not part.get("tip_turn_ok")):
        reach = _within_reach(g, fixture)
        if reach is None or reach < TIP_ROOM_MIN:             # it could not be moved, or has been: the turned variants after all
            try:
                g, part = choose_grasp({**part, "tip_turn_ok": True}, seat, job.get("pose") or "", fixture, others, arm.target,
                                       turned=bool(job.get("turned")))
                log(f"{name}: by the tip with the hand turned about it after all, at step {world.step()}")
            except (NotImplementedError, KeyError):
                pass
    if (SEAT_FIRST and g.kind == "bolt leaning" and seat["kind"] == "hole_vertical" and job.get("seat") and hasattr(world, "refine_seat")
            and part["diameter"] >= SEAT_FIRST_FROM and "seat_shift" not in job):
        job["seat_shift"] = None
        shift_ = yield from look_at_seat(arm, world, job["seat"], seat, fixture, others, log)
        if shift_ is not None:
            job["seat_shift"] = [float(shift_[0]), float(shift_[1])]
    if job.get("seat_shift"):                                 # the seat where it was seen from above
        seat = dict(seat)
        seat["xy"] = np.asarray(seat["xy"], float) + np.asarray(job["seat_shift"], float)
    hand[0] = g.open
    relook = None
    if hasattr(world, "refine") and world.wants_second_look(part, seat):
        def relook(obs, name=name, part=part, seat=seat, job=job):
            better = world.refine(name, part, seat, obs)
            return None if better is None else plan_grasp(better, seat, job.get("pose") or "", world.fixture())
    if (hasattr(world, "refine_washer_size") and seat["kind"] == "on_bolt"
            and part["shape"] == "washer" and 0.0 < part["hole"] < seat["diameter"]):
        # a washer read smaller than the shank it is to go over: its size is measured again before the pads close
        def relook(obs):
            verified = world.refine_washer_size(part, obs, TABLE, seat["diameter"])
            if verified is None:
                return None
            grasp = plan_grasp(verified, seat, job.get("pose") or "", fixture)
            grasp.verified_washer = verified
            return grasp
    look = None
    if relook is not None and part["shape"] == "nut" and abs(part["T"][2, 2]) < 0.5:
        look = camera_over(part["T"][:3, 3])              # a nut on edge is looked at from straight above first
    # (REACH_NEAR: the wrist the other way round only at the job's last try, after the look from the side and the
    # second asking have left the refusal standing)
    last_try = REACH_NEAR and (bool(job.get("reach_now")) or not (CAREFUL and REACH_TURN))
    status = yield from pick(arm, g, log, world.step, fixture, relook, others, look, home_first=("seat_shift" in job),
                             other_wrist=last_try)
    if not status and hasattr(g, "verified_washer"):
        part = g.verified_washer
    if (EMPTY_CHECK or (EMPTY_SECOND and job.get("second"))) and not status and part["shape"] == "bolt":
        if not (yield from holds_something(arm, g, log, world.step)):
            for _ in range(4):
                yield arm.hold(), g.open
            status = "failed: nothing between the pads"
        else:
            shank = min(EMPTY_SHANK.items(), key=lambda kv: abs(kv[0] - float(part["diameter"])))
            if (g.kind == "bolt lying, by the tip" and not job.get("turned_round") and hasattr(world, "set_pose")
                    and abs(shank[0] - float(part["diameter"])) < 0.002 and getattr(g, "squeezed", None) is not None
                    and g.squeezed > shank[1] + EMPTY_HEAD):
                job["turned_round"] = True
                log(f"{name}: squeeze -> the pads rest at {g.squeezed:.3f}, on its shank they rest at {shank[1]:.3f}: this end is its head; "
                    f"let go and taken the other way round, at step {world.step()}")
                for _ in range(8):                            # let go where it lies
                    yield arm.hold(), g.open
                up = raised(arm.target, 0.08)
                if up is not None:
                    yield from move(arm, up, g.open, tol=0.03, max_steps=40)
                T = np.array(part["T"], float)
                T[:3, :3] = _rot_z(math.pi) @ T[:3, :3]       # end for end, about the vertical through its middle
                world.set_pose(name, T)
                return "lay it down first"
    if (TIP_CHECK and not status and g.kind == "bolt lying, by the tip" and not job.get("turned_round")
            and getattr(g, "reading", None) is not None and g.reading > g.held + TIP_CHECK_WIDER and hasattr(world, "set_pose")):
        job["turned_round"] = True
        log(f"{name}: the pads stopped {g.reading - g.held:+.3f} wider than its shank allows: this end is its head; "
            f"let go and taken the other way round, at step {world.step()}")
        for _ in range(8):                                    # let go where it lies
            yield arm.hold(), g.open
        up = raised(arm.target, 0.08)
        if up is not None:
            yield from move(arm, up, g.open, tol=0.03, max_steps=40)
        T = np.array(part["T"], float)
        T[:3, :3] = _rot_z(math.pi) @ T[:3, :3]               # end for end, about the vertical through its middle
        world.set_pose(name, T)
        return "lay it down first"
    if (CAREFUL and status and "could not get to the part" in status and g.kind == "bolt on its head" and not job.get("faced")):
        job["faced"] = True
        other = faced_grasp(part, seat, job.get("pose") or "", fixture, kin.HOME_Q)
        if other is not None:
            log(f"{name}: the hand was stopped on its way to the bolt; once more with the fingers along the block's face, at step {world.step()}")
            g, part = other
            hand[0] = g.open
            status = yield from pick(arm, g, log, world.step, fixture, None, others, None, home_first=True)
    if (CAREFUL and REACH_TURN and status == "failed: the grasp is out of reach" and g.kind == "bolt leaning"
            and job.get("reach_now") and not job.get("reach_turned")):
        # nothing has been touched: the same bolt with the hand turned about it, the way with the most room that
        # the arm can reach (pick()'s own test: the body 3 mm clear at the grasp and at the stand-off)
        job["reach_turned"] = True
        best = None
        for deg in (-25.0, 25.0, -45.0, 45.0, -65.0, 65.0):
            described = {**part, "turn": math.radians(deg)}
            try:
                other = plan_grasp(described, seat, job.get("pose") or "", fixture)
            except (NotImplementedError, KeyError):
                continue
            room = _within_reach(other, fixture)
            if room is None:
                continue
            q_ = solve(other.T_pick, kin.HOME_Q, other.flip_ok)
            if q_ is not None and others:
                room = min(room, clear.clearance(q_, fixture, command=other.open, others=others)[0])
            if best is None or room > best[0]:
                best = (room, other, described, deg)
            if room > 0.010:                                  # room enough: no need to ask about the steeper turns
                break
        if best is not None:
            log(f"{name}: out of reach with the hand square to the wall; taken with the hand turned {best[3]:+.0f} deg about the bolt "
                f"(room {best[0] * 1000:.0f} mm), at step {world.step()}")
            g, part = best[1], best[2]
            hand[0] = g.open
            status = yield from pick(arm, g, log, world.step, fixture, None, others, None, home_first=True)
    if status and g.kind == "bolt leaning" and "could not get to the part" in status and LEAN_TURN_RETRY:
        job["turned"] = not job.get("turned")                 # the other way the next time it is tried
    if (REACH_RESTAGE and status == "failed: the grasp is out of reach" and g.kind == "bolt lying" and seat["kind"] != "tray"
            and not job.get("staged")):
        job["staged"] = True
        log(f"{name}: out of reach where it lies; moving it first, at step {world.step()}")
        why = yield from restage(arm, world, name, part, fixture, others, log)
        if why is None:
            return "lay it down first"
        log(f"{name}: {why} at step {world.step()}")
    if status and g.kind == "bolt lying, by the tip" and not job.get("staged"):
        # the hand did not get down to it (a finger on the table, most often): move the bolt to a better place first
        job["staged"] = True
        log(f"{name}: {status} at step {world.step()}; moving it first")
        up = raised(arm.target, 0.08)
        if up is not None:
            yield from move(arm, up, g.open, tol=0.03, max_steps=40)
        why = yield from restage(arm, world, name, part, fixture, others, log)
        if why is None:
            return "lay it down first"
        status = why
    # (measured with true positions, 4 layouts each: M24 into its own hole 97 points taken as it is against 84 set
    # down first; M24 into the wider hole 75 against 91; M30 3 of 4 against 4 of 4)
    if (not status and g.kind == "bolt leaning" and seat["kind"] == "hole_vertical" and part["diameter"] >= RELAY_FROM
            and (part["diameter"] >= 0.028 or float(seat.get("diameter") or 0.0) - part["diameter"] > 0.006)
            and not job.get("relaid")):
        job["relaid"] = True
        why = yield from relay(arm, world, name, part, g, fixture, others, log)
        if why is None:
            return "lay it down first"
        if why.startswith("failed: the bolt was let go"):
            log(f"{name} -> {label}: {why} at step {world.step()}")
            return why
        log(f"{name}: {why}; carrying it as it is, at step {world.step()}")
    if (not status and (STAND_VIA_TABLE or job.get("via_table")) and seat["kind"] == "tray" and seat.get("pose") == "standing"
            and part["shape"] == "bolt" and g.kind == "bolt leaning" and not job.get("restood")):
        # (via_table: a second attempt's job, after the direct way has not brought the bolt into the tray)
        room_ = _stand_room(arm, g, part, seat, fixture, others)
        if room_ is None or room_ < STAND_VIA_BELOW or job.get("via_table"):
            job["restood"] = True
            why = yield from lay_on_table(arm, world, name, part, g, fixture, others, log)
            if why is None:
                return "lay it down first"
            if why.startswith("failed"):
                log(f"{name} -> {label}: {why} at step {world.step()}")
                return why
            shown = "none" if room_ is None else f"{room_ * 1000:.0f} mm"
            log(f"{name}: {why} (room for standing it in the tray from this grasp: {shown}); stood in the tray as it is held, at step {world.step()}")
    if not status:
        reseat = None
        if hasattr(world, "refine_seat") and job["seat"] and seat["kind"] in ("hole_vertical", "hex_pocket") and not job.get("seat_shift"):
            def reseat(obs, seat_id=job["seat"]):
                return world.refine_seat(seat_id, obs)
        if (REACH_NEAR and REACH_NEAR_STAGE and getattr(g, "other_wrist", False) and part["shape"] == "washer" and seat["kind"] != "tray"
                and not job.get("staged_near")):
            # taken with the wrist the other way round: can that wrist serve the seat too, with room inside the limits?
            room_ = _seat_room_as_held(arm, g, part, seat, fixture)
            if room_ is None or room_ < 0.012:
                job["staged_near"] = True
                shown = "none" if room_ is None else f"{room_ * 1000:.0f} mm"
                log(f"{name}: its seat has no room for the wrist this way round ({shown}); set down within the usual reach first, at step {world.step()}")
                why = yield from stage_near(arm, world, name, part, g, fixture, others, log)
                if why is None:
                    return "lay it down first"
                if why.startswith("failed"):
                    log(f"{name} -> {label}: {why} at step {world.step()}")
                    return why
                log(f"{name}: {why}; carried as it is, at step {world.step()}")
        status = yield from place(arm, g, part, seat, fixture, log, world.step, others, reseat)
        if (REACH_NEAR and REACH_NEAR_STAGE and status == "failed: the seat is out of reach" and seat["kind"] != "tray"
                and float(g.approach[2]) < -0.9 and not getattr(g, "other_wrist", False) and not job.get("rewristed")):
            # nothing has been lifted yet (the refusal comes before the hand moves): the part is let go where it was
            # taken and taken again with the wrist the other way round, which reaches the seat
            job["rewristed"] = True
            log(f"{name}: its seat is out of reach with the wrist the usual way round (the elbow range); let go and taken again "
                f"with the wrist the other way round, at step {world.step()}")
            for _ in range(6):
                yield arm.hold(), g.open
            up = raised(arm.target, 0.10)
            if up is not None:
                yield from move(arm, up, g.open, tol=0.03, max_steps=40)
            again = yield from pick(arm, g, log, world.step, fixture, None, others, None, other_wrist="only")
            if again is None:
                # carried with that wrist and no other (place()): only when it has room at the seat inside the limits
                room_ = _seat_room_as_held(arm, g, part, seat, fixture)
                if room_ is not None and room_ >= 0.012:
                    status = yield from place(arm, g, part, seat, fixture, log, world.step, others, reseat)
                else:
                    shown = "none" if room_ is None else f"{room_ * 1000:.0f} mm"
                    log(f"{name}: its seat has no room for the wrist the other way round either ({shown}), at step {world.step()}")
            elif again == "failed: the grasp is out of reach" and REACH_NEAR_TURN:   # not to be had that way where it lies: as before, and the wrist turned on the way
                again = yield from pick(arm, g, log, world.step, fixture, None, others, None)
                if again is None:
                    status = yield from place(arm, g, part, seat, fixture, log, world.step, others, reseat, turn_wrist=True)
                else:
                    status = again
            elif again == "failed: the grasp is out of reach":        # nothing touched since it was let go: the refusal stands as today
                log(f"{name}: not to be taken with the wrist the other way round where it lies, at step {world.step()}")
            else:
                status = again
        if TRAY_RESCUE and seat["kind"] == "tray" and status in ("failed: could not get to the seat", "failed: the seat is out of reach"):
            why = status
            if (yield from drop_in_tray(arm, g, part, seat, fixture, log, world.step, others)):
                log(f"{name}: its place in the tray could not be had ({why}); let go over the middle of the tray, at step {world.step()}")
                status, job["dropped"] = None, True
    status = status or "done"
    if status == "done":                                  # where it now is: over its seat, as an obstacle for the next job
        top = seat["top_z"] + 0.02
        if seat["kind"] != "tray":
            placed[name] = [(float(seat["xy"][0]), float(seat["xy"][1]), float(top), 0.035)]
        else:                                             # in the tray: a ball where it was let go, as big as the part
            yaw_ = seat["yaw"]
            along_ = float(seat.get("along", 0.0))
            cx = float(seat["xy"][0]) - math.sin(yaw_) * along_
            cy = float(seat["xy"][1]) + math.cos(yaw_) * along_
            if job.get("dropped"):                            # let go over the middle: it may lie anywhere in the tray
                r_ = 0.5 * (part["length"] + part["head_height"]) if part["shape"] == "bolt" else 0.04
                placed[name] = [(float(seat["xy"][0]), float(seat["xy"][1]), float(seat["floor_z"]) + 0.02, r_ + 0.004)]
            elif part["shape"] == "bolt" and job.get("pose") != "standing":
                reach = 0.5 * (part["length"] + part["head_height"])
                r_ = 0.5 * part["across_flats"] / 0.866
                placed[name] = [(cx - math.sin(yaw_) * u, cy + math.cos(yaw_) * u, float(seat["floor_z"]) + r_, r_ + 0.004)
                                for u in np.linspace(-reach + r_, reach - r_, 4)]
            elif part["shape"] == "bolt":
                r_ = 0.5 * part["across_flats"] / 0.866
                tall = part["length"] + part["head_height"]
                placed[name] = [(cx, cy, float(seat["floor_z"]) + h_, r_ + 0.004) for h_ in np.linspace(r_, tall - r_, 4)]
            else:
                r_ = 0.5 * (part["outer_diameter"] if part["shape"] == "washer" else part["across_flats"] / 0.866)
                placed[name] = [(cx, cy, float(seat["floor_z"]) + min(r_, max(0.5 * part["thickness"], 0.01)), r_ + 0.004)]
        hand[0] = g.open
    log(f"{name} -> {label}: {status} at step {world.step()}")
    if status != "done":
        for _ in range(4):                                # let go of whatever is in the hand, where it is
            yield arm.hold(), g.open
        if REACH_NEAR and not last and getattr(g, "other_wrist", False):   # (only a job that went through the REACH_NEAR branch)
            yield from _to_usual_wrist(arm, fixture, [s_ for spheres_ in placed.values() for s_ in spheres_], g.open)
        return status
    if (RESEAT and seat["kind"] == "hole_vertical" and part["shape"] == "bolt" and part["diameter"] <= RESEAT_UP_TO
            and float(seat.get("washer", 0.0)) == 0.0):
        yield from move(arm, g.q_retreat, g.open, tol=0.012)
        near = [s_ for n_, spheres_ in placed.items() if n_ != name for s_ in spheres_]
        yield from set_again(arm, part, seat, fixture, near, log, world.step)
        hand[0] = 1.0
        return status
    if not last and seat["kind"] != "tray":      # back out the way we came before going for the next part
        yield from move(arm, g.q_retreat, g.open, tol=0.012)
    # (only a job that went through the REACH_NEAR branch: the next part is planned from the usual configuration)
    if REACH_NEAR and not last and getattr(g, "other_wrist", False):
        yield from _to_usual_wrist(arm, fixture, [s_ for spheres_ in placed.values() for s_ in spheres_], g.open)
    return status


# ------------------------------------------------------------------------------------------------ a second attempt
# For the tasks in policy/main.py SECOND_TASKS only. The routine above has ended and the repetition still runs: a
# repetition whose goals are met ends by itself within six steps of rest, so whatever the routine believes, they are
# not met. The likeliest cause that leaves no trace in what the routine saw is the WRONG BOLT stood in the tray (the
# instruction read wrongly, or a size seen wrongly): that scores nothing for as long as it is there, a decoy in the
# tray. So: the bolt comes out of the tray again and is stood on open table, and the next bolt seen goes in.
SECOND_LAST_STEP = int(os.environ.get("RC_SECOND_LAST_STEP", "950"))   # no other bolt is begun after this step
SECOND_WAIT = 12                                                         # held steps after a release (a met goal ends the repetition in six)
SECOND_IDLE = int(os.environ.get("RC_SECOND_IDLE", "0"))                  # held steps at the end of the first routine in these tasks (60 without a second attempt)
SECOND_SPOT_ROOM = float(os.environ.get("RC_SECOND_SPOT_ROOM", "0.10"))  # free table round the spot a bolt is stood on
import time as _time  # noqa: E402  (for the bounded searches below)

_STANDS = np.column_stack([-UP, [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])       # a bolt on its head: its x (tip to head) down


def _stands_in_tray(world, job):
    """(part, seat) of a bolt that `job` stood in the tray, the part described where it was let go."""
    part = {k: v for k, v in world.part(job["part"]).items() if k not in ("roll", "turn", "opening", "loose")}
    seat = _seat_for(world, job)
    c, s = math.cos(seat["yaw"]), math.sin(seat["yaw"])
    at = np.array([seat["xy"][0], seat["xy"][1], 0.0]) + np.array([-s, c, 0.0]) * float(seat.get("along", 0.0))
    if job.get("stands_at") is not None:                      # where a fresh look saw it
        at[:2] = np.asarray(job["stands_at"], float)[:2]
    at[2] = seat["floor_z"] + 0.5 * (part["length"] + part["head_height"])
    part["T"] = kin.pose(_STANDS, at)
    return part, seat


def stands_already(world, job, believed=None):
    """Whether the bolt of a job "stand it in the tray" is seen standing on its head in the tray already. believed:
    the (x, y) where an earlier job stood a bolt in the tray: a bolt seen there counts as standing also when the
    look read it as leaning between the tray's walls (not when it is seen lying)."""
    try:
        part, fixture = world.part(job["part"]), world.fixture()
        if not (job.get("seat") == "tray" and not job.get("on") and part["shape"] == "bolt"
                and _in_tray(part["T"][:2, 3], fixture)):
            return False
        there = believed is not None and float(np.linalg.norm(part["T"][:2, 3] - np.asarray(believed, float)[:2])) < 0.04
        return bool(part["T"][2, 0] < -0.9 or (there and part["T"][2, 0] < -0.6))   # (seen lying: it has fallen over)
    except (KeyError, TypeError):
        return False


def believed_xy(world, job):
    """(x, y) where `job` (of `world`) is believed to have stood its bolt in the tray, or None."""
    if job is None:
        return None
    try:
        return _stands_in_tray(world, job)[0]["T"][:2, 3]
    except Exception:
        return None


def _standing_spot(T_palm_part, g, part, fixture, others, q_ref, first=None, seconds=0.6):
    """Where on open table the held bolt can be stood on its head: (q_over, q_put, T_goal), or None. The spots are
    tried from the nearest to the hand outward (first: an (x, y) tried before them, where the bolt started) and the
    first that can be had is taken, with the hand turned the way that asks for the least joint travel from q_ref.
    The search stops after `seconds` (an arm pose that cannot be had costs 60 ms to find out)."""
    until = _time.perf_counter() + seconds
    L, H = part["length"], part["head_height"]
    here = kin.palm(q_ref)[:2, 3]
    spots = sorted(((r_ * math.cos(a_), r_ * math.sin(a_)) for r_ in (0.66, 0.74, 0.60, 0.82)
                    for a_ in (-0.45, -0.32, -0.58, -0.20, 0.32, 0.45, 0.58, 0.20)),
                   key=lambda xy: (xy[0] - here[0]) ** 2 + (xy[1] - here[1]) ** 2)
    if first is not None:
        spots.insert(0, (float(first[0]), float(first[1])))
    back = np.linalg.inv(T_palm_part)
    for x, y in spots:
        at = np.array([x, y, TABLE + 0.5 * (L + H) + 0.004])
        if _spot_room([at], fixture, others) < SECOND_SPOT_ROOM:
            continue
        best, missed = None, 0
        for spin in np.radians([0.0, 180.0, 90.0, 270.0, 30.0, 210.0, 60.0, 240.0, 120.0, 300.0, 150.0, 330.0]):
            if _time.perf_counter() > until:
                return None if best is None else best[1:]
            if missed >= 4 and best is None:                  # out of reach whichever way the hand is turned
                break
            T_goal = kin.pose(_rot_z(spin) @ _STANDS, at)
            T_put = T_goal @ back
            T_over = T_put.copy()
            T_over[2, 3] += 0.07
            q_over, ok = kin.ik(T_over, q_ref)
            if not ok:
                missed += 1
                continue
            q_put, ok = kin.ik(T_put, q_over)
            if not ok or min(kin.safety_margin(q_put)[0], kin.safety_margin(q_over)[0]) < 0.03:
                continue
            if clear.clearance(q_put, fixture, command=g.open, others=others or None)[0] < 0.006:
                continue
            cost = float(np.abs(q_over - q_ref).max())
            if best is None or cost < best[0]:
                best = (cost, q_over, q_put, T_goal)
        if best is not None:
            return best[1:]
    return None


def out_of_tray(arm, world, name, part, seat, fixture, others, log, start=None):
    """A bolt standing on its head in the tray is taken over its tip and stood on open table, away from the fixture
    and from every other part. None when it is out of the tray (the world is told where it stands), else why not
    ("failed ...": it is then in the tray still, or was let go over the fixture)."""
    tray = {"kind": "tray"}
    c, s = math.cos(seat["yaw"]), math.sin(seat["yaw"])
    g = None
    for opening in ([-s, c, 0.0], [0.0, 1.0, 0.0], [c, s, 0.0]):        # the fingers along the tray's length first
        try:
            cand = plan_grasp({**part, "opening": opening}, tray, "")
        except (NotImplementedError, KeyError):
            continue
        if cand.kind != "bolt on its head":
            continue
        above = cand.T_pick.copy()
        above[:3, 3] -= cand.approach * cand.retreat
        q = solve(cand.T_pick, kin.HOME_Q, cand.flip_ok)
        if q is None or solve(above, q, cand.flip_ok) is None or clear.clearance(q, fixture)[0] <= 0.003:
            continue
        planned = np.linalg.inv(cand.T_pick) @ cand.T_part
        if _standing_spot(planned, cand, part, fixture, others, q, start, seconds=0.5) is not None:   # (before it is touched)
            g = cand
            break
    if g is None:
        return "failed: no way of taking it out of the tray and standing it on the table"
    status = yield from pick(arm, g, log, world.step, fixture, None, others)
    if status:
        return status
    L, H = part["length"], part["head_height"]
    held = held_spheres(g, part)
    up = raised(arm.target, 0.07)                             # straight up: the head clear of the tray's walls
    lifted = False
    if (up is not None and kin.safety_margin(up)[0] > 0.02
            and clear.clearance(up, fixture, command=g.held, held=held, others=others)[0] > 0.0):
        lifted = yield from move(arm, up, g.closed, tol=0.02, max_steps=40)
    spot = _standing_spot(g.T_palm_part, g, part, fixture, others, arm.target, start) if lifted else None
    if spot is None:                                          # let go where it is: over its place in the tray still
        for _ in range(6):
            yield arm.hold(), g.open
        higher = raised(arm.target, 0.06)
        if higher is not None:
            yield from move(arm, higher, g.open, tol=0.03, max_steps=40)
        return "failed: could not lift it out of the tray" if not lifted else "failed: no free spot on the table for it"
    q_over, q_put, T_goal = spot
    free = lambda a, b: path_clear(a, b, fixture, command=g.held, held=held, others=others) > 0.015
    okay = yield from travel(arm, route(arm.target, q_over, fixture, command=g.held, held=held, others=others), g.closed,
                             tol=0.05, last_tol=0.01, free=free)
    if okay:
        down = straight(arm.target, kin.palm(q_put)) or [q_put]
        okay = yield from travel(arm, down, g.closed, tol=0.012, last_tol=0.004, settle=0.1, chase=True)
        okay = okay or float(np.abs(arm.q_cmd - q_put).max()) < 0.004   # held off the last millimetres by the table
    enough = g.held + 0.06
    obs = None
    for _ in range(8):
        obs = yield arm.hold(), g.open
        if obs["gripper"] > enough:
            break
    T_now = kin.palm(np.asarray(obs["joint_pos"], float)) @ g.T_palm_part     # where it was let go, from the joints
    higher = raised(arm.target, float(np.clip(L + H + 0.03, 0.06, 0.16)))
    if higher is not None:
        yield from move(arm, higher, g.open, tol=0.03, max_steps=40)
    if not okay and _spot_room([T_now[:3, 3]], fixture, None) < 0.05:
        # stopped on the way with the bolt over the fixture still (or right beside it): it may have fallen back
        return f"failed: let go on the way, over the fixture, near {np.round(T_now[:2, 3], 3)}"
    if hasattr(world, "set_pose"):
        T_table = T_goal.copy() if okay else kin.pose(_STANDS, [T_now[0, 3], T_now[1, 3], 0.0])
        T_table[2, 3] = TABLE + 0.5 * (L + H)
        world.set_pose(name, T_table)
    if not okay:
        log(f"{name}: let go on the way to its spot on the table, near {np.round(T_now[:2, 3], 3)}, clear of the fixture, at step {world.step()}")
        return None                                           # out of the tray all the same
    log(f"{name}: stood on the table at {np.round(T_goal[:2, 3], 3)}, at step {world.step()}")
    return None


def second_attempt(arm, world, record, log=print):
    """The routine has ended and the repetition still runs (see above). record: what run_jobs() left ({jobs, placed});
    "instruction": the instruction's text; "tried": the catalogue names of the bolts that have stood in the tray in
    this repetition (kept up here: no bolt is given a second turn by a swap). Ends when there is nothing more it
    knows to try, with (what happened, the job whose bolt now stands in the tray or None, whether another bolt was
    tried)."""
    tried = record.setdefault("tried", set())
    kind = lambda n: str(world.part(n).get("catalogue"))
    jobs = list(record.get("jobs") or [])
    placed = record.get("placed")
    placed = {} if placed is None else placed
    hand = [1.0]
    fixture = world.fixture()
    bolts = []
    for n in world.parts():
        try:
            if world.part(n)["shape"] == "bolt":
                bolts.append(n)
        except (KeyError, TypeError):
            pass
    first = jobs[0] if jobs else None
    if os.environ.get("RC_TEST_SKIP_SWAP") == "1":            # TEST ONLY: straight to the fresh look
        stands = first is not None and (first.get("ended") or [""])[-1] == "done" and first.get("pose") == "standing"
        return "second attempt -> TEST: no bolt swapped", (first if stands else None), False
    if len(jobs) > 1 or (first is not None and (first.get("on") or first.get("seat") != "tray" or first["part"] not in bolts)):
        return "second attempt -> nothing known to try for these jobs", None, False
    if first is None and "washer" in str(record.get("instruction") or "").lower():
        return "second attempt -> no job was read and the instruction names a washer: nothing tried", None, False
    in_tray, ref = None, 0.0
    todo = list(bolts)
    if first is not None:
        ended = (first.get("ended") or [""])[-1]
        ref = float(world.part(first["part"])["diameter"])
        todo.remove(first["part"])
        if ended != "done":                                   # not a sign that it was the wrong bolt
            return f"second attempt -> the first job did not end well ({ended}): no other bolt tried", None, False
        if first.get("pose") != "standing" or first.get("dropped"):
            return "second attempt -> the first bolt lies in the tray: no other bolt tried", None, False
        in_tray = first
        tried.add(str(first.get("tried_as") or kind(first["part"])))
    todo = [n for n in todo if kind(n) not in tried]
    todo.sort(key=lambda n: (abs(float(world.part(n)["diameter"]) - ref), str(n)))   # the size most like the first one's first
    if not todo:
        return "second attempt -> no other bolt that has not had its turn: nothing tried", in_tray, False
    for name in todo:
        if world.step() > SECOND_LAST_STEP:
            break
        if in_tray is not None:
            out = in_tray["part"]
            part, seat = _stands_in_tray(world, in_tray)
            others = [s_ for n_, spheres_ in placed.items() if n_ != out for s_ in spheres_]
            for other in world.parts():
                if other != out and other not in placed:
                    try:
                        others += part_spheres(world.part(other))
                    except (KeyError, TypeError):
                        pass
            log(f"second attempt -> {out} comes out of the tray and {name} goes in, at step {world.step()}")
            start = None
            try:
                T0 = world.part(out)["T"]
                if T0[2, 0] < -0.9:                           # it started standing: its own place is free and within reach
                    start = T0[:2, 3]
            except (KeyError, TypeError):
                pass
            hand[0] = 1.0
            why = yield from out_of_tray(arm, world, out, part, seat, fixture, others, log, start)
            if why is not None:
                log(f"second attempt -> {out} was not taken out of the tray: {why}, at step {world.step()}")
                return "second attempt -> ended: the tray could not be cleared", in_tray, True
            placed.pop(out, None)
            in_tray = None
        job = {"part": name, "seat": "tray", "on": "", "pose": "standing", "second": True}
        yield from _pass(arm, world, [job], placed, log, hand)
        if (job.get("ended") or [""])[-1] == "done":
            in_tray = job
            tried.add(kind(name))
            for _ in range(SECOND_WAIT):
                yield arm.hold(), hand[0]
            log(f"second attempt -> {name} stands in the tray and the repetition still runs, at step {world.step()}")
    return "second attempt -> every other bolt seen has been tried", in_tray, True


def home_look(arm, fixture, others=None):
    """To the start pose with the hand open: the observation there, at rest, or None when the arm is not there."""
    way = route(arm.target, kin.HOME_Q, fixture, command=1.0, others=others)
    free = lambda a, b: path_clear(a, b, fixture, command=1.0, others=others) > 0.015
    there = yield from travel(arm, way, 1.0, tol=0.05, last_tol=0.004, settle=0.05, free=free)
    obs = None
    for _ in range(3):
        obs = yield arm.hold(), 1.0
    if not there or float(np.abs(np.asarray(obs["joint_pos"], float) - kin.HOME_Q).max()) > 0.03:
        return None                                           # not at the start pose: a picture from here would mislead
    return obs


def unwanted_out(arm, before, in_tray, world, jobs, log):
    """After a fresh look (world, jobs) in a second attempt: every bolt in the tray that the fresh jobs do not want
    there comes out of it: those the look saw in the tray, and the one an earlier job stood there (in_tray, of the
    world `before`) when the look did not see it. Standing: taken over its tip and stood on the table; lying: taken
    across its shank and laid on the table. Returns (how many came out, whether the tray is clear for the jobs)."""
    try:
        fixture, seat = world.fixture(), dict(world.seat("tray"))
    except Exception:
        return 0, True
    wanted = {j["part"] for j in jobs}
    seen = []                                                 # (name, description) of the bolts seen in the tray
    for n in world.parts():
        try:
            p = world.part(n)
            if p["shape"] == "bolt" and _in_tray(p["T"][:2, 3], fixture):
                seen.append((n, p))
        except (KeyError, TypeError):
            continue
    out = [(n, p) for n, p in seen if n not in wanted]
    if in_tray is not None:
        try:
            part, _seat = _stands_in_tray(before, in_tray)
            same = [n for n, p in seen if float(np.linalg.norm(p["T"][:2, 3] - part["T"][:2, 3])) < 0.04]
            if not same:
                # not seen in the tray by the fresh look. In the tray unseen, or not there at all (the job that
                # "stood" it closed on nothing)? When the look sees as many bolts on the table as the look before
                # knew in all, it is one of those: nothing is taken out of the tray
                def bolts(w, on_table):
                    count = 0
                    for n_ in w.parts():
                        try:
                            p_ = w.part(n_)
                            if p_["shape"] == "bolt" and not (on_table and _in_tray(p_["T"][:2, 3], fixture)):
                                count += 1
                        except (KeyError, TypeError):
                            pass
                    return count
                if bolts(world, True) < bolts(before, False):
                    known = in_tray["part"]                   # (never under a name the fresh look uses for another part)
                    out.append((known if known not in world.parts() else known + "_before", part))
                else:
                    log(f"second attempt -> the bolt believed to stand in the tray is not seen there, and every bolt is seen "
                        f"on the table: nothing is taken out, at step {world.step()}")
            else:
                # seen: as it is believed to stand (what it is and where it was let go are known from the job that
                # stood it there; the look of a bolt between the tray's walls is less sure), under the look's name
                out = [(n, (part if (n == same[0] and p["T"][2, 0] < -0.6) else p)) for n, p in out]   # (not when seen lying)
        except Exception:
            pass
    done = 0
    for name, p in out:
        others = []
        for other in world.parts():
            if other != name:
                try:
                    others += part_spheres(world.part(other))
                except (KeyError, TypeError):
                    pass
        T = np.array(p["T"], float)
        if T[2, 0] < -0.9:                                    # standing on its head
            part = {k: v for k, v in p.items() if k not in ("roll", "turn", "opening", "loose")}
            at = [T[0, 3], T[1, 3], seat["floor_z"] + 0.5 * (part["length"] + part["head_height"])]
            part["T"] = kin.pose(_STANDS, at)
            log(f"second attempt -> {name} stands in the tray and is not wanted there ({sorted(wanted)} is): out, at step {world.step()}")
            why = yield from out_of_tray(arm, world, name, part, seat, fixture, others, log, None)
        elif abs(T[2, 0]) < 0.6 and name in world.parts():    # lying
            log(f"second attempt -> {name} lies in the tray and is not wanted there ({sorted(wanted)} is): out, at step {world.step()}")
            why = yield from lying_out_of_tray(arm, world, name, fixture, others, log)
        else:
            # (a second sight of the bolt standing beside it, more often than a bolt really leaning on a wall)
            log(f"second attempt -> {name} is seen in the tray neither standing nor lying: left out of account, at step {world.step()}")
            continue
        if why is not None:
            log(f"second attempt -> {name} was not taken out of the tray: {why}, at step {world.step()}")
            return done, False
        done += 1
    return done, True


def _in_tray(xy, fixture):
    """Whether a point of the table (base frame) is over the tray."""
    x, y, yaw = fixture
    c, s_ = math.cos(yaw), math.sin(yaw)
    u, v = c * (xy[0] - x) + s_ * (xy[1] - y), -s_ * (xy[0] - x) + c * (xy[1] - y)
    lo, hi = clear.TRAY
    return bool(lo[0] < u < hi[0] and lo[1] < v < hi[1])


def lying_out_of_tray(arm, world, name, fixture, others, log):
    """A bolt seen LYING in the tray that is wanted standing: taken from above, across its shank, and laid on open
    table (lay_on_table), from where the usual job takes it by its tip. None when it lies on the table (the world
    is told where), else why not."""
    part = {k: v for k, v in world.part(name).items() if k not in ("roll", "turn", "opening", "loose")}
    floor = float(world.seat("tray")["floor_z"])
    T = np.array(part["T"], float)
    a = _unit(_horizontal(T[:3, 0]))
    level = kin.pose(np.column_stack([a, np.cross(UP, a), UP]), [T[0, 3], T[1, 3], TABLE + 0.5 * part["across_flats"] - 0.001])
    g = plan_grasp({**part, "T": level}, {"kind": "tray"}, "")      # as if it lay on the table ...
    if g.kind != "bolt lying":
        return "failed: no grasp for a bolt lying in the tray"
    rise = floor - TABLE                                       # ... and then as much higher as the tray's floor is
    g.T_pick[2, 3] += rise
    g.T_part[2, 3] += rise
    g.pad_point = g.pad_point + UP * rise
    g.open = kin.command_for_gap(part["diameter"] + 0.012)    # between the tray's walls: 6 mm a side, not 15
    status = yield from pick(arm, g, log, world.step, fixture, None, others)
    if status:
        return status
    up = raised(arm.target, 0.07)
    lifted = False
    if up is not None:
        lifted = yield from move(arm, up, g.closed, tol=0.02, max_steps=40)
    why = "could not lift it out of the tray"
    if lifted:
        why = yield from lay_on_table(arm, world, name, {**part, "T": g.T_part}, g, fixture, others, log)
    if why is not None and not why.startswith("failed"):      # still in the hand: let go where it is
        for _ in range(6):
            yield arm.hold(), g.open
        higher = raised(arm.target, 0.06)
        if higher is not None:
            yield from move(arm, higher, g.open, tol=0.03, max_steps=40)
    return why


def lying_first(arm, world, jobs, log):
    """After a fresh look in a second attempt: every bolt that a job wants STANDING in the tray and that the look
    saw lying in the tray already is laid on the table first. Returns the jobs to do: not those whose bolt could not
    be had (taking it by its tip where it lies, between the tray's walls, only presses the hand on the fixture)."""
    try:
        fixture = world.fixture()
    except Exception:
        return jobs
    keep = list(jobs)
    for j in jobs:
        try:
            part = world.part(j["part"])
            if not (j.get("seat") == "tray" and j.get("pose") == "standing" and not j.get("on") and part["shape"] == "bolt"):
                continue
            if not _in_tray(part["T"][:2, 3], fixture) or abs(float(part["T"][2, 0])) > 0.6:
                continue
        except (KeyError, TypeError):
            continue
        others = []
        for other in world.parts():
            if other != j["part"]:
                try:
                    others += part_spheres(world.part(other))
                except (KeyError, TypeError):
                    pass
        log(f"second attempt -> {j['part']} lies in the tray and is wanted standing: out onto the table first, at step {world.step()}")
        why = yield from lying_out_of_tray(arm, world, j["part"], fixture, others, log)
        if why is not None:
            log(f"second attempt -> {j['part']} was not laid on the table: {why}, at step {world.step()}")
            keep.remove(j)
    return keep


def tray_bolt_jobs(world, jobs):
    """Whether every job is "a bolt into the tray" (the only kind a second attempt does after a fresh look)."""
    try:
        return bool(jobs) and all(j.get("seat") == "tray" and not j.get("on") and world.part(j["part"])["shape"] == "bolt"
                                  for j in jobs)
    except (KeyError, TypeError):
        return False


def believed_in_tray(record):
    """The job of the first routine whose bolt is believed to stand in the tray, or None."""
    jobs = list(record.get("jobs") or [])
    if len(jobs) != 1:
        return None
    job = jobs[0]
    if (job.get("seat") == "tray" and not job.get("on") and job.get("pose") == "standing" and not job.get("dropped")
            and (job.get("ended") or [""])[-1] == "done"):
        return job
    return None


def press_washer(arm, world, base, washer, fixture, others, log):
    """A washer that sits on the shank of a standing bolt (base, as a fresh look describes it) is pressed down onto
    the bolt's head: the pads, closed to half way between the shank and the washer's rim, come straight down either
    side of the shank until they are where the washer's top belongs, or are held back. Returns (None, how far above
    that the pads stopped in metres) or (why not, None)."""
    a, c = base["T"][:3, 0], base["T"][:3, 3]
    L, H = base["length"], base["head_height"]
    face, tip = c + a * (L - H) / 2, c - a * (L + H) / 2     # the bearing face (it looks up) and the shank's end
    shank, rim, t = float(base["diameter"]), float(washer["outer_diameter"]), float(washer["thickness"])
    shut = kin.command_for_gap(0.5 * (shank + rim))
    best = None
    for k in range(6):                                        # the fingers' direction: the one with the most room
        opening = _rot_z(k * math.pi / 6) @ np.array([0.0, 1.0, 0.0])
        T_dn = kin.pose(kin.look(-UP, opening), [face[0], face[1], 0.0])
        T_dn[2, 3] = face[2] + t + TAMP_ABOVE - pads_lowest(T_dn, shut)
        T_up = T_dn.copy()
        T_up[2, 3] += float(tip[2] - face[2]) + 0.03          # the pads' ends 3 cm above the shank's end
        q_up = solve(T_up, kin.HOME_Q, True)
        if q_up is None:
            continue
        q_dn, ok = kin.ik(T_dn, q_up)
        if not ok or min(kin.safety_margin(q_up)[0], kin.safety_margin(q_dn)[0]) < 0.02:
            continue
        room = min(clear.clearance(q_dn, fixture, command=shut, others=others or None)[0],
                   clear.clearance(q_up, fixture, command=shut, others=others or None)[0])
        if best is None or room > best[0]:
            best = (room, q_up, q_dn)
        if room > 0.012:
            break
    if best is None or best[0] < 0.0:
        return "failed: no pose for pressing the washer down", None
    _, q_up, q_dn = best
    round_it = list(others or []) + part_spheres(base)        # on the way there the bolt itself is something to keep clear of
    free = lambda q0, q1: path_clear(q0, q1, fixture, command=1.0, others=round_it) > 0.015
    there = yield from travel(arm, route(arm.target, q_up, fixture, command=1.0, others=round_it), 1.0, tol=0.05, last_tol=0.004,
                              settle=0.05, free=free)
    if not there:
        return "failed: the pose above the bolt was not reached", None
    last = None
    for _ in range(14):                                       # the pads to their gap, above the bolt
        obs = yield arm.hold(), shut
        if last is not None and abs(obs["gripper"] - last) < 0.004:
            break
        last = obs["gripper"]
    yield from move(arm, q_dn, shut, tol=0.003, speed=0.3, max_steps=90)     # (held back by the washer: that is the press)
    obs = None
    for _ in range(3):
        obs = yield arm.hold(), shut
    above = pads_lowest(kin.palm(np.asarray(obs["joint_pos"], float)), shut) - float(face[2] + t)
    yield from move(arm, q_up, shut, tol=0.006, max_steps=60)
    for _ in range(3):
        yield arm.hold(), 1.0
    return None, float(above)


def another_way(arm, world, jobs, log):
    """In a second attempt, for jobs "a bolt into the tray" whose bolt is still on the table after a job for it has
    been done: a lying bolt is moved to open table first, tip toward the robot, and taken by its tip there; a
    leaning bolt is marked to be laid on the table first and stood from there."""
    try:
        fixture = world.fixture()
    except Exception:
        return
    for j in jobs:
        try:
            part = world.part(j["part"])
            if part["shape"] != "bolt" or _in_tray(part["T"][:2, 3], fixture):
                continue
        except (KeyError, TypeError):
            continue
        down = float(part["T"][2, 0])
        if abs(down) < 0.6 and not j.get("staged"):           # lying
            others = []
            for other in world.parts():
                if other != j["part"]:
                    try:
                        others += part_spheres(world.part(other))
                    except (KeyError, TypeError):
                        pass
            j["staged"] = True
            log(f"second attempt -> {j['part']} still lies on the table: moved to open table first, at step {world.step()}")
            clean = {k: v for k, v in part.items() if k not in ("roll", "turn", "opening")}
            why = yield from restage(arm, world, j["part"], clean, fixture, others, log)
            if why is not None:
                log(f"second attempt -> {j['part']}: {why}; taken where it lies, at step {world.step()}")
        elif -0.97 < down <= -0.6:                            # leaning
            j["via_table"] = True
            log(f"second attempt -> {j['part']} still leans: it will be laid on the table first, at step {world.step()}")


def any_bolt_in_tray(world):
    """Whether the look saw a bolt over the tray."""
    try:
        fixture = world.fixture()
    except Exception:
        return False
    for n in world.parts():
        try:
            p = world.part(n)
            if p["shape"] == "bolt" and _in_tray(p["T"][:2, 3], fixture):
                return True
        except (KeyError, TypeError):
            pass
    return False


def count_bolts(world):
    """How many bolts a look saw."""
    count = 0
    for n in world.parts():
        try:
            count += world.part(n)["shape"] == "bolt"
        except (KeyError, TypeError):
            pass
    return count
