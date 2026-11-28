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

import numpy as np

from . import clear
from . import kin

TABLE = kin.TABLE_Z
BLOCK_TOP = TABLE + 0.115      # the fixture's raised block
PAD_CLEAR = 0.003              # how far the pads' ends stay above the table when picking from it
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
        lean = math.radians(50.0)
        approach = _unit(_horizontal(a) * math.cos(lean) - UP * math.sin(lean))
        opening = np.cross(UP, a)
        if float(np.cross(opening, approach) @ UP) > 0:      # palm x = opening x approach; the camera is on -x: keep it up
            opening = -opening
        on_axis = c + a * (-(L + H) / 2 + 0.024)             # 24 mm from the tip
        p = on_axis - approach * (kin.PAD_HALF_LEN - 0.014)  # the shank near the pads' ends
        return Grasp(approach, opening, p, d, T, kind="bolt lying, by the tip", retreat=0.06, flip_ok=False)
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
            return Grasp(-UP, np.cross(UP, a), p, d, T, kind="bolt lying", flip_ok=to_tray)
        if a[2] < 0 and tilt > 12.0:                   # leaning on its head: from the open side, across the shank, camera up
            side = _unit(np.cross(a, UP))              # horizontal, along the wall it leans on
            n = _unit(np.cross(side, a))               # perpendicular to the bolt in its own vertical plane
            if n[2] > 0:
                n = -n                                 # pointing down, toward the wall
            p = c + a * (0.0 if to_tray else for_hole) - n * 0.010    # the shank sits in the outer half of the pads
            return Grasp(n, np.cross(n, a), p, d, T, kind="bolt leaning", retreat=0.07, flip_ok=False)
        if a[2] < 0 and to_tray:                       # standing on its head, for the tray: along its own axis, over the tip
            x_end = (L - H) / 2 - 0.008                # the pads' ends stop 8 mm short of the head
            p = c + a * (x_end - kin.PAD_HALF_LEN)
            return Grasp(a, [0.0, 1.0, 0.0], p, d, T, kind="bolt on its head", retreat=x_end + (L + H) / 2 + 0.02)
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
        bottom = c[2] - 0.5 * part["thickness"]
        low = 0.0008 if shape == "washer" else PAD_CLEAR             # a washer is 2.5-5 mm thick: the pads go right down to the table
        ends = TABLE + low
        if seat["kind"] == "hex_pocket":               # held by its upper part, so that it can be set on the pocket's floor
            ends = bottom + (seat["top_z"] - seat["floor_z"]) + 0.003
        p = np.array([c[0], c[1], ends + kin.PAD_HALF_LEN])
        return Grasp(-UP, opening, p, width, T, kind=f"{shape} flat", table_clear=low)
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
                       path_clear(q_from, a, fixture, 3, command, held) + 0.006,
                       (path_clear(b, q_to, fixture, 3, command, held, others) + 0.004) if h_to else 1.0)
            way = [a, q_to] if h_to == 0.0 else [a, b, q_to]
            if free > margin:
                return way
            if best is None or free > best[0]:
                best = (free, way)
    return best[1] if best else [q_to]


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


def move(arm, q_goal, grip, tol=0.004, settle=0.0, speed=1.0, max_steps=120):
    """Drive to q_goal; done when the measured joints are within tol (and slower than `settle` rad/s if given).
    False when it did not get there: out of steps, or blocked (the target has arrived, the joints have stopped
    and are still off)."""
    stuck = 0
    for _ in range(max_steps):
        obs = yield arm.toward(q_goal, speed), grip
        q, qd = obs["joint_pos"], obs["joint_vel"]
        if np.abs(q - q_goal).max() < tol and (not settle or np.abs(qd).max() < settle):
            return True
        arrived = np.abs(arm.q_cmd - q_goal).max() < 0.002
        stuck = stuck + 1 if arrived and np.abs(qd).max() < 0.02 else 0
        if stuck >= 5:
            return False
    return False


def straight(q_from, T_to, step=0.012):
    """Joint waypoints that take the palm from where q_from has it to T_to along a straight line in space, with
    T_to's orientation; None when a point on the line is out of reach."""
    start = kin.palm(q_from)[:3, 3]
    span = T_to[:3, 3] - start
    n = max(1, int(math.ceil(float(np.linalg.norm(span)) / step)))
    out, q = [], np.array(q_from, float)
    for i in range(1, n + 1):
        T = T_to.copy()
        T[:3, 3] = start + span * (i / n)
        q, ok = kin.ik(T, q)
        if not ok:
            return None
        out.append(q)
    return out


def travel(arm, waypoints, grip, tol=0.05, last_tol=None, settle=0.0, chase=False):
    """Through the waypoints without stopping, arriving at the last one within last_tol. chase: the inner waypoints
    are only steered through (the commanded target visits each, the arm follows behind): for points on one line."""
    for i, q in enumerate(waypoints):
        last = i == len(waypoints) - 1
        if chase and not last:
            for _ in range(40):
                if float(np.abs(arm.target - q).max()) < 1e-6:
                    break
                yield arm.toward(q), grip
            continue
        ok = yield from move(arm, q, grip, tol=(last_tol or tol) if last else tol, settle=settle if last else 0.0)
        if not ok:
            return False
    return True


def pick(arm, g, log, step, fixture=None, relook=None, others=None):
    """To the part with the pads pre-shaped, close, and note where the part sits in the hand.
    relook(obs) -> a better Grasp or None: asked once, with the hand at rest above the part (a second look)."""
    above = g.T_pick.copy()
    above[:3, 3] -= g.approach * g.retreat
    q_above = solve(above, arm.target, g.flip_ok)
    q_pick = None if q_above is None else solve(g.T_pick, q_above, g.flip_ok)
    if q_pick is None:
        return "failed: the grasp is out of reach"
    way = route(arm.target, q_above, fixture, command=g.open, others=others)
    if relook is None:
        ok = yield from travel(arm, way, g.open, tol=0.05)
    else:
        ok = yield from travel(arm, way, g.open, tol=0.05, last_tol=0.004, settle=0.06)
        obs = yield arm.hold(), g.open                    # one more step so that the picture is of the hand at rest
        better = relook(obs) if ok else None
        if better is not None:
            q_new = solve(better.T_pick, arm.target, better.flip_ok)
            if q_new is not None:
                g.__dict__.update(better.__dict__)
                q_pick = q_new
                log(f"second look used at step {step()}")
    if ok:
        down = straight(arm.target, g.T_pick) or [q_pick]
        ok = yield from travel(arm, down, g.open, tol=0.012, last_tol=0.003, settle=0.15, chase=True)
    if not ok:
        return "failed: could not get to the part"
    last = None
    for _ in range(14):
        obs = yield arm.hold(), g.closed
        if last is not None and abs(obs["gripper"] - last) < 0.004:
            break
        last = obs["gripper"]
    g.took(kin.palm(obs["joint_pos"]))
    log(f"{g.kind}: closed at {obs['gripper']:.3f} (expected {g.held:.3f}) at step {step()}")
    return None


def release_options(g, part, seat, fixture):
    """Candidate palm poses at the moment of letting go: [(T_palm, how far above it to arrive first)]."""
    kind = seat["kind"]
    c, s = math.cos(seat["yaw"]), math.sin(seat["yaw"])
    fx, fy = np.array([c, s, 0.0]), np.array([-s, c, 0.0])           # the fixture's own x and y
    centre = np.array([seat["xy"][0], seat["xy"][1], 0.0])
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
        else:                                                        # a washer or nut, flat: let go just above the walls
            for yaw in (math.atan2(fy[1], fy[0]), math.atan2(-fy[1], -fy[0])):
                T = kin.pose(_rot_z(yaw - math.pi / 2) @ down, [0.0, 0.0, 0.0])
                origin = (T @ g.T_palm_part)[:3, 3]
                T[:3, 3] = [centre[0] - origin[0], centre[1] - origin[1], 0.0]
                T[2, 3] = (top + 0.004) - pads_lowest(T, g.held)
                out.append((T, 0.0))
    elif kind == "hole_vertical" and part["shape"] == "bolt":        # head up over the hole, the shank partly in, the pads just above the block
        low_pad = g.pad_in_part[0] - kin.PAD_HALF_WIDTH              # the pads' lower edge, measured along the bolt from its origin
        tip = -(part["length"] + part["head_height"]) / 2
        ring = float(seat.get("washer", 0.0))                        # a washer already lying over the hole: stay above it
        for gap in (0.006 + ring, 0.014 + ring, 0.022 + ring):       # pads this far above the block; higher only if the shank still starts inside the mouth
            if gap > 0.006 + ring and (low_pad - tip) - gap < 0.003:
                continue
            z0 = seat["top_z"] + gap - low_pad
            for spin in np.radians(np.arange(0.0, 360.0, 15.0)):
                R = _rot_z(spin) @ np.column_stack([UP, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # bolt x up
                out.append((g.palm_for(kin.pose(R, centre + UP * z0)), 0.04, 0.3 * (gap - ring - 0.006) / 0.016))
    elif kind in ("hole_vertical", "on_bolt") and part["shape"] == "washer":   # flat over a hole, or over a standing bolt down onto its head
        t = part["thickness"]
        rise = (seat["shank_top"] - seat["top_z"] + 0.075) if kind == "on_bolt" else 0.03
        for spin in np.radians(np.arange(0.0, 360.0, 45.0)):
            T_goal = kin.pose(_rot_z(spin) @ g.T_part[:3, :3], centre + UP * (seat["top_z"] + t / 2 + 0.0008))
            out.append((g.palm_for(T_goal), rise))
    elif kind == "hex_pocket" and part["shape"] == "nut":            # flats to the pocket's, set down on its floor
        yaw0 = seat["flat_normal_yaw"] - math.pi / 2 + math.pi / 6
        flip = g.up_sign < 0                                         # which face of the nut ends up on top (a nut is the same either way)
        for k in range(6):
            yaw = yaw0 + k * math.pi / 3
            R = _rot_z(yaw) if not flip else _rot_z(yaw) @ np.diag([1.0, -1.0, -1.0])
            out.append((g.palm_for(kin.pose(R, centre + UP * (seat["floor_z"] + 0.5 * part["thickness"] + 0.0008))), 0.03))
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


def place(arm, g, part, seat, fixture, log, step, others=None):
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
    best = None
    for T_release, pre, *extra in options:
        T_over = T_release.copy()
        T_over[2, 3] = max(T_release[2, 3], need) if tray else T_release[2, 3] + pre
        for seed in (_seeds(arm.target) if not tray else [arm.target]):
            q_over, ok = kin.ik(T_over, seed)
            if not ok:
                continue
            q_rel, ok = kin.ik(T_release, q_over)
            if not ok:
                continue
            free = clear.clearance(q_rel, fixture)[0]
            trip = float(np.abs(q_over - arm.target).max() + np.abs(q_rel - q_over).max())
            cost = trip + (extra[0] if extra else 0.0) + (0.0 if free > 0.012 else 10.0 + 100.0 * (0.012 - free))
            if best is None or cost < best[0]:
                best = (cost, q_over, q_rel, free, trip)
    if best is None:
        return "failed: the seat is out of reach"
    _, q_over, q_rel, free, trip = best
    way = route(arm.target, q_over, fixture, command=g.held, held=held, others=others)
    log(f"place: clearance at the seat {free * 1000:.0f} mm, joint travel {trip:.2f} rad, {len(way)} leg(s)")
    ok = yield from travel(arm, way, g.closed, tol=0.06, last_tol=0.05 if tray else 0.01)
    if ok:
        T_release = kin.palm(q_rel)
        down = [q_rel] if tray else (straight(arm.target, T_release) or [q_rel])
        q_rel = down[-1]
        ok = yield from travel(arm, down, g.closed, tol=0.012, last_tol=0.006 if tray else 0.0008, settle=0.3 if tray else 0.03, chase=True)
        # held off the last fraction of a millimetre by the part touching its seat: that is arrival, not failure
        ok = ok or float(np.abs(arm.q_cmd - q_rel).max()) < 0.002
    if not ok:
        return "failed: could not get to the seat"
    log(f"at the seat: step {step()}")
    # let go. In the tray a small opening is enough. At a hole or pocket open wide: a bolt that hangs a little askew
    # must not be left leaning on a pad (it wedged there, between pad and hole, and never dropped in)
    g.open = g.open if tray else 1.0
    for _ in range(6):
        obs = yield arm.hold(), g.open
        if obs["gripper"] > g.held + (0.06 if tray else 0.16):
            break
    g.q_retreat = q_over
    return None


def _seat_for(world, job):
    """The seat a job ends in, as a dict; a washer going over a standing bolt gets a seat made of that bolt."""
    if job["seat"]:
        seat = dict(world.seat(job["seat"]))
        if job.get("on"):                                     # a bolt through a washer that lies over the hole
            seat["washer"] = world.part(job["on"])["thickness"]
        if job.get("pose"):
            seat["pose"] = job["pose"]
        return seat
    base = world.part(job["on"])                              # a bolt standing on its head: its bearing face looks up
    a, c = base["T"][:3, 0], base["T"][:3, 3]
    L, H = base["length"], base["head_height"]
    face, tip = c + a * (L - H) / 2, c - a * (L + H) / 2
    return {"kind": "on_bolt", "xy": np.array(face[:2]), "top_z": float(face[2]), "floor_z": float(face[2]), "yaw": 0.0,
            "shank_top": float(tip[2]), "half": np.zeros(2), "diameter": base["diameter"]}


def run_jobs(arm, world, jobs, log=print):
    """jobs: [{part, seat, on, pose}] (or (part, seat) pairs) in order. A job that cannot be planned is skipped; one
    that fails lets go and the next is tried. After the last one the hand stays open and still: the simulator ends
    the repetition when the parts have been at rest for six steps."""
    grip = 1.0
    placed = {}
    jobs = [j if isinstance(j, dict) else {"part": j[0], "seat": j[1], "on": "", "pose": ""} for j in jobs]
    for i, job in enumerate(jobs):
        name, label = job["part"], job["seat"] or f"on {job.get('on')}"
        try:
            part, seat, fixture = world.part(name), _seat_for(world, job), world.fixture()
            g = plan_grasp(part, seat, job.get("pose") or "", fixture)
        except (NotImplementedError, KeyError) as exc:
            log(f"{name} -> {label}: skipped, not supported yet ({exc}) at step {world.step()}")
            continue
        grip = g.open
        relook = None
        if hasattr(world, "refine") and world.wants_second_look(part, seat):
            def relook(obs, name=name, part=part, seat=seat, job=job):
                better = world.refine(name, part, seat, obs)
                return None if better is None else plan_grasp(better, seat, job.get("pose") or "", world.fixture())
        others = []                                           # everything else on the table is in the way
        for other in (world.parts() if hasattr(world, "parts") else []):
            if other == name or other in placed:
                continue
            try:
                others += part_spheres(world.part(other))
            except (KeyError, TypeError):
                pass
        others += [s_ for n_, spheres_ in placed.items() if n_ != name and n_ != job.get("on") for s_ in spheres_]
        status = yield from pick(arm, g, log, world.step, fixture, relook, others)
        if not status:
            status = yield from place(arm, g, part, seat, fixture, log, world.step, others)
        status = status or "done"
        if status == "done":                                  # where it now is: over its seat, as an obstacle for the next job
            top = seat["top_z"] + 0.02
            placed[name] = [(float(seat["xy"][0]), float(seat["xy"][1]), float(top), 0.035)] if seat["kind"] != "tray" else []
            grip = g.open
        log(f"{name} -> {label}: {status} at step {world.step()}")
        if status != "done":
            for _ in range(4):                                # let go of whatever is in the hand, where it is
                yield arm.hold(), g.open
            continue
        if i + 1 < len(jobs) and seat["kind"] != "tray":      # back out the way we came before going for the next part
            yield from move(arm, g.q_retreat, g.open, tol=0.03)
    for _ in range(60):
        yield arm.hold(), grip
    return "done"
