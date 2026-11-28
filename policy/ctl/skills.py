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

    def __init__(self, approach, opening, pad_point, width, T_part, kind="", retreat=0.05, flip_ok=True):
        self.approach, self.opening, self.pad_point = _unit(approach), _unit(opening), np.asarray(pad_point, float)
        self.width, self.kind, self.retreat, self.flip_ok = float(width), kind, float(retreat), flip_ok
        self.closed = kin.command_for_gap(max(0.0, self.width - 0.004))        # squeezes: asks for 4 mm less than the part
        self.held = kin.command_for_gap(self.width)                            # where the pads actually stop
        self.open = kin.command_for_gap(self.width + 0.030)                    # pre-shape and release: 15 mm a side
        self.T_pick = kin.pose(kin.look(self.approach, self.opening), self.pad_point - self.approach * kin.pad_centre_reach(self.held))
        short = TABLE + PAD_CLEAR - pads_lowest(self.T_pick, self.held)        # pads below the allowed height: back off along the approach
        if short > 0 and self.approach[2] < -0.2:
            self.T_pick[:3, 3] -= self.approach * (short / -self.approach[2])
        self.T_part = np.array(T_part, float)

    def took(self, T_palm):
        """Call when the pads have closed: remembers the part's pose in the palm frame from the palm's real pose."""
        self.T_palm_part = np.linalg.inv(T_palm) @ self.T_part
        self.T_palm_part[1, 3] = 0.0                                           # the closing pads centre the part between them
        pad = np.linalg.inv(self.T_palm_part) @ np.array([0.0, 0.0, kin.pad_centre_reach(self.held), 1.0])
        self.pad_in_part = pad[:3]                                             # the middle of the pads in the part's frame

    def palm_for(self, T_part_goal):
        return T_part_goal @ np.linalg.inv(self.T_palm_part)


def plan_grasp(part, seat):
    """Choose how to take a part from the table for a given destination."""
    T, shape = part["T"], part["shape"]
    c = T[:3, 3]
    to_tray = seat["kind"] == "tray"
    if shape == "bolt":
        a = T[:3, 0]                                   # tip -> head
        L, H, d = part["length"], part["head_height"], part["diameter"]
        near_head = (L - H) / 2 - kin.PAD_HALF_WIDTH - 0.003   # the pads just under the head: leaves the shank free to enter a hole
        tilt = math.degrees(math.acos(min(1.0, abs(a[2]))))
        if abs(a[2]) < 0.6:                            # lying: from above, across the shank; the head on the camera's side
            x_g = min(0.005, near_head) if to_tray else near_head
            p = c + a * x_g
            p[2] = TABLE + PAD_CLEAR + kin.PAD_HALF_LEN
            return Grasp(-UP, np.cross(UP, a), p, d, T, kind="bolt lying", flip_ok=to_tray)
        if a[2] < 0 and tilt > 12.0:                   # leaning on its head: from the open side, across the shank, camera up
            side = _unit(np.cross(a, UP))              # horizontal, along the wall it leans on
            n = _unit(np.cross(side, a))               # perpendicular to the bolt in its own vertical plane
            if n[2] > 0:
                n = -n                                 # pointing down, toward the wall
            p = c + a * (0.0 if to_tray else near_head) - n * 0.010   # the shank sits in the outer half of the pads
            return Grasp(n, np.cross(n, a), p, d, T, kind="bolt leaning", retreat=0.07, flip_ok=False)
        if a[2] < 0 and to_tray:                       # standing on its head, for the tray: along its own axis, over the tip
            x_end = (L - H) / 2 - 0.008                # the pads' ends stop 8 mm short of the head
            p = c + a * (x_end - kin.PAD_HALF_LEN)
            return Grasp(a, [0.0, 1.0, 0.0], p, d, T, kind="bolt on its head", retreat=x_end + (L + H) / 2 + 0.02)
        raise NotImplementedError("bolt standing, for a hole")
    axis = T[:3, 2]
    if abs(axis[2]) > 0.8:                             # a nut or washer lying flat: from above, across it
        width = part["outer_diameter"] if shape == "washer" else part["across_flats"]
        opening = _horizontal(T[:3, 0]) if shape == "nut" else np.array([0.0, 1.0, 0.0])   # a nut's flats face its own +-x
        bottom = c[2] - 0.5 * part["thickness"]
        ends = TABLE + (0.001 if shape == "washer" else PAD_CLEAR)   # a washer is 5 mm thick: the pads go right down
        if seat["kind"] == "hex_pocket":               # held by its upper part, so that it can be set on the pocket's floor
            ends = bottom + (seat["top_z"] - seat["floor_z"]) + 0.003
        p = np.array([c[0], c[1], ends + kin.PAD_HALF_LEN])
        return Grasp(-UP, opening, p, width, T, kind=f"{shape} flat")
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


def path_clear(q_from, q_to, fixture, samples=6):
    """Smallest clearance of the arm's body along the straight joint-space line."""
    return min(clear.clearance(q_from + (q_to - q_from) * u, fixture)[0] for u in np.linspace(0.0, 1.0, samples))


def move(arm, q_goal, grip, tol=0.004, settle=0.0, speed=1.0, max_steps=120):
    """Drive to q_goal; done when the measured joints are within tol (and slower than `settle` rad/s if given)."""
    for _ in range(max_steps):
        obs = yield arm.toward(q_goal, speed), grip
        q, qd = obs["joint_pos"], obs["joint_vel"]
        if np.abs(q - q_goal).max() < tol and (not settle or np.abs(qd).max() < settle):
            return True
    return False


def pick(arm, g, log, step):
    """To the part with the pads pre-shaped, close, and note where the part sits in the hand."""
    above = g.T_pick.copy()
    above[:3, 3] -= g.approach * g.retreat
    q_above = solve(above, arm.target, g.flip_ok)
    q_pick = None if q_above is None else solve(g.T_pick, q_above, g.flip_ok)
    if q_pick is None:
        return "failed: the grasp is out of reach"
    yield from move(arm, q_above, g.open, tol=0.05)
    yield from move(arm, q_pick, g.open, tol=0.003, settle=0.15)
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
    if kind == "tray":                                               # hand pointing straight down, turned about the vertical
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
        z0 = seat["top_z"] + 0.006 - low_pad
        for spin in np.radians(np.arange(0.0, 360.0, 15.0)):
            R = _rot_z(spin) @ np.column_stack([UP, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # bolt x up
            out.append((g.palm_for(kin.pose(R, centre + UP * z0)), 0.04))
    elif kind == "hex_pocket" and part["shape"] == "nut":            # flats to the pocket's, set down on its floor
        yaw0 = seat["flat_normal_yaw"] - math.pi / 2 + math.pi / 6
        flip = g.T_part[2, 2] < 0                                    # the nut may lie either face up: keep it as it is
        for k in range(6):
            yaw = yaw0 + k * math.pi / 3
            R = _rot_z(yaw) if not flip else _rot_z(yaw) @ np.diag([1.0, -1.0, -1.0])
            out.append((g.palm_for(kin.pose(R, centre + UP * (seat["floor_z"] + 0.5 * part["thickness"] + 0.0008))), 0.03))
    else:
        raise NotImplementedError(f"{part['shape']} into {kind}")
    return out


def place(arm, g, part, seat, fixture, log, step):
    """Carry the held part to its seat and let go. Chooses, among the equivalent ways of presenting the part, the
    one the arm reaches with its body clear of table and fixture and the least joint travel."""
    # straight up first, until the part and the pads clear the block
    now = kin.palm(arm.target)
    lift = now.copy()
    need = BLOCK_TOP + 0.03 + 0.07 + kin.tip_reach(g.held)             # palm height with room for what hangs below a downward hand
    lift[2, 3] = max(now[2, 3], need if now[2, 2] < -0.7 else now[2, 3] + 0.10)
    q_lift = solve(lift, arm.target, flip_ok=False)
    if q_lift is None:
        return "failed: cannot lift"
    best = None
    try:
        options = release_options(g, part, seat, fixture)
    except NotImplementedError as exc:
        return f"failed: placing not supported yet ({exc})"
    for T_release, pre in options:
        T_over = T_release.copy()
        T_over[2, 3] = max(T_release[2, 3], need) if seat["kind"] == "tray" else T_release[2, 3] + pre
        for seed in (q_lift, arm.target):
            q_over, ok = kin.ik(T_over, seed)
            if not ok:
                continue
            q_rel, ok = kin.ik(T_release, q_over)
            if not ok:
                continue
            free = min(clear.clearance(q_rel, fixture)[0], path_clear(q_lift, q_over, fixture), path_clear(q_over, q_rel, fixture, 3))
            travel = float(np.abs(q_over - q_lift).max() + np.abs(q_rel - q_over).max())
            cost = travel + (0.0 if free > 0.012 else 10.0 + 100.0 * (0.012 - free))
            if best is None or cost < best[0]:
                best = (cost, q_over, q_rel, free, travel)
    if best is None:
        return "failed: the seat is out of reach"
    _, q_over, q_rel, free, travel = best
    log(f"place: clearance {free * 1000:.0f} mm, joint travel {travel:.2f} rad")
    yield from move(arm, q_lift, g.closed, tol=0.08)
    yield from move(arm, q_over, g.closed, tol=0.05 if seat["kind"] == "tray" else 0.01)
    yield from move(arm, q_rel, g.closed, tol=0.006 if seat["kind"] == "tray" else 0.002, settle=0.3 if seat["kind"] == "tray" else 0.08)
    log(f"at the seat: step {step()}")
    for _ in range(5):                                                  # let go: the pads need about 3 steps to clear the part
        obs = yield arm.hold(), g.open
        if obs["gripper"] > g.held + 0.06:
            break
    g.q_retreat = q_over
    return None


def run_jobs(arm, world, jobs, log=print):
    """jobs: [(part name, seat id)] in order. A job that cannot be planned is skipped; one that fails lets go and
    the next is tried. After the last one the hand stays open and still: the simulator ends the repetition when
    the parts have been at rest for six steps."""
    grip = 1.0
    for i, (name, seat_id) in enumerate(jobs):
        try:
            part, seat, fixture = world.part(name), world.seat(seat_id), world.fixture()
            g = plan_grasp(part, seat)
        except (NotImplementedError, KeyError) as exc:
            log(f"{name} -> {seat_id}: skipped, not supported yet ({exc}) at step {world.step()}")
            continue
        grip = g.open
        status = yield from pick(arm, g, log, world.step)
        if not status:
            status = yield from place(arm, g, part, seat, fixture, log, world.step)
        status = status or "done"
        log(f"{name} -> {seat_id}: {status} at step {world.step()}")
        if status != "done":
            for _ in range(4):                                # let go of whatever is in the hand, where it is
                yield arm.hold(), g.open
            continue
        if i + 1 < len(jobs) and seat["kind"] != "tray":      # back out the way we came before going for the next part
            yield from move(arm, g.q_retreat, g.open, tol=0.03)
    for _ in range(60):
        yield arm.hold(), grip
    return "done"
