"""Joint-target bookkeeping and motion generation for the organisers' arm servo.

What the simulator does with an action (docs/api.md, tasks/tabletop.py `_drive`):
  target += clip(values, +-0.05)            the commanded joint target, starting at HOME_Q
  q_cmd  += A * (target - q_cmd)            A = 1 - 0.95**10 = 0.4013 per 20 Hz step (0.1 s servoj lookahead)
  the joints follow q_cmd through a stiff PD with velocity feed-forward
So the joints trail the target by about 2.5 steps of motion. `Arm` keeps its own copy of target and q_cmd (exact
as long as no step is scaled by the 1.5 m/s rule, which `Arm.step` enforces itself with a margin) and
`Arm.toward(goal)` returns the increment that moves q_cmd along the straight joint-space line to the goal as
fast as the +-0.05 rule allows while still being able to stop on it: the lead of the target over q_cmd is
built up, held and taken back, instead of waiting for an exponential tail.
"""
import numpy as np

from . import kin

A = 1.0 - 0.95 ** 10
MAX = kin.MAX_STEP
import os

TCP_LIMIT = 1.5 * 0.92   # m/s, our own margin under the simulator's 1.5
DT = 0.05
# The flange must never exceed 0.6 m/s (a protective stop ends the repetition). Inside one 50 ms step the commanded
# position moves fastest in its first 5 ms, about 1.25 times the step's average: measured on the new simulator, the
# real peak is between 1.0 and 1.2 times the target's flange speed (0.57 m/s once at a cap of 0.50). The target's
# flange speed is held to this.
FLANGE_LIMIT = float(os.environ.get("RC_FLANGE_SPEED", "0.44"))
BOX_KEEP = 0.012         # m (0.3 m per rad for the two joint ranges): a step that would go nearer a limit than this is not taken
RANGE_MARGIN = kin.JOINT_KEEP   # rad the commanded target keeps from the ends of the shoulder pan and elbow ranges


def _stop_distance(u):
    """How far q_cmd still travels after a step of size u (radians of the busiest joint) under the hardest braking."""
    total = 0.0
    while u > 1e-9:
        u = max(0.0, (1.0 - A) * u - A * MAX)
        total += u
    return total


class Arm:
    def __init__(self, q=None):
        self.target = np.array(kin.HOME_Q if q is None else q, float)
        self.q_cmd = self.target.copy()

    def sync(self, joint_pos):
        """Forget the model and trust the measured joints (use only when the arm is at rest and free)."""
        self.target = np.array(joint_pos, float)
        self.q_cmd = self.target.copy()

    def toward(self, q_goal, speed=1.0):
        """The six increments for this step: the target goes straight to q_goal at up to MAX per step, all joints
        in step. q_cmd then closes on it by 40% a step and the joints follow smoothly, without overshoot; the
        price is a tail of about 8 steps to 2 mrad after the target has arrived. (`toward_lead` is the faster,
        rougher alternative.)"""
        d = np.asarray(q_goal, float) - self.target
        m = float(np.abs(d).max())
        return self._apply(d if m <= MAX * speed else d * (MAX * speed / m))

    def toward_lead(self, q_goal, speed=1.0):
        """Like `toward`, but the target runs ahead of q_cmd and is taken back, so q_cmd itself travels at up to
        MAX per step and stops on the goal: u is how far q_cmd advances this step, in radians of the joint with
        the longest way to go; with target = q_cmd + u / A and the target changing by at most MAX, u may differ
        from A * (present lead) by at most A * MAX. The joints' own dynamics then overshoot by up to 15 mm at
        the palm after a full-speed stop, so use it for travel, not for arriving."""
        rest = np.asarray(q_goal, float) - self.q_cmd
        d_max = float(np.abs(rest).max())
        if d_max < 1e-6:
            return self._apply(np.clip(q_goal - self.target, -MAX, MAX))
        lead = self.target - self.q_cmd
        u0 = A * float(lead @ rest) / float(rest @ rest) * d_max  # the advance if the target stood still
        lo = max(0.0, u0 - A * MAX)
        hi = max(lo, min(speed * MAX, u0 + A * MAX, d_max))
        u = hi
        for _ in range(60):
            if u <= lo + 1e-12 or u + _stop_distance(u) <= d_max:
                break
            u = max(lo, u - (hi - lo) / 50.0 - 1e-7)
        want = self.q_cmd + rest * (u / d_max) / A   # the target that makes q_cmd advance by u along the line
        return self._apply(np.clip(want - self.target, -MAX, MAX))

    def hold(self):
        return self._apply(np.zeros(6))

    def _apply(self, dq):
        dq = np.clip(np.asarray(dq, float), -MAX, MAX)
        new = np.clip(self.target + dq, kin.Q_LOW, kin.Q_HIGH)
        new[0] = min(max(new[0], kin.J1_RANGE[0] + RANGE_MARGIN), kin.J1_RANGE[1] - RANGE_MARGIN)
        new[2] = min(max(new[2], kin.J3_RANGE[0] + RANGE_MARGIN), kin.J3_RANGE[1] - RANGE_MARGIN)
        dq = new - self.target
        speed = float(np.linalg.norm(kin.jacobian(new)[:3] @ dq)) / DT
        if speed > TCP_LIMIT:
            dq = dq * (TCP_LIMIT / speed)
            new = self.target + dq
        here = kin.flange(self.target)
        for _ in range(3):                                   # the flange's own speed: scale the whole step, direction kept
            went = float(np.linalg.norm(kin.flange(new) - here)) / DT
            if went <= FLANGE_LIMIT:
                break
            dq = dq * (0.98 * FLANGE_LIMIT / went)
            new = self.target + dq
        room = kin.safety_margin(new)[0]
        if room < BOX_KEEP and room < kin.safety_margin(self.target)[0]:
            dq = np.zeros(6)                                 # never toward the edge of the safety box or of a joint range
            new = self.target.copy()
        self.target = new
        self.q_cmd = self.q_cmd + A * (self.target - self.q_cmd)
        return dq

    def at(self, q_goal, tol=2e-3):
        return bool(np.abs(np.asarray(q_goal) - self.q_cmd).max() < tol)
