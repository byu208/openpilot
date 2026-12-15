"""
Maverick tune (byu208): Left Lane: Make Room For Motorcycles.

In the leftmost lane of a multilane road (California lane splitting happens between the leftmost lane and the one to
its right), shift the lane-positioning target a little further left so a motorcycle has more room on the right.

controlsd (controlsd_ext.py) runs LeftLaneBias once per modelV2 frame (20 Hz) and publishes the applied shift in
CarControlSP.params as MavLeftLaneShift (metres, >= 0). The Ford lateral (bluepilot_lateral/core/lateral_curv_ext.py)
subtracts it from the In-Lane Offset in its lane-positioning target; model y is positive to the right there, so a
smaller offset moves the truck left. Nothing else changes: no curvature, steering, panda or safety limit, no driver
monitoring. Off (or never active): the shift is exactly 0.0 and the lateral is unchanged.

Inputs are plain floats (ModelFrame), so the detector is a pure function that can be tested without the messaging
stack. Lines and edges are read at the nearest model point (x index 0), as the lane-positioning blend does.

Thresholds fitted 2026-12-15 on the rlogs of four logged drives (about 55 min of lateral-active driving; freeway and
multilane surface streets): see the constants below. The provisional values they replaced were set from the model's
geometry and sunnypilot's road-edge detector (relc.py).

Low speed (MavLeftLaneLowSpeed, default off until measured on a drive): BluePilot's lane positioning does nothing below
9 m/s, where motorcycles split lanes most (slow and stop-and-go traffic). With the switch on, detection runs down to
V_MIN_LOW, the state and the applied shift are held through stops (lane lines hidden by cars, lateral control off at
standstill) for up to STANDSTILL_HOLD_S, the exit debounce is longer below 9 m/s, and the car code adds a small,
bounded curvature correction toward the shifted target that fades out as BluePilot's own loop fades in
(bluepilot_lateral/core/maverick_low_speed.py). Off: exactly the behaviour without it.
"""
import math
from dataclasses import dataclass

# --- lane topology (fitted 2026-12-15, see above) ---
# Our own lane: the lane-positioning blend is fully on the lane lines when min(pL, pR, width tolerance) >= 0.8
# (lateral_curv_ext.py: min_laneline_confidence_bp [0.6, 0.8]; width tolerance interp(w, [3.75, 4.25], [0.81, 0.59])).
OWN_LINE_CONF_MIN = 0.8
OWN_WIDTH_RANGE = (2.4, 4.6)  # m, a plausible own lane (outside it the lines are not a lane)

# Leftmost lane: the left road edge (roadEdges[0], drawn red in the UI) is confident and lies just beyond our left
# line, and nothing that looks like a lane lies between them.
# Logged: with the edge 0-2.4 m beyond our left line, 1 - std is 0.63-0.77 at the median (p5 0.33-0.49); edges further
# out are mostly unsure (median -0.2 to 0.2). 0.5 is the valley between the two (was 0.35, relc's EDGE_PROB).
LEFT_EDGE_CONF_MIN = 0.5  # 1 - roadEdgeStds[0]
# Logged: confident left gaps form one group at 0.3-2.0 m and another from about 2.8 m (a lane to the left); 2.4 is in
# the valley between them (unchanged).
LEFT_EDGE_GAP_RANGE = (-0.5, 2.4)  # m, edge beyond our left line; a lane to the left would put it >= ~2.7 m out
LANE_SPACING_RANGE = (2.7, 4.2)  # m, spacing of a neighbouring lane's line (unchanged; bike and parking lanes log ~2.5)
# Logged: in the leftmost lane the far-right line sat at lane spacing (p5-p95 2.7-3.7 m) but with a median probability
# of only 0.28-0.48, so 0.5 missed the lane to the right half the time and the state flickered. 0.3 (was 0.5).
FAR_LINE_PROB_MIN = 0.3  # an outer line (laneLines[0] or [3]) counts as a lane line at or above this
EDGE_INSIDE_MARGIN = 0.3  # m, an outer line counts as a lane only if it lies this far inside its road edge

# Multilane: a lane exists to our right: the far-right line (laneLines[3]) is confident, a lane width right of our
# right line and inside the right road edge; or the right road edge is more than a lane and a shoulder away.
RIGHT_EDGE_CONF_MIN = 0.35
RIGHT_EDGE_MULTI_MIN = 5.0  # m beyond our right line: one lane (~3.6) plus more than any two-lane road's shoulder

# --- when it applies ---
V_MIN = 9.0  # m/s: lane positioning does nothing below 9 m/s (LC_PID_speed_bp), full above 15
V_MIN_LOW = 1.0  # m/s (about walking pace): with MavLeftLaneLowSpeed on, detection runs from here up
V_HOLD = 1.0  # m/s: with MavLeftLaneLowSpeed on, below this an active state and its shift are held as they are
STANDSTILL_HOLD_S = 60.0  # s a held state survives below V_HOLD (a long red light or a jam), then it drops
EXIT_S_LOW = 3.0  # s: exit debounce below 9 m/s with MavLeftLaneLowSpeed on (cars hide the lines in dense traffic)
HOLDOFF_S = 3.0  # s after a blinker or a lane change before the condition may count again
ENTER_S = 2.0  # s the condition must hold before the shift starts
EXIT_S = 3.0  # s the condition must fail before the shift goes away (fitted: was 1.0; 1 s gave 7 of 13 activations
#               under 5 s on the logged drives, 3 s gives 3 of 14, and lane positioning needs 10-15 s to move over)
RAMP_RATE = 0.1  # m/s: the applied shift moves at most this fast, both ways
DT = 0.05  # s, one modelV2 frame

# --- clamp ---
TRUCK_HALF_WIDTH = 1.0  # m, mirrors included
LINE_CLEARANCE = 0.30  # m kept between the mirror and our left lane line (owner's decision 2026-12-15; was 0.45)
NO_SHOULDER_GAP = 0.3  # m: a left edge closer than this beyond our left line (wall, barrier) halves the allowed shift
FILTER_TAU = 1.0  # s, low-pass on lane width and edge gap for the clamp, so lane-line noise does not reach the target
SHIFT_MAX = 0.40  # m, the menu's upper end; the car code clips to it too


@dataclass(frozen=True)
class ModelFrame:
  """The modelV2 values the detector reads, at the nearest point. y is positive to the right (model frame)."""
  ll_y: tuple[float, float, float, float]  # laneLines[0..3].y[0]
  ll_prob: tuple[float, float, float, float]  # laneLineProbs
  re_y: tuple[float, float]  # roadEdges[0..1].y[0]
  re_std: tuple[float, float]  # roadEdgeStds
  lane_change: bool  # meta.laneChangeState != off


@dataclass(frozen=True)
class Topology:
  own_ok: bool
  leftmost: bool
  multilane: bool
  width: float  # m, our lane
  left_gap: float  # m, left road edge beyond our left line (positive = further left)

  @property
  def ok(self) -> bool:
    return self.own_ok and self.leftmost and self.multilane


def model_frame(md) -> ModelFrame | None:
  """A ModelFrame from a modelV2 message, or None when a field is missing or not finite."""
  try:
    if len(md.laneLines) < 4 or len(md.laneLineProbs) < 4 or len(md.roadEdges) < 2 or len(md.roadEdgeStds) < 2:
      return None
    ll_y = tuple(float(md.laneLines[i].y[0]) for i in range(4))
    ll_prob = tuple(float(md.laneLineProbs[i]) for i in range(4))
    re_y = (float(md.roadEdges[0].y[0]), float(md.roadEdges[1].y[0]))
    re_std = (float(md.roadEdgeStds[0]), float(md.roadEdgeStds[1]))
    lane_change = int(md.meta.laneChangeState.raw) != 0
  except (IndexError, AttributeError, TypeError, ValueError):
    return None
  if not all(math.isfinite(v) for v in (*ll_y, *ll_prob, *re_y, *re_std)):
    return None
  return ModelFrame(ll_y, ll_prob, re_y, re_std, lane_change)


def width_tolerance(width: float) -> float:
  """lateral_curv_ext.py's laneline_width_tolerance: interp(width, [3.75, 4.25], [0.81, 0.59])."""
  if width <= 3.75:
    return 0.81
  if width >= 4.25:
    return 0.59
  return 0.81 + (width - 3.75) * (0.59 - 0.81) / 0.5


def lane_topology(f: ModelFrame) -> Topology:
  """Leftmost lane of a multilane road, from one model frame. Pure."""
  ll0, ll1, ll2, ll3 = f.ll_y
  p0, p1, p2, p3 = f.ll_prob
  width = ll2 - ll1
  left_gap = ll1 - f.re_y[0]

  own_ok = (OWN_WIDTH_RANGE[0] <= width <= OWN_WIDTH_RANGE[1] and
            min(p1, p2, width_tolerance(width)) >= OWN_LINE_CONF_MIN)

  # a lane to our left would show as a confident far-left line a lane width out, inside the left edge
  lane_left_seen = (p0 >= FAR_LINE_PROB_MIN and LANE_SPACING_RANGE[0] <= ll1 - ll0 <= LANE_SPACING_RANGE[1] and
                    ll0 - f.re_y[0] >= EDGE_INSIDE_MARGIN)
  leftmost = (1.0 - f.re_std[0] >= LEFT_EDGE_CONF_MIN and
              LEFT_EDGE_GAP_RANGE[0] <= left_gap <= LEFT_EDGE_GAP_RANGE[1] and
              not lane_left_seen)

  right_edge_conf = 1.0 - f.re_std[1] >= RIGHT_EDGE_CONF_MIN
  far_right_lane = (p3 >= FAR_LINE_PROB_MIN and LANE_SPACING_RANGE[0] <= ll3 - ll2 <= LANE_SPACING_RANGE[1] and
                    (not right_edge_conf or f.re_y[1] - ll3 >= EDGE_INSIDE_MARGIN))
  wide_right = right_edge_conf and f.re_y[1] - ll2 >= RIGHT_EDGE_MULTI_MIN
  multilane = far_right_lane or wide_right

  return Topology(own_ok, leftmost, multilane, width, left_gap)


def allowed_shift(width: float, left_gap: float) -> float:
  """The most the target may sit left of the lane centre: keep LINE_CLEARANCE between the truck's left side and our
  left line, halved with no shoulder before the left edge. Pure."""
  allowed = max(0.0, width / 2.0 - TRUCK_HALF_WIDTH - LINE_CLEARANCE)
  if left_gap < NO_SHOULDER_GAP:
    allowed *= 0.5
  return allowed


def target_shift(setting: float, allowed: float, own_offset: float) -> float:
  """The shift to aim for, so that the whole leftward target (the owner's In-Lane Offset, negative = left, plus this
  shift) stays within allowed. Never negative: the feature never moves the truck right of the owner's offset. Pure."""
  if not (math.isfinite(setting) and math.isfinite(allowed) and math.isfinite(own_offset)):
    return 0.0
  return max(0.0, min(setting, SHIFT_MAX, allowed + own_offset))


@dataclass
class LeftLaneState:
  active: bool = False
  shift: float = 0.0  # m applied, >= 0, published
  target: float = 0.0
  allowed: float = 0.0
  low_speed: bool = False  # MavLeftLaneLowSpeed, passed to the car code
  held: bool = False  # held through a stop (low speed only)


class LeftLaneBias:
  """Debounce, hold-offs, clamp and ramp around lane_topology(). Call update() once per modelV2 frame."""

  def __init__(self):
    self.state = LeftLaneState()
    self.true_time = 0.0  # s the topology has held
    self.false_time = 0.0  # s it has failed while active
    self.holdoff = 0.0  # s left after a blinker or lane change
    self.width_f: float | None = None
    self.gap_f: float | None = None
    self.hold_time = 0.0  # s held below V_HOLD

  def reset(self) -> None:
    """Back to inactive with no shift at once: used when the feature is switched off."""
    self.__init__()

  def _filter(self, topo: Topology) -> None:
    alpha = DT / (FILTER_TAU + DT)
    self.width_f = topo.width if self.width_f is None else self.width_f + alpha * (topo.width - self.width_f)
    self.gap_f = topo.left_gap if self.gap_f is None else self.gap_f + alpha * (topo.left_gap - self.gap_f)

  def update(self, enabled: bool, setting: float, own_offset: float, frame: ModelFrame | None, lat_active: bool,
             v_ego: float, blinker: bool, low_speed: bool = False) -> LeftLaneState:
    if not enabled:
      self.reset()
      return self.state
    self.state.low_speed = bool(low_speed)

    lane_change = frame is not None and frame.lane_change
    if blinker or lane_change:
      self.holdoff = HOLDOFF_S
    else:
      self.holdoff = max(0.0, self.holdoff - DT)

    # low speed: hold an active state and its shift through a stop; no entry while stopped
    self.state.held = False
    if low_speed and v_ego < V_HOLD and self.holdoff == 0.0:
      if self.state.active:
        self.hold_time += DT
        if self.hold_time <= STANDSTILL_HOLD_S + 1e-9:
          self.state.held = True
          return self.state
      self.state.active = False
      self.true_time = self.false_time = 0.0
      return self._ramp()
    self.hold_time = 0.0

    v_min = V_MIN_LOW if low_speed else V_MIN
    excluded = (not lat_active) or v_ego < v_min or self.holdoff > 0.0
    exit_s = EXIT_S_LOW if (low_speed and v_ego < V_MIN) else EXIT_S

    topo = lane_topology(frame) if frame is not None else None
    if topo is not None and topo.own_ok:
      self._filter(topo)

    if excluded:
      self.state.active = False
      self.true_time = self.false_time = 0.0
    elif topo is not None and topo.ok:
      self.true_time += DT
      self.false_time = 0.0
      if self.true_time >= ENTER_S - 1e-9:
        self.state.active = True
    else:
      self.true_time = 0.0
      if self.state.active:
        self.false_time += DT
        if self.false_time >= exit_s - 1e-9:
          self.state.active = False
          self.false_time = 0.0

    if self.width_f is not None and self.gap_f is not None:
      self.state.allowed = allowed_shift(self.width_f, self.gap_f)
    else:
      self.state.allowed = 0.0
    self.state.target = target_shift(setting, self.state.allowed, own_offset) if self.state.active else 0.0
    return self._ramp()

  def _ramp(self) -> LeftLaneState:
    if not self.state.active:
      self.state.target = 0.0
    step = RAMP_RATE * DT
    shift = self.state.shift
    shift = min(shift + step, self.state.target) if self.state.target > shift else max(shift - step, self.state.target)
    self.state.shift = max(0.0, min(shift, SHIFT_MAX))
    return self.state

  def entries(self) -> list[dict]:
    """CarControlSP.params entries: the shift the car code applies, and the active flag and clamp for log review."""
    s = self.state
    return [{"key": "MavLeftLaneShift", "value": f"{s.shift:.4f}".encode()},
            {"key": "MavLeftLaneActive", "value": b"1" if s.active else b"0"},
            {"key": "MavLeftLaneAllowed", "value": f"{s.allowed:.3f}".encode()},
            {"key": "MavLeftLaneLowSpeed", "value": b"1" if s.low_speed else b"0"}]
