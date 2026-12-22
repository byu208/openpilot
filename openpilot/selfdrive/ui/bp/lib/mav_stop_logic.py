"""
Maverick (byu208): what the stop sign and traffic light indicator shows, and the distance it counts down.

Two sources. The map (mav_stop_map.py) says a stop sign or a signal is ahead on your road; it never says what color a
signal is. The driving model says where it plans to stop: the logic of the comma four's StopPoint
(selfdrive/ui/mici/onroad/model_renderer.py), silent when a lead explains the stop. Display only: nothing here is
published or used for driving.

StopLogic.tick() runs a few times a second with fresh inputs; advance() runs every frame and only moves the distances
by the speed. The shown distance never goes up while the same thing is ahead: a source that says "farther" slows the
count down until the two agree, and one that says "nearer" is eased in.
"""
from dataclasses import dataclass

import numpy as np

from openpilot.selfdrive.ui.bp.lib.mav_stop_map import SIGNAL, RoadMatch
from openpilot.selfdrive.ui.bp.onroad.lead_readout_bp import FT_PER_M, Held, distance_step

ICON_STOP, ICON_SIGNAL, ICON_LINE = "stop sign", "traffic light", "stop line"

MAP_RANGE = 150.0         # m: a map control shows from here on in
MAP_MIN_APPEAR = 5.0      # m: ...but does not appear closer than this
MAP_CONFIRM_S = 0.35      # s the same control has to be matched before it shows
MAP_CONFIRM_AHEAD = 30.0  # m: ...which may start this far outside MAP_RANGE
MAP_HOLD_S = 3.0          # s it stays, moved on by the speed, when the match is lost (a gap in GPS, a bad heading)
MAP_OFF_ROAD_S = 0.6      # s it stays once you are matched to a road that does not lead to it (you turned off, or a fork)
MAP_PASSED = -4.0         # m: this far past the stopping place, still moving, it is behind you
MAP_TAU = 0.6             # s: how fast the map distance follows new fixes
SLOW = 2.0                # m/s: below this the GPS heading means little, so the last match is kept

STOP_SPEED = 1.0          # m/s, planned speed that counts as stopping (as StopPoint)
STOP_APPEAR = (8.0, 50.0) # m (as StopPoint): with nothing on the map
STOP_APPEAR_MAP = 150.0   # m: with a control on the map to stop for, the plan is believed farther out
STOP_LEAD_MARGIN = 15.0   # m, a lead this close past the stop is what it is for (as StopPoint)
RADAR_TO_CAMERA = 1.52    # m (radard)
BEYOND = 25.0             # m: a planned stop this far past a control is not for that control...
SHORT = 35.0              # m: ...nor one this far before it: something nearer that the map does not have
SAME_STOP = 30.0          # m: the marker and a control this close together are one stop: the count goes on

EASE_TAU = 0.5            # s: the shown distance moving down to a nearer target
CATCH_UP = 0.5            # share of the speed by which the count slows down while the target is farther
HIDE_HOLD_S = 0.6         # s an icon stays after its reason is gone (a control that was passed goes at once)


@dataclass(frozen=True)
class View:
  """What to draw. light is the lit lamp: "none" until something can read the real one ("red" or "yellow")."""
  icon: str
  distance: float       # m
  planned: bool         # the driving model plans to stop here
  light: str = "none"


class LowPass:
  def __init__(self, tau: float):
    self.x, self.tau = 0.0, tau

  def update(self, x: float, dt: float) -> float:
    self.x += dt / (self.tau + dt) * (x - self.x)
    return self.x


def hysteresis(x: float, state: bool, on: float, off: float) -> bool:
  return x > on or (state and x > off)


def planned_stop(model) -> float | None:
  """m to where the model's plan falls below STOP_SPEED (StopPoint._get_planned_stop)."""
  vx, px = np.array(list(model.velocity.x)), np.array(list(model.position.x))
  stopped = np.flatnonzero(vx < STOP_SPEED)
  if not stopped.size or len(vx) != len(px):
    return None
  i = int(stopped[0])
  return 0.0 if i == 0 else float(np.interp(STOP_SPEED, vx[[i, i - 1]], px[[i, i - 1]]))


class ModelStop:
  """StopPoint, with its filters in seconds, so that it can run at any rate."""

  def __init__(self):
    self.d = 0.0
    self.visible = False
    self._planning, self._planning_lp = False, LowPass(0.3)
    self._behind_lead, self._behind_lead_lp = False, LowPass(0.3)

  def advance(self, moved: float) -> None:
    self.d = max(self.d - moved, 0.0)

  def tick(self, planned: float | None, leads: list[float], dt: float, appear_max: float) -> None:
    """leads: m from the camera to each lead present."""
    if planned is not None:
      a = 1.0 - 0.7 ** (dt / 0.05)   # StopPoint moves 0.3 of the way with each 20 Hz model frame
      self.d = self.d + a * (planned - self.d) if self.visible else planned
    self._planning = hysteresis(self._planning_lp.update(float(planned is not None), dt), self._planning, 0.6, 0.2)
    behind = any(d < self.d + RADAR_TO_CAMERA + STOP_LEAD_MARGIN for d in leads)
    self._behind_lead = hysteresis(self._behind_lead_lp.update(float(behind), dt), self._behind_lead, 0.6, 0.1)
    appear = STOP_APPEAR[0] < self.d < appear_max
    self.visible = self._planning and not self._behind_lead and (self.visible or appear)


class MapControl:
  """The stop sign or signal ahead, held through short losses of the match and dropped once passed."""

  def __init__(self):
    self.control: int | None = None
    self.kind = 0
    self.d = 0.0                 # m to where a truck stops for it
    self.passed = False          # the last one shown was driven past
    self._lost = 0.0
    self._candidate: int | None = None
    self._seen = 0.0
    self._behind: int | None = None

  def advance(self, moved: float) -> None:
    self.d -= moved

  def _drop(self, passed: bool) -> None:
    if passed:
      self._behind = self.control
    self.control, self.passed, self._lost = None, passed, 0.0

  def tick(self, m: RoadMatch | None, v_ego: float, dt: float) -> None:
    if self.control is not None and self.d < MAP_PASSED and v_ego > SLOW:
      self._drop(passed=True)
    if v_ego < SLOW:   # standing or creeping: where the road goes is known already
      return
    found = m if m is not None and m.control is not None and m.control != self._behind else None
    if found is not None and found.control == self.control:
      self.d += dt / (MAP_TAU + dt) * (found.distance - self.d)
      self._lost, self._candidate, self._seen = 0.0, None, 0.0
      return
    if found is not None and MAP_MIN_APPEAR < found.distance < MAP_RANGE + MAP_CONFIRM_AHEAD:
      self._seen = self._seen + dt if found.control == self._candidate else 0.0
      self._candidate = found.control
      if self._seen >= MAP_CONFIRM_S - 1e-6 and found.distance < MAP_RANGE:
        self.control, self.kind, self.d = found.control, found.kind, found.distance
        self.passed, self._lost, self._candidate, self._seen, self._behind = False, 0.0, None, 0.0, None
        return
    else:
      self._candidate, self._seen = None, 0.0
    if self.control is not None:
      self._lost += dt
      if self._lost > (MAP_HOLD_S if m is None else MAP_OFF_ROAD_S):
        self._drop(passed=False)


class StopLogic:
  def __init__(self):
    self.model = ModelStop()
    self.map = MapControl()
    self.view: View | None = None
    self._d = 0.0
    self._target = 0.0
    self._held = Held()
    self._metric: bool | None = None
    self._gone = 0.0
    self._key: tuple | None = None

  def tick(self, planned: float | None, leads: list[float], m: RoadMatch | None, v_ego: float, dt: float) -> None:
    self.map.tick(m, v_ego, dt)
    on_map = self.map.control is not None
    self.model.tick(planned, leads, dt, STOP_APPEAR_MAP if on_map else STOP_APPEAR[1])
    stopping = self.model.visible
    short = stopping and on_map and self.model.d < self.map.d - (SHORT if self.view is None or self.view.icon != ICON_LINE else SHORT - 10.0)
    if on_map and not short:
      planned_here = stopping and self.model.d <= self.map.d + BEYOND
      icon = ICON_SIGNAL if self.map.kind == SIGNAL else ICON_STOP
      self._show(icon, ("map", self.map.control), self.model.d if planned_here else max(self.map.d, 0.0), planned_here)
    elif stopping and (short or self.view is not None and self.view.icon == ICON_LINE or self.model.d > STOP_APPEAR[0]):
      self._show(ICON_LINE, ("model",), self.model.d, True)
    elif self.view is not None:
      self._gone += dt
      if self._gone > HIDE_HOLD_S or (self.map.passed and self.view.icon != ICON_LINE):
        self.view, self._key = None, None

  def _show(self, icon: str, key: tuple, target: float, planned: bool) -> None:
    self._gone = 0.0
    self._target = target
    same = self.view is not None and (key == self._key or ("model",) in (key, self._key) and abs(target - self._d) < SAME_STOP)
    if not same:
      self._d = target
      self._held.reset()
    self._key = key
    self.view = View(icon, self._d, planned)

  def advance(self, v_ego: float, dt: float) -> None:
    """Every frame: everything ahead comes closer by the distance driven."""
    moved = max(v_ego, 0.0) * dt
    self.model.advance(moved)
    self.map.advance(moved)
    if self.view is None:
      return
    self._target = max(self._target - moved, 0.0)
    d = self._d - moved
    err = self._target - d
    d += min(err, CATCH_UP * moved) if err > 0 else err * dt / (EASE_TAU + dt)
    self._d = max(d, 0.0)
    self.view = View(self.view.icon, self._d, self.view.planned, self.view.light)

  def number(self, metric: bool) -> str:
    """The distance as shown: LeadReadout's steps, held steady between them."""
    if metric != self._metric:
      self._metric = metric
      self._held.reset()
    value, before = self._d * (1.0 if metric else FT_PER_M), self._held.shown
    shown = self._held.update(value, distance_step(before if before is not None else value, metric))
    if before is not None and shown > before:  # 45, then 46 in the finer step: hold the 45
      shown = self._held.shown = before
    return f"{shown:.0f} {'m' if metric else 'ft'}"
