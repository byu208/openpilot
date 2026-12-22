"""
Maverick (byu208): stop sign and traffic light indicators on the comma 3X road view, with the distance counting down.

  stop sign outline       a stop sign is on the map ahead, on your road
  traffic light, unlit    a signal is on the map ahead; its color is not known, so no lamp is lit
  either one, bright      the driving model also plans to stop, and the distance is to where it plans to
  bar across a lane       the driving model plans to stop, with nothing on the map there and no lead to stop behind

What to show is decided in lib/mav_stop_logic.py, the map is read by lib/mav_stop_map.py. All of it runs in the UI
process: the decision TICK_HZ times a second, a few multiplications in between. It reads messages and draws; it
sends nothing. The switch is MavStopIndicators in the Maverick settings.

Any exception is logged once and turns the indicators off until the UI restarts; the rest of the HUD goes on. A
missing or unreadable extract turns only the map part off.
"""
import math
import time

import numpy as np
import raylib_nb as rl

import openpilot.cereal.messaging as messaging
from openpilot.bluepilot.selfdrive.map_ahead.map_aheadd import read_fix
from openpilot.common import maverick_settings as mav
from openpilot.common.gps import get_gps_location_service
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.bp.lib import mav_stop_map
from openpilot.selfdrive.ui.bp.lib.mav_stop_logic import ICON_LINE, ICON_SIGNAL, ICON_STOP, RADAR_TO_CAMERA, SLOW, StopLogic, View, planned_stop
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.polygon import draw_polygon
from openpilot.system.ui.lib.text_measure import measure_text_cached

KEY = "MavStopIndicators"
TICK_HZ = 5.0
MAX_DT = 0.5          # s: a longer gap between frames is not driven through
MODEL_STALE_S = 0.5   # s: an older model message plans nothing

# place: between the right turn signal (ends 230 px right of the center) and the wheel button (222 px from the right)
LEFT_OF_FREE, RIGHT_OF_FREE = 230, 222
TOP = 24
ICON_H = 158
TEXT_SIZE = 70
TEXT_GAP = 4

BACKING = rl.Color(0, 0, 0, 120)
OUTLINE = rl.Color(255, 255, 255, 190)
BRIGHT = rl.Color(255, 255, 255, 255)
FILL = rl.Color(255, 255, 255, 60)
LAMP_OFF = rl.Color(255, 255, 255, 90)
LAMP_OFF_BRIGHT = rl.Color(255, 255, 255, 150)
LAMP_RED = rl.Color(255, 48, 48, 255)
LAMP_YELLOW = rl.Color(255, 200, 0, 255)


def _octagon(cx: float, cy: float, apothem: float) -> np.ndarray:
  angles = np.radians(22.5 + 45.0 * np.arange(9))
  r = apothem / math.cos(math.pi / 8)
  return np.stack([cx + r * np.cos(angles), cy + r * np.sin(angles)], 1)


def _fill(points, color: rl.Color) -> None:
  draw_polygon(rl.Rectangle(0, 0, 1, 1), np.array(points, dtype=np.float32), color)


def draw_stop_sign(cx: float, top: float, h: float, planned: bool) -> None:
  """A stop sign's outline; planned: thicker, brighter, lightly filled."""
  cy = top + h / 2
  thick = 14.0 if planned else 8.0
  outer, inner = _octagon(cx, cy, h / 2), _octagon(cx, cy, h / 2 - thick)
  _fill(outer[:8], BACKING)
  if planned:
    _fill(inner[:8], FILL)
  _fill(np.concatenate([outer, inner[::-1]]), BRIGHT if planned else OUTLINE)  # out and back round: a ring


def draw_traffic_light(cx: float, top: float, h: float, planned: bool, light: str = "none") -> None:
  """A traffic light with three lamps. light: "none", "red" or "yellow" is the lit one; there is no green."""
  w = h * 0.5
  rect = rl.Rectangle(cx - w / 2, top, w, h)
  rl.draw_rectangle_rounded(rect, 0.4, 10, BACKING)
  if planned:
    rl.draw_rectangle_rounded(rect, 0.4, 10, FILL)
  thick = 12.0 if planned else 7.0
  inner = rl.Rectangle(rect.x + thick, rect.y + thick, rect.width - 2 * thick, rect.height - 2 * thick)
  rl.draw_rectangle_rounded_lines_ex(inner, 0.4, 10, thick, BRIGHT if planned else OUTLINE)
  r = h * 0.105
  lit = {"red": (0, LAMP_RED), "yellow": (1, LAMP_YELLOW)}.get(light)
  for i in range(3):
    c = rl.Vector2(cx, top + h * (0.225 + 0.275 * i))
    if lit is not None and lit[0] == i:
      rl.draw_circle_v(c, r + 3, lit[1])
    else:
      rl.draw_ring(c, r - 4, r, 0, 360, 24, LAMP_OFF_BRIGHT if planned else LAMP_OFF)


def draw_stop_line(cx: float, top: float, h: float) -> None:
  """A lane seen ahead with a bar across it: the driving model plans to stop, no sign or signal known."""
  y0, y1, near, far = top + h * 0.12, top + h, h * 0.62, h * 0.24
  a, b, c, d = (cx - far, y0), (cx - near, y1), (cx + near, y1), (cx + far, y0)
  _fill([a, b, c, d], BACKING)
  rl.draw_line_ex(rl.Vector2(*a), rl.Vector2(*b), 7, OUTLINE)
  rl.draw_line_ex(rl.Vector2(*d), rl.Vector2(*c), 7, OUTLINE)
  y = top + h * 0.42
  half = far + (near - far) * (y - y0) / (y1 - y0) + 6
  rl.draw_line_ex(rl.Vector2(cx - half, y), rl.Vector2(cx + half, y), 20, BRIGHT)


class StopIndicators:
  def __init__(self):
    self.failed = False
    self.view: View | None = None
    self.text = ""
    self.map: mav_stop_map.StopMap | None = None
    self._map_tried = False
    self._logic = StopLogic()
    self._gps: messaging.SubMaster | None = None
    self._gps_services: list[str] = []
    self._road: int | None = None
    self._started_frame = -1
    self._last = 0.0
    self._last_tick = 0.0
    self._font = None

  # ---- once a frame

  def render(self, rect: rl.Rectangle) -> None:
    """Never raises."""
    if self.failed:
      return
    try:
      if not mav.on(KEY):
        self.stop()
        return
      self.update(time.monotonic())
      if self.view is not None:
        self._draw(rect)
    except Exception:
      self.failed = True
      self.view = None
      self._gps = None
      cloudlog.exception("Maverick stop indicators failed, off for the rest of this run")

  def stop(self) -> None:
    """Switched off: nothing is kept, and the GPS sockets are closed."""
    if self._last > 0.0:
      self._logic, self.view, self._road, self._gps, self._last = StopLogic(), None, None, None, 0.0

  def update(self, now: float) -> None:
    if ui_state._started_frame != self._started_frame:  # a new drive
      self._started_frame = ui_state._started_frame
      self._logic, self._road, self._last = StopLogic(), None, 0.0
    if self._last == 0.0:
      self._last, self._last_tick = now, now - 1.0 / TICK_HZ
    sm = ui_state.sm
    v_ego = float(sm['carState'].vEgo)
    self._logic.advance(v_ego, min(max(now - self._last, 0.0), MAX_DT))
    self._last = now
    if now - self._last_tick >= 1.0 / TICK_HZ - 0.005:
      self._tick(now, v_ego, min(now - self._last_tick, MAX_DT))
      self._last_tick = now
    self.view = self._logic.view
    self.text = self._logic.number(ui_state.is_metric) if self.view is not None else ""

  # ---- a few times a second

  def _tick(self, now: float, v_ego: float, dt: float) -> None:
    sm = ui_state.sm
    planned = None
    if sm.seen['modelV2'] and now - sm.logMonoTime['modelV2'] * 1e-9 < MODEL_STALE_S:
      planned = planned_stop(sm['modelV2'])
    leads = []
    if sm.seen['radarState']:
      radar = sm['radarState']
      leads = [lead.dRel + RADAR_TO_CAMERA for lead in (radar.leadOne, radar.leadTwo) if lead.present]
    self._logic.tick(planned, leads, self._match(now, v_ego), v_ego, dt)

  def _match(self, now: float, v_ego: float) -> mav_stop_map.RoadMatch | None:
    if not self._map_tried:
      self._map_tried = True
      try:
        self.map = mav_stop_map.StopMap(mav_stop_map.PATH)
      except Exception as e:
        cloudlog.warning(f"Maverick stop indicators: no map part ({type(e).__name__}: {e})")
    if self.map is None:
      return None
    fix = self._fix(now)
    if fix is None or v_ego < SLOW:
      return None
    m = self.map.match(fix.lat, fix.lon, fix.bearing, fix.speed * fix.age, self._road)
    self._road = None if m is None else m.road
    return m

  def _fix(self, now: float):
    if self._gps is None:
      self._gps_services = ['gpsLocationSP', get_gps_location_service(ui_state.params)]
      self._gps = messaging.SubMaster(self._gps_services)
    self._gps.update(0)
    return read_fix(self._gps, self._gps_services, now)

  # ---- drawing

  def _draw(self, rect: rl.Rectangle) -> None:
    left, right = rect.x + rect.width / 2 + LEFT_OF_FREE, rect.x + rect.width - RIGHT_OF_FREE
    draw_indicator((left + right) / 2, rect.y + TOP, self.view, self.text, self._bold())

  def _bold(self) -> rl.Font:
    if self._font is None:
      self._font = gui_app.font(FontWeight.BOLD)
    return self._font


def draw_indicator(cx: float, top: float, view: View, text: str, font: rl.Font) -> None:
  if view.icon == ICON_STOP:
    draw_stop_sign(cx, top, ICON_H, view.planned)
  elif view.icon == ICON_SIGNAL:
    draw_traffic_light(cx, top, ICON_H, view.planned, view.light)
  elif view.icon == ICON_LINE:
    draw_stop_line(cx, top, ICON_H)
  size = measure_text_cached(font, text, TEXT_SIZE)
  pos = rl.Vector2(cx - size.x / 2, top + ICON_H + TEXT_GAP)
  rl.draw_text_ex(font, text, rl.Vector2(pos.x + 3, pos.y + 3), TEXT_SIZE, 0, rl.Color(0, 0, 0, 170))
  rl.draw_text_ex(font, text, pos, TEXT_SIZE, 0, BRIGHT if view.planned else rl.Color(255, 255, 255, 215))
