"""Maverick (byu208): the stop sign and traffic light indicators (onroad/mav_stop_indicators_bp.py and its two lib files).

Messages are serialized and read back, so the code sees the capnp readers it gets on the device. The map extract is a
made-up straight road north, one stop sign or signal on it. No window: the drawing calls are replaced."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import raylib_nb as rl

import openpilot.cereal.messaging as messaging
from openpilot.common import maverick_settings as mav
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.bp.lib import mav_stop_map
from openpilot.selfdrive.ui.bp.lib.mav_stop_logic import ICON_LINE, ICON_SIGNAL, ICON_STOP, StopLogic
from openpilot.selfdrive.ui.bp.lib.mav_stop_map import CTL, MAGIC, NONE, SEG, SIGNAL, STOP, RoadMatch, StopMap
from openpilot.system.ui.lib.application import gui_app

LAT0, LON0, KX, KY = 10.0, 20.0, 109000.0, 110540.0  # made up
ROAD_X, ROAD_LEN, CONTROL_Y = 500.0, 1000.0, 700.0
CELL, N = 200.0, 7
SETBACK = 5.0
RECT = rl.Rectangle(0, 0, 2160, 1080)
DT = 0.05


def write_extract(path: str, kind: int = STOP, one_way: bool = False) -> None:
  """A road north along x = ROAD_X from y = 0 to ROAD_LEN, in 100 m pieces; the control applies northbound only."""
  rows = []
  for y in np.arange(0.0, ROAD_LEN, 100.0):
    col, row = int((ROAD_X + CELL) // CELL), int((y + 50 + CELL) // CELL)
    cx, cy = col * CELL - CELL, row * CELL - CELL
    left = CONTROL_Y - (y + 100.0)
    s = np.zeros(1, SEG)
    s["ax"], s["ay"], s["bx"], s["by"] = [round(v * 10) for v in (ROAD_X - cx, y - cy, ROAD_X - cx, y + 100 - cy)]
    s["ctl"][0] = (0 if left >= 0 else -1, -1)
    s["dist"][0] = (round(left * 10) if left >= 0 else NONE, NONE)
    s["road"], s["one_way"] = 7, one_way
    rows.append((row * N + col, s))
  rows.sort(key=lambda r: r[0])
  segments = np.concatenate([s for _, s in rows])
  arrays = {"cells": np.searchsorted([k for k, _ in rows], np.arange(N * N + 1)).astype("<u4"), "segments": segments,
            "controls": np.array([(kind, round(SETBACK * 10))], CTL)}
  header = {"version": 1, "lat0": LAT0, "lon0": LON0, "kx": KX, "ky": KY, "x0": -CELL, "y0": -CELL, "nx": N, "ny": N, "cell": CELL,
            "arrays": {k: {"count": len(a), "offset": 4096 * (i + 1)} for i, (k, a) in enumerate(arrays.items())}}
  raw = json.dumps(header).encode()
  data = bytearray(4096 * 4)
  data[:12 + len(raw)] = MAGIC + len(raw).to_bytes(4, "little") + raw
  for k, a in arrays.items():
    o = header["arrays"][k]["offset"]
    data[o:o + a.nbytes] = a.tobytes()
  Path(path).write_bytes(data)


def place(y: float, x: float = ROAD_X) -> tuple[float, float]:
  return LAT0 + y / KY, LON0 + x / KX


def match_at(d: float, kind: int = STOP, control: int = 0) -> RoadMatch:
  return RoadMatch(7, 1.0, control, kind, d + SETBACK, SETBACK)


class TestStopMap(unittest.TestCase):
  def setUp(self):
    d = tempfile.TemporaryDirectory()
    self.addCleanup(d.cleanup)
    self.path = os.path.join(d.name, "stops.bin")

  def test_distance_along_the_road_to_where_you_stop(self):
    write_extract(self.path)
    m = StopMap(self.path).match(*place(560.0, ROAD_X + 4), 2.0)
    self.assertEqual((m.control, m.kind), (0, STOP))
    self.assertAlmostEqual(m.node, 140.0, delta=0.2)
    self.assertAlmostEqual(m.distance, 135.0, delta=0.2)
    self.assertAlmostEqual(m.offset, 4.0, delta=0.1)

  def test_a_late_fix_is_moved_ahead(self):
    write_extract(self.path)
    self.assertAlmostEqual(StopMap(self.path).match(*place(560.0), 0.0, ahead=10.0).node, 130.0, delta=0.2)

  def test_no_control_the_other_way_past_it_across_or_off_the_road(self):
    write_extract(self.path)
    stops = StopMap(self.path)
    self.assertIsNone(stops.match(*place(560.0), 180.0).control)       # southbound: the sign faces the other side
    self.assertIsNone(stops.match(*place(730.0), 0.0).control)         # past it
    self.assertIsNone(stops.match(*place(560.0), 90.0))                # crossing
    self.assertIsNone(stops.match(*place(560.0, ROAD_X + 20), 0.0))    # another road, not in the extract
    self.assertIsNone(stops.match(LAT0 + 1.0, LON0, 0.0))              # outside the region

  def test_a_one_way_road_is_not_matched_against_its_way(self):
    write_extract(self.path, one_way=True)
    self.assertIsNone(StopMap(self.path).match(*place(560.0), 180.0))

  def test_a_file_that_is_not_an_extract_raises(self):
    write_extract(self.path)
    good = Path(self.path).read_bytes()
    with self.assertRaises(OSError):
      StopMap(self.path + ".missing")
    for bad in (b"", b"something else", good[:9000], MAGIC + b"\xff\xff\xff\xff" + good[12:], good.replace(b'"version": 1', b'"version": 2')):
      Path(self.path).write_bytes(bad)
      with self.assertRaises(ValueError):
        StopMap(self.path)


class TestStopLogic(unittest.TestCase):
  def setUp(self):
    self.logic = StopLogic()
    self.seen: list = []       # (icon, planned, number) of every frame
    self.k = 0

  def drive(self, seconds: float, v: float = 10.0, planned=lambda: None, match=lambda: None, leads=lambda: [], metric: bool = True):
    for _ in range(round(seconds / DT)):
      self.logic.advance(v, DT)
      if self.k % 4 == 0:
        self.logic.tick(planned(), leads(), match(), v, 4 * DT)
      self.k += 1
      view = self.logic.view
      self.seen.append((view.icon, view.planned, int(self.logic.number(metric).split()[0])) if view else None)

  def numbers(self) -> list[int]:
    return [s[2] for s in self.seen if s is not None]

  def assert_never_up(self):
    n = self.numbers()
    self.assertTrue(all(b <= a for a, b in zip(n[:-1], n[1:], strict=True)), n)

  def approach(self, start: float, v: float = 10.0, extra: float = 0.0):
    """A callable: the true distance left at the current frame, off by extra."""
    k0 = self.k
    return lambda: start - (self.k - k0 + 1) * DT * v + extra

  def test_map_control_shows_within_range_and_counts_down(self):
    d = self.approach(200.0)
    self.drive(4.9, match=lambda: match_at(d()))
    self.assertEqual(self.numbers(), [])                      # still more than 150 m
    self.drive(14.0, match=lambda: match_at(d()))
    self.assertEqual({s[:2] for s in self.seen if s}, {(ICON_STOP, False)})
    self.assertGreaterEqual(self.numbers()[0], 144)
    self.assertLess(abs(self.numbers()[-1] - d()), 3.0)
    self.assert_never_up()
    self.assertNotIn(None, self.seen[self.seen.index(next(s for s in self.seen if s)):])

  def test_the_light_icon_has_no_color(self):
    d = self.approach(100.0)
    self.drive(2.0, match=lambda: match_at(d(), SIGNAL), planned=d)
    self.assertEqual((self.logic.view.icon, self.logic.view.light), (ICON_SIGNAL, "none"))

  def test_it_goes_at_once_when_passed(self):
    d = self.approach(30.0)
    self.drive(4.0, match=lambda: match_at(d()) if d() > 0 else RoadMatch(7, 1.0))
    self.assertIsNone(self.logic.view)

  def test_one_frame_of_a_wrong_match_shows_nothing(self):
    self.drive(1.0, match=lambda: RoadMatch(7, 1.0))
    self.drive(0.2, match=lambda: match_at(80.0))
    self.drive(1.0, match=lambda: RoadMatch(7, 1.0))
    self.assertEqual(self.numbers(), [])

  def test_a_short_gap_in_gps_does_not_flicker_and_the_count_goes_on(self):
    d = self.approach(120.0)
    self.drive(2.0, match=lambda: match_at(d()))
    a = len(self.seen)
    self.drive(2.0, match=lambda: None)
    self.drive(2.0, match=lambda: match_at(d()))
    self.assertNotIn(None, self.seen[a:])
    self.assertLess(abs(self.numbers()[-1] - d()), 3.0)
    self.assert_never_up()

  def test_turning_off_onto_another_road_drops_it(self):
    d = self.approach(120.0)
    self.drive(2.0, match=lambda: match_at(d()))
    self.drive(1.6, match=lambda: RoadMatch(8, 1.0))
    self.assertIsNone(self.logic.view)

  def test_switch_to_the_model_never_jumps_up(self):
    for off in (-20.0, -8.0, 8.0, 20.0):
      with self.subTest(model_off_by=off):
        self.setUp()
        d = self.approach(120.0)
        self.drive(4.0, match=lambda d=d: match_at(d()))
        self.drive(4.0, match=lambda d=d: match_at(d()), planned=lambda d=d, off=off: max(d() + off, 0.0))
        self.assertTrue(self.seen[-1][1])
        self.drive(2.0, match=lambda d=d: match_at(d()))      # and back to the map
        self.assertFalse(self.seen[-1][1])
        self.assertEqual({s[0] for s in self.seen if s}, {ICON_STOP})
        self.assert_never_up()

  def test_model_alone_shows_the_stop_line_from_50_m(self):
    d = self.approach(90.0)
    self.drive(3.9, planned=d)
    self.assertEqual(self.numbers(), [])
    self.drive(4.0, planned=d)
    self.assertEqual({s[:2] for s in self.seen if s}, {(ICON_LINE, True)})
    self.assert_never_up()
    self.drive(1.5)                                           # the plan is gone
    self.assertIsNone(self.logic.view)

  def test_a_lead_explains_the_stop(self):
    d = self.approach(60.0)
    self.drive(5.0, planned=d, leads=lambda: [d() + 5.0])
    self.assertEqual(self.numbers(), [])
    self.setUp()
    d = self.approach(60.0)
    self.drive(3.0, planned=d, leads=lambda: [d() + 40.0])    # a lead well past the stop does not
    self.assertEqual(self.logic.view.icon, ICON_LINE)

  def test_with_a_lead_the_map_icon_stays_dim(self):
    d = self.approach(100.0)
    self.drive(5.0, match=lambda: match_at(d(), SIGNAL), planned=lambda: d() - 8.0, leads=lambda: [d() - 3.0])
    self.assertEqual({s[:2] for s in self.seen if s}, {(ICON_SIGNAL, False)})

  def test_a_flickering_plan_does_not_flicker_the_icon(self):
    d = self.approach(60.0, v=5.0)
    self.drive(3.0, v=5.0, planned=d)
    a = len(self.seen)
    self.drive(4.0, v=5.0, planned=lambda: d() if self.k % 12 else None)
    self.assertNotIn(None, self.seen[a:])

  def test_nearer_stop_than_the_mapped_one(self):
    d = self.approach(140.0)
    self.drive(2.0, match=lambda: match_at(d(), SIGNAL))
    self.drive(1.5, match=lambda: match_at(d(), SIGNAL), planned=lambda: d() - 60.0)
    self.assertEqual(self.logic.view.icon, ICON_LINE)         # it stops 60 m before the light: not for the light
    self.assertLess(abs(self.numbers()[-1] - (d() - 60.0)), 4.0)

  def test_standing_at_a_light_keeps_it(self):
    d = self.approach(40.0)
    self.drive(3.8, match=lambda: match_at(d(), SIGNAL), planned=lambda: max(d(), 0.0))
    self.drive(60.0, v=0.0)                                   # no fix used while standing
    self.assertEqual(self.logic.view.icon, ICON_SIGNAL)
    self.assertLessEqual(self.numbers()[-1], 3)

  def test_units(self):
    d = self.approach(110.0)
    self.drive(1.0, match=lambda: match_at(d()))
    meters, feet = self.logic.number(True), self.logic.number(False)
    self.assertRegex(meters, r"^\d+ m$")
    self.assertRegex(feet, r"^\d+0 ft$")                      # far: 10 ft steps, as the lead readout
    self.assertAlmostEqual(int(feet.split()[0]) * 0.3048, int(meters.split()[0]), delta=4.0)

  def test_the_number_is_steady_across_the_finer_steps(self):
    d = self.approach(60.0, v=0.5)
    self.drive(1.0, v=3.0, match=lambda: match_at(d()), metric=False)
    d = self.approach(self.logic.view.distance, v=2.5)
    self.drive(22.0, v=2.5, match=lambda: match_at(d()), metric=False)
    self.assert_never_up()


class TestStopIndicators(OpenpilotTestCase):
  """The class the HUD draws from, on serialized messages."""

  def setUp(self):
    from openpilot.selfdrive.ui.bp.onroad import mav_stop_indicators_bp as msi
    from openpilot.selfdrive.ui.ui_state import ui_state
    self.msi, self.ui_state = msi, ui_state
    d = tempfile.TemporaryDirectory()
    self.addCleanup(d.cleanup)
    self.extract = os.path.join(d.name, "stops.bin")
    write_extract(self.extract, SIGNAL)
    self.sm = messaging.SubMaster(['carState', 'modelV2', 'radarState'])
    self.gps = messaging.SubMaster(['gpsLocationSP', 'gpsLocation'])
    self.log = mock.Mock()
    for p in (mock.patch.object(mav, "PATH", Path(d.name) / "maverick_tune.json"), mock.patch.object(mav, "_cache_mtime", None),
              mock.patch.object(mav_stop_map, "PATH", self.extract), mock.patch.object(ui_state, "sm", self.sm),
              mock.patch.object(ui_state, "is_metric", False), mock.patch.object(msi, "cloudlog", self.log),
              mock.patch.object(gui_app, "font", return_value=rl.Font()), mock.patch.object(self.gps, "update")):
      p.start()
      self.addCleanup(p.stop)
    self.draw = mock.patch.object(msi, "draw_indicator").start()
    self.addCleanup(mock.patch.stopall)
    self.ind = msi.StopIndicators()
    self.ind._gps, self.ind._gps_services = self.gps, ['gpsLocationSP', 'gpsLocation']
    self.ind._started_frame = ui_state._started_frame
    self.now, self.y = 100.0, 540.0

  def _send(self, v: float, planned: float | None, lead: float | None, fix: bool):
    def reader(service):
      m = messaging.new_message(service, valid=True)
      m.logMonoTime = int(self.now * 1e9)
      return m, getattr(m, service)
    out = []
    m, cs = reader('carState')
    cs.vEgo = v
    out.append(m)
    m, model = reader('modelV2')
    t = np.linspace(0, 10, 33)
    if planned is None:
      vx, px = np.full(33, v), t * v
    else:                       # a constant brake that ends planned m ahead
      t_stop = 2 * max(planned, 0.1) / v
      vx = np.maximum(v * (1 - t / t_stop), 0.0)
      px = np.where(t < t_stop, v * t - v * t ** 2 / (2 * t_stop), planned)
    model.velocity.x, model.position.x = vx.tolist(), px.tolist()
    out.append(m)
    m, radar = reader('radarState')
    if lead is not None:
      radar.leadOne.present, radar.leadOne.dRel = True, lead
    out.append(m)
    self.sm.update_msgs(self.now, [messaging.log_from_bytes(m.to_bytes()) for m in out])
    if fix:
      m, g = reader('gpsLocationSP')
      g.latitude, g.longitude = place(self.y)
      g.bearingDeg, g.speed, g.hasFix, g.fused = 1.0, v, True, True
      self.gps.update_msgs(self.now, [messaging.log_from_bytes(m.to_bytes())])

  def drive(self, seconds: float, v: float = 10.0, plan_to: float | None = None, lead: float | None = None, fix: bool = True):
    for _ in range(round(seconds / DT)):
      self.now += DT
      self.y += v * DT
      self._send(v, None if plan_to is None else plan_to - self.y, lead, fix)
      with mock.patch.object(self.msi.time, "monotonic", return_value=self.now):
        self.ind.render(RECT)

  def left(self) -> float:
    return CONTROL_Y - SETBACK - self.y

  def test_map_then_model_on_real_messages(self):
    self.drive(3.0)
    self.assertEqual((self.ind.view.icon, self.ind.view.planned, self.ind.view.light), (ICON_SIGNAL, False, "none"))
    self.assertAlmostEqual(self.ind.view.distance, self.left(), delta=2.0)
    self.assertRegex(self.ind.text, r"^\d+ ft$")
    self.drive(8.0, plan_to=CONTROL_Y - SETBACK - 3)        # the plan reaches 10 s ahead: a stop shows in it late
    self.assertTrue(self.ind.view.planned)
    self.assertFalse(self.ind.failed)
    self.draw.assert_called()

  def test_a_lead_message_keeps_the_generic_marker_away(self):
    with mock.patch.object(mav_stop_map, "PATH", self.extract + ".missing"):
      self.drive(2.0, plan_to=self.y + 60.0, lead=45.0)
      self.assertIsNone(self.ind.view)

  def test_missing_or_broken_extract_turns_only_the_map_part_off(self):
    Path(self.extract + ".bad").write_bytes(b"not an extract")
    for path in (self.extract + ".missing", self.extract + ".bad"):
      with self.subTest(path=path):
        self.log.reset_mock()
        self.ind.map, self.ind._map_tried = None, False
        with mock.patch.object(mav_stop_map, "PATH", path):
          self.drive(3.0, plan_to=self.y + 60.0)
        self.assertEqual(self.ind.view.icon, ICON_LINE)
        self.assertFalse(self.ind.failed)
        self.log.warning.assert_called_once()
        self.log.exception.assert_not_called()
        self.ind.stop()

  def test_no_messages_yet(self):
    with mock.patch.object(self.msi.time, "monotonic", return_value=self.now):
      self.ind.render(RECT)
    self.assertFalse(self.ind.failed)
    self.draw.assert_not_called()

  def test_an_exception_logs_once_and_turns_it_off(self):
    self.drive(2.0)
    self.draw.reset_mock()
    with mock.patch.object(self.ind._logic, "tick", side_effect=ValueError("x")):
      self.drive(1.0)
    self.assertTrue(self.ind.failed)
    self.log.exception.assert_called_once()
    self.draw.reset_mock()
    self.drive(1.0)
    self.draw.assert_not_called()
    self.log.exception.assert_called_once()

  def test_an_exception_while_drawing_is_caught_too(self):
    self.draw.side_effect = RuntimeError("x")
    self.drive(2.0)
    self.assertTrue(self.ind.failed)
    self.log.exception.assert_called_once()

  def test_the_hud_still_draws_when_it_fails(self):
    from openpilot.selfdrive.ui.bp.onroad.hud_renderer_bp import HudRendererBP
    with mock.patch.object(gui_app, "texture", return_value=rl.Texture()), \
         mock.patch("openpilot.selfdrive.ui.bp.onroad.hud_renderer_bp.SteeringWheelBP") as wheel:
      hud = HudRendererBP()
    hud.is_cruise_available = False
    hud._draw_current_speed = mock.Mock()
    for name in ("developer_ui", "road_name_renderer", "speed_limit_renderer", "smart_cruise_control_renderer",
                 "turn_signal_controller", "circular_alerts_renderer", "rocket_fuel"):
      setattr(hud, name, mock.Mock())
    with mock.patch("raylib_nb.draw_rectangle_gradient_v"), \
         mock.patch.object(hud._stop_indicators, "update", side_effect=ValueError("x")):
      hud._render(RECT)
      hud._render(RECT)
    self.assertTrue(hud._stop_indicators.failed)
    self.assertEqual(wheel.return_value.render.call_count, 2)
    self.assertEqual(hud.rocket_fuel.render.call_count, 2)
    self.log.exception.assert_called_once()

  def test_switched_off_draws_nothing_and_starts_afresh(self):
    self.drive(2.0)
    self.assertIsNotNone(self.ind.view)
    mav.put("MavStopIndicators", False)
    self.draw.reset_mock()
    self.drive(1.0)
    self.draw.assert_not_called()
    self.assertIsNone(self.ind.view)
    self.assertIsNone(self.ind._gps)
    mav.put("MavStopIndicators", True)
    self.ind._gps = self.gps
    self.drive(2.0)
    self.assertIsNotNone(self.ind.view)

  def test_a_new_drive_starts_afresh(self):
    self.drive(2.0)
    logic = self.ind._logic
    with mock.patch.object(self.ui_state, "_started_frame", self.ui_state._started_frame + 100):
      self.drive(0.05, fix=False)
      self.assertIsNot(self.ind._logic, logic)


if __name__ == "__main__":
  unittest.main()
