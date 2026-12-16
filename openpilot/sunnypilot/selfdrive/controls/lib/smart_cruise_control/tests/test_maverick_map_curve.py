"""Maverick tune (byu208): map curve slowdown with the Maverick settings (map_controller.py)."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from openpilot.common import maverick_settings as mav
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import map_controller as mc

# a curve 280 m due north of the start, at 15 m/s from mapd's 2.0 m/s^2
CURVE = [{"latitude": 280 / mc.R * mc.TO_DEGREES, "longitude": 0.0, "velocity": 15.0}]
TV_MAX = 15.0 * (mc.MAP_LAT_ACCEL_MAX / 2.0) ** 0.5  # the Maverick curve speed there at the 1.8 m/s^2 cap
V_MAP = mc.map_ramp_speed(25.0, TV_MAX, 280.0, 1.5)  # the ramp's target at 25 m/s, 280 m out, lead 1.5 s


class Gps:
  latitude = 0.0
  longitude = 0.0


class TestMaverickMapCurve(unittest.TestCase):
  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    self._old_path = mav.PATH
    mav.PATH = Path(self._dir.name) / "maverick_tune.json"
    mav._cache_mtime = None

  def tearDown(self):
    mav.PATH = self._old_path
    mav._cache_mtime = None
    self._dir.cleanup()

  def _controller(self, maverick=True):
    with patch("openpilot.common.bluepilot.is_bluepilot", return_value=maverick):
      c = mc.SmartCruiseControlMap()
    c.mem_params = type("P", (), {"get": staticmethod(lambda k: json.dumps(CURVE))})()
    return c

  def test_scale_velocities(self):
    out = mc.scale_velocities(CURVE, 1.6)
    self.assertAlmostEqual(out[0]["velocity"], 15.0 * (1.6 / 2.0) ** 0.5)
    self.assertEqual(mc.scale_velocities(CURVE, 2.0)[0]["velocity"], 15.0)
    self.assertEqual(mc.scale_velocities([{"junk": 1}, 5], 1.6), [])

  def test_maverick_switch_turns_it_on(self):
    c = self._controller()
    c.params = type("P", (), {"get_bool": staticmethod(lambda k: False)})()  # the sunnypilot toggle is off
    c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    self.assertTrue(c.enabled)
    mav.put("MavMapCurve", False)
    c.frame = 0
    c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    self.assertFalse(c.enabled)

  def test_curve_speed_uses_maverick_sideways_limit(self):
    mav.put("MavCurveLatAccel", 1.4)  # the owner's setting: the map uses 1.6
    c = self._controller()
    c.v_ego, c.a_ego = 25.0, 0.0
    c.update_calculations({c.gps_location_service: Gps()})
    self.assertAlmostEqual(c.mav_curve_v, 15.0 * (1.6 / 2.0) ** 0.5, places=3)

  def test_ramp_starts_earlier_than_stock(self):
    # at 25 m/s, 280 m before the curve: stock starts at ~206 m so has not started; the Maverick ramp has
    stock = self._controller(maverick=False)
    stock.v_ego = 25.0
    stock.update_calculations({stock.gps_location_service: Gps()})
    self.assertEqual(stock.v_target, 100.0)  # nothing to slow for yet

    mav.put("MavCurveLatAccel", 2.0)
    c = self._controller()
    c.v_ego = 25.0
    c.update_calculations({c.gps_location_service: Gps()})
    self.assertAlmostEqual(c.v_target, V_MAP, places=3)
    self.assertLess(TV_MAX, c.v_target)
    self.assertLess(c.v_target, 25.0)

  def test_ramp_formula_and_onset_distance(self):
    self.assertEqual((mc.MAP_RAMP_DECEL, mc.MAP_RAMP_LAG), (0.6, 1.0))
    v, tv, lead = 25.0, 15.0, 1.5
    # brakes from lag + lead + (v^2 - tv^2) / (2 x 0.6) before the point: 25 + 22.5 + 333.3 = 380.8 m
    d_on = v * mc.MAP_RAMP_LAG + tv * lead + (v ** 2 - tv ** 2) / (2 * mc.MAP_RAMP_DECEL)
    self.assertAlmostEqual(d_on, 25.0 + 22.5 + 400.0 / 1.2)
    self.assertGreater(mc.map_ramp_speed(v, tv, d_on + 1.0, lead), v)
    self.assertLess(mc.map_ramp_speed(v, tv, d_on - 1.0, lead), v)
    for d in (0.0, 20.0, 47.5):  # within lag + lead: the curve speed itself, never below
      self.assertAlmostEqual(mc.map_ramp_speed(v, tv, d, lead), tv)
    self.assertAlmostEqual(mc.map_ramp_speed(v, tv, 200.0, lead), (tv ** 2 + 1.2 * (200.0 - 47.5)) ** 0.5)

  def test_ramp_far_curve_no_target(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._controller()
    c.mem_params = type("P", (), {"get": staticmethod(lambda k: json.dumps(
      [{"latitude": 600 / mc.R * mc.TO_DEGREES, "longitude": 0.0, "velocity": 15.0}]))})()
    for _ in range(3):
      c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    self.assertEqual(c.v_target, 0.0)
    self.assertEqual(c.state, mc.MapState.enabled)
    self.assertEqual(c.output_v_target, mc.V_CRUISE_UNSET)

  def test_map_sideways_accel_setting_plus_0_2_capped_at_1_8(self):
    """2026-12-16: the map uses Curve Speed + 0.2, at most 1.8 (it was capped at 1.4 from 2026-12-15)."""
    self.assertEqual((mc.MAP_LAT_ACCEL_MARGIN, mc.MAP_LAT_ACCEL_MAX), (0.2, 1.8))
    for setting, used in ((2.0, 1.8), (1.8, 1.8), (1.6, 1.8), (1.5, 1.7), (1.4, 1.6), (1.2, 1.4)):
      mav.put("MavCurveLatAccel", setting)
      self.assertAlmostEqual(mc._maverick_map_settings()[1], used, msg=setting)
      c = self._controller()
      c.v_ego = 25.0
      c.update_calculations({c.gps_location_service: Gps()})
      self.assertAlmostEqual(c.mav_curve_v, 15.0 * (used / 2.0) ** 0.5, places=3, msg=setting)
    with patch.object(mav, "get", side_effect=OSError):  # unreadable settings: the default 1.6 + 0.2
      on, lat, lead, brake = mc._maverick_map_settings()
    self.assertAlmostEqual(lat, 1.8)
    self.assertAlmostEqual(lead, 1.5)

  def test_ramp_fault_falls_back_to_the_step_and_logs_once(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._controller()
    with patch.object(mc, "map_ramp_speed", side_effect=ValueError("boom")), \
         patch.object(mc.cloudlog, "exception") as log:
      for _ in range(3):
        c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    self.assertEqual(log.call_count, 1)
    self.assertFalse(c.mav_ramp)
    self.assertAlmostEqual(c.v_target, TV_MAX, places=3)  # the step to the curve speed, as before
    self.assertAlmostEqual(c.mav_curve_v, TV_MAX, places=3)
    self.assertEqual(c.state, mc.MapState.turning)

  def test_default_lead_time_is_1_5_s(self):
    self.assertAlmostEqual(mav.get("MavCurveLeadTime"), 1.5)  # no file: the default
    c = self._controller()
    self.assertAlmostEqual(c.target_offset, 1.5)


class TestMapNeedsCamera(unittest.TestCase):
  """MavMapNeedsCamera: the map's curve speed applies only while the camera also predicts a curve."""
  setUp = TestMaverickMapCurve.setUp
  tearDown = TestMaverickMapCurve.tearDown
  _controller = TestMaverickMapCurve._controller

  def _turning(self):
    c = self._controller()
    for _ in range(3):  # disabled -> enabled -> turning (the curve is in range at 25 m/s)
      c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    return c

  def step(self, c, pred, long_enabled=True):
    c.update({c.gps_location_service: Gps()}, long_enabled, False, 25.0, 0.0, 25.0)
    c.apply_camera_gate(pred)
    return c.output_v_target

  def test_map_curve_held_until_the_camera_sees_it(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    self.assertEqual(c.state, mc.MapState.turning)
    self.assertEqual(self.step(c, 0.9), mc.V_CRUISE_UNSET)  # phantom: camera sees a gentle bend at most
    self.assertTrue(c.camera_gated)
    self.assertFalse(c.is_active)
    self.assertEqual(c.state, mc.MapState.turning)  # the map still wants it, for the logs
    self.assertEqual(self.step(c, 1.47), mc.V_CRUISE_UNSET)  # route 00000008's phantom peaked at 1.47
    self.assertAlmostEqual(self.step(c, 1.5), V_MAP, places=3)  # camera confirms
    self.assertTrue(c.is_active)
    self.assertFalse(c.camera_gated)

  def test_gate_thresholds(self):
    self.assertEqual((mc.CAMERA_CURVE_ON, mc.CAMERA_CURVE_OFF), (1.5, 1.0))

  def test_hysteresis(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    self.step(c, 1.5)
    for pred in (1.45, 1.2, 1.05, 1.0):  # stays on down to CAMERA_CURVE_OFF
      self.assertAlmostEqual(self.step(c, pred), V_MAP, places=3, msg=pred)
    self.assertEqual(self.step(c, 0.99), mc.V_CRUISE_UNSET)
    self.assertEqual(self.step(c, 1.3), mc.V_CRUISE_UNSET)  # back on only at CAMERA_CURVE_ON
    self.assertEqual(self.step(c, 1.49), mc.V_CRUISE_UNSET)
    self.assertAlmostEqual(self.step(c, 1.5), V_MAP, places=3)

  def test_setting_off_is_map_alone(self):
    mav.put("MavCurveLatAccel", 2.0)
    mav.put("MavMapNeedsCamera", False)
    c = self._turning()
    self.assertAlmostEqual(self.step(c, 0.0), V_MAP, places=3)
    self.assertFalse(c.camera_gated)

  def test_stock_sunnypilot_is_not_gated(self):
    c = self._controller(maverick=False)
    c.long_enabled, c.is_active, c.output_v_target = True, True, 15.0
    c.apply_camera_gate(0.0)
    self.assertTrue(c.is_active)
    self.assertEqual(c.output_v_target, 15.0)

  def test_disengaged_or_nan_closes_the_gate(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    self.step(c, 2.0)
    self.step(c, 2.0, long_enabled=False)
    self.assertFalse(c.camera_sees_curve)
    c = self._turning()
    self.assertEqual(self.step(c, float("nan")), mc.V_CRUISE_UNSET)

  def test_smart_cruise_control_feeds_the_vision_prediction(self):
    from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.smart_cruise_control import SmartCruiseControl
    scc = SmartCruiseControl.__new__(SmartCruiseControl)
    calls = []
    scc.map = type("M", (), {"update": lambda *a: None, "apply_camera_gate": lambda s, p, k=None: calls.append((p, k))})()
    scc.vision = type("V", (), {"update": lambda *a: None, "max_pred_lat_acc": 1.7, "mav_max_pred_curvature": 0.003})()
    scc.update(None, True, False, 25.0, 0.0, 25.0)
    self.assertEqual(calls, [(1.7, 0.003)])


class TestMapAgreementGate(unittest.TestCase):
  """2026-12-16: the map acts only while the camera's sharpest predicted curvature is at least 0.65 x the map curve's,
  until it falls below 0.50 x (drive b's phantom peaked at 0.58, routes 5/8's at 0.60; the real freeway curve reached
  0.95-1.48)."""
  setUp = TestMaverickMapCurve.setUp
  tearDown = TestMaverickMapCurve.tearDown
  _controller = TestMaverickMapCurve._controller
  _turning = TestMapNeedsCamera._turning

  K_MAP = 1.8 / TV_MAX ** 2  # = mapd's 2.0 / 15^2: the curvature does not depend on the sideways limit

  def step(self, c, ratio, pred=1.0, long_enabled=True):
    c.update({c.gps_location_service: Gps()}, long_enabled, False, 25.0, 0.0, 25.0)
    c.apply_camera_gate(pred, ratio * self.K_MAP)
    return c.output_v_target

  def test_constants(self):
    self.assertEqual((mc.MAP_GATE_ON, mc.MAP_GATE_OFF), (0.65, 0.50))

  def test_phantom_held_real_curve_through_with_hysteresis(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    for r in (0.0, 0.3, 0.58, 0.60, 0.64):  # phantoms peaked at 0.58-0.60
      self.assertEqual(self.step(c, r), mc.V_CRUISE_UNSET, msg=r)
      self.assertTrue(c.camera_gated)
    self.assertAlmostEqual(c.mav_gate_ratio, 0.64, places=6)
    self.assertAlmostEqual(c.mav_curve_k, self.K_MAP, places=9)
    self.assertAlmostEqual(self.step(c, 0.65), V_MAP, places=3)
    for r in (0.6, 0.55, 0.50):  # the camera flickers: stays open down to 0.50
      self.assertAlmostEqual(self.step(c, r), V_MAP, places=3, msg=r)
    self.assertEqual(self.step(c, 0.49), mc.V_CRUISE_UNSET)
    self.assertEqual(self.step(c, 0.62), mc.V_CRUISE_UNSET)  # back on only at 0.65
    self.assertAlmostEqual(self.step(c, 1.2), V_MAP, places=3)

  def test_agreement_decides_not_the_lateral_accel(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    self.assertAlmostEqual(self.step(c, 1.0, pred=0.5), V_MAP, places=3)  # p97 low, curvature agrees: acts
    c = self._turning()
    self.assertEqual(self.step(c, 0.4, pred=2.5), mc.V_CRUISE_UNSET)  # p97 high, curvature disagrees: held

  def test_no_camera_curvature_uses_the_lateral_accel_gate(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    c.apply_camera_gate(1.5, float("nan"))  # the vision addition failed: NaN curvature
    self.assertAlmostEqual(c.output_v_target, V_MAP, places=3)
    c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    c.apply_camera_gate(0.9, float("nan"))
    self.assertEqual(c.output_v_target, mc.V_CRUISE_UNSET)

  def test_disengaged_closes_it(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    self.step(c, 1.0)
    self.step(c, 1.0, long_enabled=False)
    self.assertFalse(c.camera_sees_curve)

  def test_gate_fault_falls_back_to_the_lateral_accel_gate_and_logs_once(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    with patch.object(mc.SmartCruiseControlMap, "_agreement_gate", side_effect=ZeroDivisionError("boom")), \
         patch.object(mc.cloudlog, "exception") as log:
      self.assertEqual(self.step(c, 1.0, pred=0.9), mc.V_CRUISE_UNSET)  # p97 gate: 0.9 is no curve
      self.assertAlmostEqual(self.step(c, 1.0, pred=1.5), V_MAP, places=3)
      self.step(c, 1.0, pred=1.5)
    self.assertEqual(log.call_count, 1)
    self.assertFalse(c.mav_agree_gate)

  def test_with_capnp_plan_from_the_vision_controller(self):
    """The curvature the gate reads comes from SCC-V on the modelV2 reader plannerd gets."""
    from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import vision_controller as vc
    from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.tests.test_maverick_vision_curve import \
      capnp_sm, plan
    mav.put("MavCurveLatAccel", 2.0)
    with patch("openpilot.common.bluepilot.is_bluepilot", return_value=True):
      v = vc.SmartCruiseControlVision()
    v.params = type("P", (), {"get_bool": staticmethod(lambda k: False)})()
    msgs = capnp_sm(plan(25.0, 50.0, 1e9, 0.8 * self.K_MAP))
    with patch("openpilot.common.bluepilot.is_bluepilot", return_value=True):
      v.update(msgs, True, False, 25.0, 0.0, 30.0)
    c = self._turning()
    c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    c.apply_camera_gate(v.max_pred_lat_acc, v.mav_max_pred_curvature)
    self.assertAlmostEqual(c.mav_gate_ratio, 0.8, places=3)
    self.assertAlmostEqual(c.output_v_target, V_MAP, places=3)


def _as_lists(msgs: dict) -> dict:
  """The same messages as plain Python objects and lists (what the other tests feed)."""
  out = {}
  for k, m in msgs.items():
    if k == "modelV2":
      out[k] = NS(position=NS(x=list(m.position.x)), velocity=NS(x=list(m.velocity.x)),
                  orientationRate=NS(z=list(m.orientationRate.z)))
    elif k == "controlsState":
      out[k] = NS(curvature=float(m.curvature))
    else:
      out[k] = NS(latitude=float(m.latitude), longitude=float(m.longitude))
  return out


class LiveTypes(unittest.TestCase):
  """SmartCruiseControl (camera and map) on the types plannerd really gets: capnp readers for modelV2, controlsState
  and the GPS message from SubMaster, and the curve list as the string mapd writes to the MapTargetVelocities param
  (here a real Params store in a temporary folder, never the device's own). Each frame is also run on plain-list
  copies of the same messages, and both must give exactly the same targets, gate state and ratio."""
  def setUp(self):
    TestMaverickMapCurve.setUp(self)
    mav.PATH.write_text(json.dumps({"MavCurveLatAccel": 1.4}))  # drive b's setting: the map uses 1.6
    mav._cache_mtime = None
    self._pdir = tempfile.TemporaryDirectory()

  def tearDown(self):
    self._pdir.cleanup()
    TestMaverickMapCurve.tearDown(self)

  def scc_pair(self, curve_list, gps_key):
    from openpilot.common.params import Params
    from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.smart_cruise_control import SmartCruiseControl
    store = Params(self._pdir.name)
    store.put("MapTargetVelocities", json.dumps(curve_list), block=True)
    text = store.get("MapTargetVelocities")
    self.assertEqual(json.loads(text), curve_list)
    pair = []
    for mem in (store, NS(get=lambda k: text)):
      with patch("openpilot.common.bluepilot.is_bluepilot", return_value=True):
        scc = SmartCruiseControl()
      scc.vision.params = scc.map.params = NS(get_bool=lambda k: False)  # the Maverick switches (default on) decide
      scc.map.mem_params = mem
      scc.map.gps_location_service = gps_key
      pair.append(scc)
    return pair

  def run_pair(self, pair, frames, v_cruise=30.0):
    """frames: (msgs of capnp readers, v_ego). Returns the per-frame trace of the reader run."""
    trace = []
    for msgs, v_ego in frames:
      out = []
      for scc, m in zip(pair, (msgs, _as_lists(msgs)), strict=True):
        with patch("openpilot.common.bluepilot.is_bluepilot", return_value=True):
          scc.update(m, True, False, v_ego, 0.0, v_cruise)
        r = scc.map.mav_gate_ratio
        out.append((scc.map.output_v_target, scc.map.camera_sees_curve, scc.map.mav_curve_v, -1.0 if r != r else r,
                    scc.vision.output_v_target, scc.vision.mav_max_pred_curvature))
      self.assertEqual(out[0], out[1])  # readers and lists agree exactly
      trace.append((v_ego,) + out[0])
    for scc in pair:  # no guard fired
      self.assertTrue(scc.map.mav_ramp and scc.map.mav_agree_gate and scc.vision.maverick and scc.vision.mav_hold)
    return trace


class TestMapOnCapnpReaders(LiveTypes):
  def test_ramp_and_gate_on_schema_built_readers(self):
    import openpilot.cereal.messaging as messaging
    from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.tests.test_maverick_vision_curve import \
      capnp_sm, plan
    k_map = 2.0 / 15.0 ** 2  # the map curve's curvature (mapd: 15 m/s at 2.0)
    pair = self.scc_pair(CURVE, "gpsLocationExternal")
    frames, s, v = [], 0.0, 25.0
    while s < 240.0:
      g = messaging.new_message("gpsLocationExternal")
      g.gpsLocationExternal.latitude = s / mc.R * mc.TO_DEGREES
      g.gpsLocationExternal.longitude = 0.0
      # the camera sees the curve once it is within 150 m, at 0.9 x the map's curvature
      msgs = capnp_sm(plan(v, max(280.0 - s, 0.0), 1e9, 0.9 * k_map) if 280.0 - s < 150.0 else plan(v))
      msgs["gpsLocationExternal"] = messaging.log_from_bytes(g.to_bytes()).gpsLocationExternal
      frames.append((msgs, v))
      s += v * 0.05
    trace = self.run_pair(pair, frames)
    acting = [t for t in trace if t[1] < t[0]]
    self.assertTrue(acting, "the map never slowed the truck")
    self.assertTrue(all(t[2] for t in acting))  # it acts only with the gate open
    self.assertAlmostEqual(max(t[4] for t in trace), 0.9, places=2)
    self.assertTrue(any(t[1] == mc.V_CRUISE_UNSET and t[3] > 0 for t in trace))  # held while the camera did not see it


@unittest.skipUnless(os.environ.get("MAV_CURVE_RLOG"), "set MAV_CURVE_RLOG to an rlog with a curve (route b seg 8)")
class TestMapOnLoggedMessages(LiveTypes):
  """Real logged modelV2, controlsState, carState and GPS messages up to the sharpest curve of the file, with an
  accurate map curve point placed at the GPS position of that curve's apex (the curve list itself is not logged).
  Run with MAV_CURVE_RLOG=/data/media/0/realdata/<route b>--8/rlog.zst (the freeway curve E2)."""
  def test_real_curve_on_logged_readers(self):
    from openpilot.tools.lib.logreader import LogReader
    msgs = sorted(LogReader(os.environ["MAV_CURVE_RLOG"]), key=lambda m: m.logMonoTime)
    gps_key = "gpsLocationExternal" if any(m.which() == "gpsLocationExternal" for m in msgs) else "gpsLocation"
    latest, frames, apex = {}, [], (0.0, None, None, 0)
    for m in msgs:
      w = m.which()
      if w in ("carState", "controlsState", gps_key, "modelV2"):
        latest[w] = getattr(m, w)
      if w == "controlsState" and "carState" in latest and gps_key in latest:
        lat = latest["carState"].vEgo ** 2 * abs(latest["controlsState"].curvature)
        if lat > apex[0]:
          apex = (lat, abs(latest["controlsState"].curvature), latest[gps_key], len(frames))
      if w == "modelV2" and len(latest) == 4:
        frames.append(({"modelV2": latest["modelV2"], "controlsState": latest["controlsState"],
                        gps_key: latest[gps_key]}, float(latest["carState"].vEgo)))
    lat_apex, k_apex, gps_apex, i_apex = apex
    self.assertGreater(lat_apex, 1.5, "no curve in this rlog")
    curve = [{"latitude": float(gps_apex.latitude), "longitude": float(gps_apex.longitude),
              "velocity": (mc.MAPD_TARGET_LAT_ACCEL / k_apex) ** 0.5}]
    trace = self.run_pair(self.scc_pair(curve, gps_key), frames[:i_apex])
    acting = [i for i, t in enumerate(trace) if t[1] < t[0]]
    self.assertTrue(acting, "the map ramp never acted before the apex")
    self.assertTrue(all(trace[i][2] for i in acting))
    opened = next(i for i, t in enumerate(trace) if t[2])
    self.assertLess(opened, len(trace) - 20, "the gate opened less than a second before the apex")
    self.assertGreater(max(t[4] for t in trace), 0.9)  # a real curve: the camera agrees with the map


if __name__ == "__main__":
  unittest.main()
