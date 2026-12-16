"""Maverick tune (byu208): controlsd_ext runs the left-lane shift on modelV2 frames and publishes it every frame."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from openpilot.common import maverick_settings as mav
from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt


def _model(lane_change=0):
  lines = [SimpleNamespace(y=[y] * 33) for y in (-2.8, -1.8, 1.8, 5.4)]
  return SimpleNamespace(laneLines=lines, laneLineProbs=[0.1, 0.95, 0.95, 0.9],
                         roadEdges=[SimpleNamespace(y=[-2.6] * 33), SimpleNamespace(y=[9.5] * 33)], roadEdgeStds=[0.3, 0.4],
                         meta=SimpleNamespace(laneChangeState=SimpleNamespace(raw=lane_change)))


class FakeSM:
  def __init__(self, model=None, v=25.0, blinker=False, updated=True):
    self.updated = {"modelV2": updated}
    self.data = {"modelV2": model or _model(), "carState": SimpleNamespace(vEgo=v, leftBlinker=blinker, rightBlinker=False)}

  def __getitem__(self, key):
    return self.data[key]


def _entries(ext, sm, own=b"0.0"):
  return {e["key"]: e["value"] for e in ext.mav_left_lane_entries(sm, [{"key": "custom_path_offset_curv", "value": own}])}


class TestLeftLanePublish(unittest.TestCase):
  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    self._old_path = mav.PATH
    mav.PATH = Path(self._dir.name) / "maverick_tune.json"
    mav._cache_mtime = None
    self.ext = ControlsExt.__new__(ControlsExt)  # the method needs only its own state
    self.ext.mav_lat_active = True

  def tearDown(self):
    mav.PATH = self._old_path
    mav._cache_mtime = None
    self._dir.cleanup()

  def run_frames(self, n, **kw):
    e = None
    for _ in range(n):
      e = _entries(self.ext, FakeSM(**{k: v for k, v in kw.items() if k != "own"}), own=kw.get("own", b"0.0"))
    return e

  def test_activates_and_publishes(self):
    e = self.run_frames(39)
    self.assertEqual(e["MavLeftLaneActive"], b"0")
    e = self.run_frames(100)
    self.assertEqual(e["MavLeftLaneActive"], b"1")
    self.assertAlmostEqual(float(e["MavLeftLaneShift"]), 0.25)
    self.assertEqual(e["MavLeftLaneLowSpeed"], b"0")

  def test_low_speed_switch_reaches_the_detector_and_the_car_code(self):
    mav.put("MavLeftLaneLowSpeed", True)
    mav._cache_mtime = None
    e = self.run_frames(100, v=4.0)
    self.assertEqual((e["MavLeftLaneActive"], e["MavLeftLaneLowSpeed"]), (b"1", b"1"))
    e = self.run_frames(200, v=0.0)  # held through a stop
    self.assertEqual(e["MavLeftLaneActive"], b"1")

  def test_low_speed_off_needs_9_mps(self):
    self.assertEqual(self.run_frames(200, v=4.0)["MavLeftLaneActive"], b"0")

  def test_only_model_frames_advance_it(self):
    self.run_frames(39)
    e = self.run_frames(500, updated=False)  # controlsd's 100 Hz frames between model frames
    self.assertEqual(e["MavLeftLaneActive"], b"0")
    self.assertEqual(self.run_frames(1)["MavLeftLaneActive"], b"1")

  def test_owner_offset_is_read_from_the_published_params(self):
    e = self.run_frames(200, own=b"-0.4")  # allowed 0.50 at 3.6 m
    self.assertAlmostEqual(float(e["MavLeftLaneShift"]), 0.10)

  def test_lateral_inactive_or_blinker(self):
    self.ext.mav_lat_active = False
    self.assertEqual(self.run_frames(200)["MavLeftLaneShift"], b"0.0000")
    self.ext.mav_lat_active = True
    self.assertEqual(self.run_frames(200, blinker=True)["MavLeftLaneShift"], b"0.0000")

  def test_switch_off_publishes_zero(self):
    self.run_frames(200)
    mav.put("MavLeftLaneBias", False)
    mav._cache_mtime = None
    e = self.run_frames(1)
    self.assertEqual((e["MavLeftLaneActive"], e["MavLeftLaneShift"]), (b"0", b"0.0000"))

  def test_error_publishes_no_shift(self):
    self.run_frames(200)
    bad = FakeSM()
    bad.data["carState"] = None  # .vEgo raises
    e = _entries(self.ext, bad)
    self.assertEqual((e["MavLeftLaneActive"], e["MavLeftLaneShift"]), (b"0", b"0.0000"))

  def test_error_switches_it_off_for_the_run_and_logs_once(self):
    from unittest.mock import patch
    from openpilot.sunnypilot.selfdrive.controls import controlsd_ext
    self.run_frames(200)
    bad = FakeSM()
    bad.data["carState"] = None
    with patch.object(controlsd_ext.cloudlog, "exception") as log:
      _entries(self.ext, bad)
      _entries(self.ext, bad)
      e = self.run_frames(300)  # good frames again: stays off, no more log lines
    self.assertEqual(log.call_count, 1)
    self.assertEqual((e["MavLeftLaneActive"], e["MavLeftLaneShift"]), (b"0", b"0.0000"))

  def test_capnp_model_frame(self):
    # the detector reads the same reader types controlsd gets from SubMaster (not only SimpleNamespace)
    import openpilot.cereal.messaging as messaging
    from openpilot.selfdrive.controls.lib.maverick_left_lane import model_frame
    m = messaging.new_message("modelV2")
    md = m.modelV2
    ll = md.init("laneLines", 4)
    for line, y in zip(ll, (-2.8, -1.8, 1.8, 5.4), strict=True):
      line.x = [float(i) for i in range(33)]
      line.y = [y] * 33
    md.laneLineProbs = [0.1, 0.95, 0.95, 0.9]
    re = md.init("roadEdges", 2)
    for edge, y in zip(re, (-2.6, 9.5), strict=True):
      edge.x = [float(i) for i in range(33)]
      edge.y = [y] * 33
    md.roadEdgeStds = [0.3, 0.4]
    reader = messaging.log_from_bytes(m.to_bytes()).modelV2
    f = model_frame(reader)
    self.assertIsNotNone(f)
    self.assertAlmostEqual(f.ll_y[1], -1.8, places=5)
    self.assertFalse(f.lane_change)
    e = None
    for _ in range(140):
      e = _entries(self.ext, FakeSM(model=reader))
    self.assertEqual(e["MavLeftLaneActive"], b"1")

  def test_works_without_init(self):
    ext = ControlsExt.__new__(ControlsExt)  # no mav_left_lane, no mav_lat_active: publishes, never active
    e = {x["key"]: x["value"] for x in ext.mav_left_lane_entries(FakeSM(), [])}
    self.assertEqual(e["MavLeftLaneShift"], b"0.0000")


if __name__ == "__main__":
  unittest.main()
