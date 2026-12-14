"""Maverick tune (byu208): MavFastCalib, faster calibration re-learning after the device is re-seated."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.common import maverick_settings as mav
from openpilot.common.constants import CV
from openpilot.common.transformations.orientation import rot_from_euler, euler_from_rot
import openpilot.selfdrive.locationd.calibrationd as C

CAL = log.ExtrinsicsCalibration.Status
OLD = np.radians([0.0, 3.3, -0.92])  # saved calibration (roll, pitch, yaw)
NEW = np.radians([0.0, 3.3, -2.0])   # the mount after re-seating: 1.08 deg further right


class FakeParams:
  """Stands in for Params inside calibrationd: never touches /data/params."""
  store: dict = {}
  writes: list = []

  def get(self, key, block=False):
    return FakeParams.store.get(key)

  def put(self, key, dat, block=False):
    FakeParams.store[key] = dat
    FakeParams.writes.append(dat)


def saved(rpy=OLD, valid_blocks=50) -> bytes:
  msg = messaging.new_message('extrinsicsCalibration')
  msg.extrinsicsCalibration.validBlocks = valid_blocks
  msg.extrinsicsCalibration.rpyCalib = [float(x) for x in rpy]
  msg.extrinsicsCalibration.wideFromDeviceEuler = [0.0, 0.0, 0.0]
  msg.extrinsicsCalibration.height = [1.3]
  return msg.to_bytes()


def drive(c, true_rpy, samples, speed=C.MIN_SPEED_FILTER + 5, yaw_rate=0.0, speed_std=1e-3):
  """Feed cameraOdometry as a camera mounted at true_rpy sees it through the warp calibrationd publishes.
  Returns the published rpy after each completed block."""
  out = []
  for _ in range(samples):
    fed = c.get_smooth_rpy()
    resid = euler_from_rot(rot_from_euler(fed).T.dot(rot_from_euler(true_rpy)))
    c.handle_v_ego(speed)
    c.handle_cam_odom([speed, np.tan(resid[2]) * speed, -np.tan(resid[1]) * speed],
                      [0.0, 0.0, yaw_rate], [0.0, 0.0, 0.0], [speed_std] * 3,
                      [0.0, 0.0, 1.3], [1e-3] * 3)
    if c.idx == 0:
      out.append(c.get_smooth_rpy().copy())
  return out


class FastCalibBase(unittest.TestCase):
  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    self._old_path = mav.PATH
    mav.PATH = Path(self._dir.name) / "maverick_tune.json"
    mav._cache_mtime = None
    FakeParams.store = {}
    FakeParams.writes = []
    patcher = mock.patch.object(C, "Params", FakeParams)
    patcher.start()
    self.addCleanup(patcher.stop)

  def tearDown(self):
    mav.PATH = self._old_path
    mav._cache_mtime = None
    self._dir.cleanup()

  def setting(self, on: bool):
    mav.PATH.write_text(json.dumps({"MavFastCalib": on}))
    mav._cache_mtime = None

  def calibrator(self, valid_blocks=50, rpy=OLD):
    FakeParams.store["CalibrationParams"] = saved(rpy, valid_blocks)
    return C.Calibrator(param_put=True)


class TestSettingOff(FastCalibBase):
  """Off: the upstream restore, averaging and save rule."""

  def test_restore_is_upstream(self):
    self.setting(False)
    c = self.calibrator()
    self.assertFalse(c.fast_calib)
    self.assertEqual(c.valid_blocks, 50)
    self.assertEqual(c.block_idx, 0)
    self.assertEqual(len(c.get_valid_idxs()), 49)
    self.assertEqual(c.cal_status, CAL.calibrated)

  def test_follows_upstream_49_slot_average(self):
    self.setting(False)
    c = self.calibrator()
    outs = drive(c, NEW, C.BLOCK_SIZE * 10)
    for k, rpy in enumerate(outs, start=1):
      expected = OLD[2] + (NEW[2] - OLD[2]) * k / 49
      self.assertAlmostEqual(np.degrees(rpy[2]), np.degrees(expected), places=2)

  def test_saves_only_after_blocks_5_15_25(self):
    self.setting(False)
    c = self.calibrator()
    blocks_at_write = []
    for _ in range(30):
      n = len(FakeParams.writes)
      drive(c, NEW, C.BLOCK_SIZE)
      if len(FakeParams.writes) > n:
        blocks_at_write.append(c.block_idx)
    self.assertEqual(blocks_at_write, [5, 15, 25])

  def test_default_is_on_and_off_needs_the_file(self):
    self.assertTrue(self.calibrator().fast_calib)
    self.setting(False)
    self.assertFalse(self.calibrator().fast_calib)


class TestSettingOn(FastCalibBase):

  def test_calibrated_from_the_start(self):
    c = self.calibrator()
    self.assertTrue(c.fast_calib)
    self.assertEqual(c.valid_blocks, C.FAST_CALIB_BLOCKS)
    self.assertEqual(c.block_idx, 0)
    self.assertEqual(len(c.get_valid_idxs()), C.FAST_CALIB_BLOCKS - 1)  # a 15-slot window
    self.assertEqual(c.cal_status, CAL.calibrated)
    np.testing.assert_allclose(c.rpy, OLD, atol=1e-12)
    msg = c.get_msg(True).extrinsicsCalibration
    self.assertEqual(msg.calStatus, CAL.calibrated)
    self.assertEqual(msg.calPerc, 100)
    self.assertEqual(FakeParams.writes, [])  # nothing written at start

  def test_stays_calibrated_and_converges(self):
    c = self.calibrator()
    outs = drive(c, NEW, C.BLOCK_SIZE * 60)
    window = C.FAST_CALIB_BLOCKS - 1
    for k, rpy in enumerate(outs[:window], start=1):  # each new block replaces one saved slot
      expected = OLD[2] + (NEW[2] - OLD[2]) * k / window
      self.assertAlmostEqual(np.degrees(rpy[2]), np.degrees(expected), places=2)
    self.assertEqual(c.cal_status, CAL.calibrated)
    # all of it after 15 blocks = 75 s of qualifying driving (upstream: 49 blocks), and it stays there
    for rpy in outs[window - 1:]:
      self.assertAlmostEqual(np.degrees(rpy[2]), np.degrees(NEW[2]), places=2)
    self.assertEqual(c.valid_blocks, C.INPUTS_WANTED)  # the window grows back to 50

  def test_status_never_leaves_calibrated(self):
    c = self.calibrator()
    for _ in range(60 * C.BLOCK_SIZE // 10):
      drive(c, NEW, 10)
      self.assertEqual(c.cal_status, CAL.calibrated)

  def test_step_per_block_is_at_most_a_fifteenth(self):
    c = self.calibrator()
    outs = [OLD] + drive(c, NEW, C.BLOCK_SIZE * 50)
    steps = np.abs(np.diff([np.degrees(o[2]) for o in outs]))
    change = abs(np.degrees(NEW[2] - OLD[2]))
    self.assertLessEqual(steps.max(), change / (C.FAST_CALIB_BLOCKS - 1) + 1e-3)
    self.assertLess(steps.max(), 0.1)

  def test_output_only_changes_at_block_ends(self):
    c = self.calibrator()
    drive(c, NEW, C.BLOCK_SIZE + 1)
    before = c.get_smooth_rpy().copy()
    drive(c, NEW, C.BLOCK_SIZE - 2)
    np.testing.assert_array_equal(before, c.get_smooth_rpy())

  def test_small_saved_window_is_restored_as_upstream(self):
    for vb in (1, 4, 5, 10, 16):
      c = self.calibrator(valid_blocks=vb)
      self.assertEqual((c.valid_blocks, c.block_idx), (vb, 0), vb)
    self.assertEqual(self.calibrator(valid_blocks=17).valid_blocks, C.FAST_CALIB_BLOCKS)

  def test_without_param_put_the_setting_is_ignored(self):
    c = C.Calibrator(param_put=False)
    self.assertFalse(c.fast_calib)
    self.assertEqual(c.valid_blocks, 0)


class TestLimitsUntouched(FastCalibBase):

  def test_constants(self):
    self.assertEqual(C.MAX_ALLOWED_YAW_SPREAD, np.radians(2))
    self.assertEqual(C.MAX_ALLOWED_PITCH_SPREAD, np.radians(4))
    self.assertEqual(C.MIN_SPEED_FILTER, 15 * CV.MPH_TO_MS)
    self.assertEqual(C.MAX_YAW_RATE_FILTER, np.radians(2))
    self.assertEqual(C.MAX_VEL_ANGLE_STD, np.radians(0.25))
    self.assertEqual(C.MAX_HEIGHT_STD, np.exp(-3.5))
    self.assertEqual((C.INPUTS_NEEDED, C.INPUTS_WANTED, C.BLOCK_SIZE, C.SMOOTH_CYCLES), (5, 50, 100, 10))
    np.testing.assert_array_equal(C.YAW_LIMITS, [-0.06912048084718224, 0.06912048084718235])
    self.assertGreaterEqual(C.FAST_CALIB_BLOCKS, C.INPUTS_NEEDED)

  def test_sample_filters_still_reject(self):
    for kwargs in ({"speed": C.MIN_SPEED_FILTER - 1}, {"yaw_rate": C.MAX_YAW_RATE_FILTER}, {"speed_std": 1e3}):
      c = self.calibrator()
      drive(c, NEW, C.BLOCK_SIZE * 5, **kwargs)
      self.assertEqual((c.valid_blocks, c.block_idx, c.idx), (C.FAST_CALIB_BLOCKS, 0, 0), kwargs)
      np.testing.assert_allclose(c.rpy, OLD, atol=1e-12)

  def test_spread_limit_still_triggers_recalibration(self):
    c = self.calibrator()
    far = OLD + np.array([0.0, 0.0, C.MAX_ALLOWED_YAW_SPREAD * 1.1])
    drive(c, far, C.BLOCK_SIZE + 10)
    self.assertEqual(c.cal_status, CAL.recalibrating)
    self.assertEqual(c.valid_blocks, 0)

  def test_spread_below_limit_does_not(self):
    c = self.calibrator()
    near = OLD + np.array([0.0, 0.0, C.MAX_ALLOWED_YAW_SPREAD * 0.9])
    drive(c, near, C.BLOCK_SIZE * 3)
    self.assertEqual(c.cal_status, CAL.calibrated)


class TestSaving(FastCalibBase):

  def test_saves_after_every_second_block(self):
    c = self.calibrator()
    blocks_at_write = []
    for _ in range(12):
      n = len(FakeParams.writes)
      drive(c, NEW, C.BLOCK_SIZE)
      if len(FakeParams.writes) > n:
        blocks_at_write.append(c.block_idx)
    self.assertEqual(blocks_at_write, [1, 3, 5, 7, 9, 11])

  def test_saved_value_is_the_published_value_and_restores_as_16_blocks(self):
    c = self.calibrator()
    drive(c, NEW, C.BLOCK_SIZE * 21)
    with log.Event.from_bytes(FakeParams.writes[-1]) as m:
      saved_rpy = np.array(m.extrinsicsCalibration.rpyCalib)
      self.assertEqual(m.extrinsicsCalibration.validBlocks, 21)
      self.assertEqual(m.extrinsicsCalibration.calStatus, CAL.calibrated)
    np.testing.assert_allclose(saved_rpy, c.get_smooth_rpy(), atol=1e-9)
    c2 = C.Calibrator(param_put=True)  # next boot
    self.assertEqual((c2.valid_blocks, c2.block_idx), (C.FAST_CALIB_BLOCKS, 0))
    np.testing.assert_allclose(c2.rpy, saved_rpy, atol=1e-9)

  def test_fresh_calibration_saves_nothing_extra_until_calibrated(self):
    FakeParams.store = {}
    c = C.Calibrator(param_put=True)
    self.assertEqual(c.cal_status, CAL.uncalibrated)
    blocks_at_write = []
    for _ in range(9):
      n = len(FakeParams.writes)
      drive(c, NEW, C.BLOCK_SIZE)
      if len(FakeParams.writes) > n:
        blocks_at_write.append(c.block_idx)
    # first block only seeds; nothing saved before block 5 (the upstream first save)
    self.assertEqual(blocks_at_write, [5, 7])


if __name__ == "__main__":
  unittest.main()
