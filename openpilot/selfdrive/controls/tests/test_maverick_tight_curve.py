"""Maverick tune (byu208): when "Curve Too Tight" is raised and dropped (selfdrive/controls/lib/maverick_tight_curve.py)."""
import unittest

from openpilot.selfdrive.controls.lib.maverick_tight_curve import CLEAR_S, DRIVER_QUIET_S, ENTER_RATIO, ENTER_S, TightCurveWarning

LIMIT = 0.02
DT = 0.01
OVER = LIMIT * ENTER_RATIO * 1.01


class TestTightCurveWarning(unittest.TestCase):
  def setUp(self):
    self.w = TightCurveWarning()

  def run_for(self, seconds, request=OVER, v=4.0, lat=True, pressed=False, dt=DT):
    """The time of the first change of the warning, or None."""
    before = self.w.active
    for i in range(1, round(seconds / dt) + 1):
      if self.w.update(request, LIMIT, v, lat, pressed, dt) != before:
        return round(i * dt, 3)
    return None

  def test_enters_after_the_time(self):
    self.assertAlmostEqual(self.run_for(2.0), ENTER_S, delta=DT)
    self.assertTrue(self.w.active)

  def test_either_direction(self):
    self.assertAlmostEqual(self.run_for(2.0, request=-OVER), ENTER_S, delta=DT)

  def test_margin(self):
    self.assertIsNone(self.run_for(5.0, request=LIMIT * ENTER_RATIO * 0.99))

  def test_a_spike_is_not_a_curve(self):
    for _ in range(10):
      self.assertIsNone(self.run_for(ENTER_S - 0.05))
      self.assertIsNone(self.run_for(0.05, request=LIMIT))
    self.assertFalse(self.w.active)

  def test_same_time_at_another_rate(self):
    self.assertAlmostEqual(self.run_for(2.0, dt=0.1), ENTER_S, delta=0.1)

  def test_clears_below_the_limit(self):
    self.run_for(1.0)
    self.assertIsNone(self.run_for(3.0, request=LIMIT * 1.01))  # between the limit and the margin: still too tight
    self.assertIsNone(self.run_for(CLEAR_S - 0.1, request=LIMIT * 0.9))
    self.assertIsNone(self.run_for(0.1))  # over again: the clear timer starts anew
    self.assertAlmostEqual(self.run_for(2.0, request=LIMIT * 0.9), CLEAR_S, delta=DT)

  def test_driver_steering_clears_at_once(self):
    self.run_for(1.0)
    self.assertEqual(self.run_for(1.0, pressed=True), DT)
    self.assertIsNone(self.run_for(3.0, pressed=True))

  def test_waits_after_the_driver_lets_go(self):
    self.run_for(1.0, pressed=True)
    self.assertAlmostEqual(self.run_for(3.0), DRIVER_QUIET_S, delta=DT)  # the curve goes on: say so then

  def test_short_dips_of_the_wheel_torque_do_not_flash_it(self):
    for _ in range(10):
      self.assertIsNone(self.run_for(0.5, pressed=True))
      self.assertIsNone(self.run_for(DRIVER_QUIET_S - 0.1))

  def test_lateral_inactive(self):
    self.assertIsNone(self.run_for(3.0, lat=False))
    self.assertAlmostEqual(self.run_for(3.0), ENTER_S, delta=DT)  # nothing counted while inactive
    self.assertEqual(self.run_for(1.0, lat=False), DT)

  def test_standstill(self):
    self.assertIsNone(self.run_for(60.0, v=0.0))
    self.assertIsNone(self.run_for(3.0, v=1.0))
    self.assertAlmostEqual(self.run_for(3.0, v=1.1), ENTER_S, delta=DT)
    self.assertEqual(self.run_for(1.0, v=0.5), DT)

  def test_nan_request(self):
    self.assertIsNone(self.run_for(3.0, request=float("nan")))
    self.run_for(1.0)
    self.assertTrue(self.w.active)


if __name__ == "__main__":
  unittest.main()
