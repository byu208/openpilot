"""Maverick tune (byu208): gentle launch, rpm governor, standstill auto-resume (sunnypilot/car/ford/bluepilot/maverick_tune.py)."""
import unittest
from types import SimpleNamespace as NS

from opendbc.car.ford.values import CarControllerParams
from opendbc.sunnypilot.car.ford.bluepilot.maverick_tune import MaverickTune, RESUME_PRESS_FRAMES, RESUME_CYCLE_FRAMES, RESUME_MAX_CYCLES

MPH = 0.44704
INACTIVE = CarControllerParams.INACTIVE_GAS


def cc_sp(lead=None, **params):
  lead_ns = NS(**{"status": lead is not None, "dRel": 0.0, "vRel": 0.0, "vLead": 0.0, **(lead or {})})
  return NS(leadOne=lead_ns, params=[NS(key=k, value=v) for k, v in params.items()])


def cs(mph=0.0, a_ego=0.0, rpm=1500.0, standstill=False, gas=False, brake=False):
  return NS(engine_rpm=rpm, out=NS(vEgo=mph * MPH, aEgo=a_ego, gasPressed=gas, brakePressed=brake,
                                   cruiseState=NS(standstill=standstill)))


def cc(long_active=True, enabled=True, accel=0.0, cancel=False):
  return NS(longActive=long_active, enabled=enabled, actuators=NS(accel=accel), cruiseControl=NS(cancel=cancel))


class TestLaunchGovernor(unittest.TestCase):
  def setUp(self):
    self.mav = MaverickTune()

  def run_long(self, gas, frames=1, mph=0.0, rpm=1500.0, accel=None, **params):
    out = None
    for _ in range(frames):
      out = self.mav.update_long(cc(), cc_sp(**params), cs(mph, rpm=rpm), gas if accel is None else accel, gas, False)
    return out

  def test_launch_ramps_and_caps(self):
    _, gas = self.run_long(2.0)
    self.assertAlmostEqual(gas, 1.8 * 0.02)  # one step of jerk from a standstill
    _, gas = self.run_long(2.0, frames=200)
    self.assertAlmostEqual(gas, 1.6)  # launch max at 0 mph

  def test_launch_reaches_its_cap_within_a_second(self):
    _, gas = self.run_long(2.0, frames=45)  # 0.9 s at 50 Hz
    self.assertAlmostEqual(gas, 1.6)

  def test_cap_rises_with_speed(self):
    _, gas = self.run_long(2.0, frames=300, mph=45)
    self.assertAlmostEqual(gas, CarControllerParams.ACCEL_MAX)

  def test_setting_off_is_passthrough(self):
    self.assertEqual(self.run_long(2.0, MavLaunchGovernor=b"0"), (2.0, 2.0))

  def test_inactive_gas_passes(self):
    self.assertEqual(self.run_long(INACTIVE, accel=-1.0), (-1.0, INACTIVE))

  def test_rpm_governor_backs_off_and_releases(self):
    self.run_long(1.0, frames=200)
    _, gas = self.run_long(1.0, frames=25, rpm=3200)
    self.assertAlmostEqual(gas, 1.0 - 25 * 0.02)
    _, gas = self.run_long(1.0, frames=100, rpm=3200)
    self.assertEqual(gas, 0.0)  # coasts, never brakes
    _, gas = self.run_long(1.0, frames=1, rpm=2700)
    self.assertEqual(gas, 0.0)  # hysteresis: still held 300 rpm under the limit
    _, gas = self.run_long(1.0, frames=1, rpm=2500)
    self.assertAlmostEqual(gas, 1.8 * 0.02)  # released, ramps back in

  def test_rpm_limit_zero_disables(self):
    self.run_long(1.0, frames=200)
    _, gas = self.run_long(1.0, frames=50, rpm=6000, MavRpmLimit=b"0")
    self.assertAlmostEqual(gas, 1.0)

  def test_launch_ramp_setting(self):
    _, gas = self.run_long(2.0, MavLaunchJerk=b"1.6")
    self.assertAlmostEqual(gas, 1.6 * 0.02)

  def test_launch_ramp_setting_is_bounded(self):
    _, gas = self.run_long(2.0, MavLaunchJerk=b"50")
    self.assertAlmostEqual(gas, 2.0 * 0.02)  # LAUNCH_JERK_RANGE top

  def test_never_raises_request(self):
    for g in (-0.4, 0.0, 0.3, 1.5):
      with self.subTest(g=g):
        self.mav = MaverickTune()
        for mph in (0, 10, 30, 60):
          _, gas = self.run_long(g, frames=5, mph=mph)
          self.assertLessEqual(gas, g + 1e-9)


class TestAutoResume(unittest.TestCase):
  def setUp(self):
    self.mav = MaverickTune()

  def presses(self, frames, lead=None, accel=0.0, params=None, **kw):
    sp = cc_sp(lead, **(params or {}))
    return [self.mav.want_resume(cc(accel=accel), sp, cs(standstill=True, **kw)) for _ in range(frames)]

  def test_lead_pulling_away_pulses(self):
    p = self.presses(RESUME_CYCLE_FRAMES, {"dRel": 6.0, "vRel": 1.5, "vLead": 1.5})
    self.assertEqual(sum(p), RESUME_PRESS_FRAMES)
    self.assertTrue(p[0])

  def test_stopped_lead_no_press(self):
    self.assertFalse(any(self.presses(200, {"dRel": 4.0, "vRel": 0.0, "vLead": 0.0})))

  def test_no_lead_follows_planner(self):
    self.assertFalse(any(self.presses(50, accel=0.0)))
    self.assertTrue(any(self.presses(50, accel=0.6)))

  def test_brake_blocks(self):
    self.assertFalse(any(self.presses(50, {"dRel": 6.0, "vRel": 1.5, "vLead": 1.5}, brake=True)))

  def test_gives_up(self):
    p = self.presses(RESUME_CYCLE_FRAMES * (RESUME_MAX_CYCLES + 2), {"dRel": 6.0, "vRel": 1.5, "vLead": 1.5})
    self.assertEqual(sum(p), RESUME_PRESS_FRAMES * RESUME_MAX_CYCLES)

  def test_resume_speed_setting(self):
    lead = {"dRel": 6.0, "vRel": 0.5, "vLead": 0.6}
    self.assertTrue(any(self.presses(20, lead)))  # default 0.3 m/s
    self.mav = MaverickTune()
    self.assertFalse(any(self.presses(200, lead, params={"MavResumeLeadSpeed": b"1.0"})))

  def test_resume_gap_setting(self):
    lead = {"dRel": 1.0, "vRel": 1.5, "vLead": 1.5}
    self.assertFalse(any(self.presses(200, lead)))  # default 1.5 m
    self.mav = MaverickTune()
    self.assertTrue(any(self.presses(20, lead, params={"MavResumeLeadGap": b"0.75"})))

  def test_resume_gap_floor(self):
    lead = {"dRel": 0.4, "vRel": 1.5, "vLead": 1.5}
    self.assertFalse(any(self.presses(200, lead, params={"MavResumeLeadGap": b"0.1"})))  # clamped to 0.5 m

  def test_not_at_standstill(self):
    self.assertFalse(self.mav.want_resume(cc(), cc_sp({"dRel": 6.0, "vRel": 1.5, "vLead": 1.5}), cs(standstill=False)))


if __name__ == "__main__":
  unittest.main()
