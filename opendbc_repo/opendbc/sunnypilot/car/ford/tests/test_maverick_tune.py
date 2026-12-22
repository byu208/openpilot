"""Maverick tune (byu208): gentle launch, rpm governor, standstill auto-resume (sunnypilot/car/ford/bluepilot/maverick_tune.py)."""
import unittest
from types import SimpleNamespace as NS

from opendbc.car.ford.values import CarControllerParams
from opendbc.sunnypilot.car.ford.bluepilot.maverick_tune import MaverickTune, RESUME_PRESS_FRAMES, RESUME_CYCLE_FRAMES, RESUME_MAX_CYCLES

MPH = 0.44704
INACTIVE = CarControllerParams.INACTIVE_GAS
# engine rpm at 50 Hz through a logged full-gas climb in third gear, 16 to 23 mph
LOGGED_CLIMB = [
  2500, 2510, 2526, 2536, 2560, 2586, 2608, 2616, 2640, 2660, 2676, 2680, 2690, 2704, 2712, 2726,
  2730, 2752, 2772, 2794, 2818, 2848, 2860, 2880, 2894, 2906, 2914, 2930, 2936, 2946, 2952, 2960,
  2970, 2986, 2992, 3012, 3018, 3026, 3042, 3046, 3058, 3064, 3086, 3098, 3108, 3130, 3134, 3142,
  3156, 3166, 3180, 3200, 3204, 3224, 3230, 3240, 3250, 3258, 3262, 3276, 3302, 3310, 3328, 3348,
  3352, 3360, 3364, 3368, 3374, 3374, 3380, 3388, 3404, 3410, 3416, 3432, 3434, 3440, 3440, 3440,
]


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

  def climb(self, rpm_from, rpm_to, per_s, gas=2.0, mph=20, **params):
    """Engine speed rising at a steady rate: [(rpm, gas sent)] at 50 Hz, after 4 s at rpm_from with the gas at its request."""
    self.run_long(gas, frames=200, mph=mph, rpm=rpm_from, **params)
    out, rpm = [], rpm_from
    while rpm < rpm_to:
      rpm += per_s * 0.02
      out.append((rpm, self.run_long(gas, mph=mph, rpm=rpm, **params)[1]))
    return out

  def test_rpm_governor_backs_off_and_releases(self):
    self.run_long(1.0, frames=200, rpm=2500)
    _, gas = self.run_long(1.0, frames=8, rpm=3200)  # over the limit, however it got there
    self.assertAlmostEqual(gas, 0.6)  # 2.5 m/s^3 down to the light gas
    _, gas = self.run_long(1.0, frames=10, rpm=3200)
    self.assertAlmostEqual(gas, 0.4)  # then 1.0 m/s^3
    _, gas = self.run_long(1.0, frames=100, rpm=3200)
    self.assertEqual(gas, 0.0)  # coasts, never brakes
    for k in range(250):  # no upshift: the rpm sinks at 100 rpm/s to 2700
      _, gas = self.run_long(1.0, rpm=3200 - 2 * (k + 1))
    self.assertEqual(gas, 0.0)  # hysteresis: still held 300 rpm under the limit
    _, gas = self.run_long(1.0, frames=1, rpm=2500)
    self.assertAlmostEqual(gas, 1.8 * 0.02)  # released, ramps back in

  def test_rpm_governor_acts_before_the_limit(self):
    trace = self.climb(2300, 3000, 600)  # the logged full-gas climb rate
    first = next(rpm for rpm, gas in trace if gas < 1.98)
    self.assertGreater(first, 2700)
    self.assertLess(first, 2800)  # 0.4 s ahead of the limit
    self.assertAlmostEqual(min(gas for _, gas in trace), 1.0, delta=0.15)

  def test_rpm_governor_eases_to_light_gas_below_the_limit(self):
    self.climb(2300, 2790, 600)
    _, gas = self.run_long(2.0, frames=9, mph=20, rpm=2790)
    trace = [self.run_long(2.0, mph=20, rpm=2790 + 4 * k)[1] for k in range(50)]  # creeping up to 2990
    self.assertGreaterEqual(min([gas] + trace), 0.6 - 1e-9)

  def test_slow_climb_below_the_limit_is_untouched(self):
    self.assertEqual({round(g, 6) for _, g in self.climb(2000, 2900, 200, gas=1.5)}, {1.5})

  def test_downshift_far_below_the_limit_is_untouched(self):
    self.assertEqual({round(g, 6) for _, g in self.climb(1800, 2300, 2500, gas=0.9, mph=52)}, {0.9})

  def test_release_when_the_upshift_starts(self):
    self.climb(2300, 3050, 600)
    self.assertTrue(self.mav.rpm_hold)
    for k in range(1, 12):  # the upshift drops the rpm at 2000 rpm/s
      self.run_long(2.0, mph=20, rpm=3050 - 40 * k)
    self.assertFalse(self.mav.rpm_hold)  # let go by 2610 rpm, on the way down

  def test_no_stale_state_after_a_brake(self):
    self.climb(2300, 3050, 600)
    self.assertTrue(self.mav.rpm_over)
    self.mav.update_long(cc(), cc_sp(), cs(20, rpm=2900), -1.0, INACTIVE, True)
    self.assertFalse(self.mav.rpm_hold or self.mav.rpm_over)

  def test_logged_full_gas_launch(self):
    """2026-12-16 drive, gear 3, request 2.0: the first build sent 1.99 at 3000 rpm and the engine ran on to 3440."""
    log_rpm = LOGGED_CLIMB
    self.run_long(2.0, frames=200, mph=17, rpm=log_rpm[0], MavLaunchAccelMax=b"2.0")
    sent = [self.run_long(2.0, mph=20, rpm=r, MavLaunchAccelMax=b"2.0")[1] for r in log_rpm]
    at_limit = next(g for r, g in zip(log_rpm, sent, strict=True) if r > 3000)
    self.assertLess(at_limit, 0.7)
    self.assertLess(sent[-1], 0.1)
    self.assertGreaterEqual(min(sent), 0.0)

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
