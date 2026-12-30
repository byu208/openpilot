"""Maverick tune (byu208): gentle launch, rpm governor, standstill auto-resume (sunnypilot/car/ford/bluepilot/maverick_tune.py)."""
import unittest
from unittest import mock
from types import SimpleNamespace as NS

from opendbc.car.ford.values import CarControllerParams
from opendbc.sunnypilot.car.ford.bluepilot import maverick_tune
from opendbc.sunnypilot.car.ford.bluepilot.maverick_tune import MaverickTune, ROLL_CAP, RESUME_PRESS_FRAMES, RESUME_CYCLE_FRAMES, RESUME_MAX_CYCLES

MPH = 0.44704
INACTIVE = CarControllerParams.INACTIVE_GAS
# engine rpm at 50 Hz through a logged full-gas climb in first gear, 9 to 17 mph
LOGGED_CLIMB = [
  2228, 2244, 2280, 2298, 2334, 2368, 2380, 2406, 2418, 2444, 2468, 2480, 2500, 2524, 2536, 2552,
  2572, 2578, 2596, 2616, 2630, 2642, 2662, 2684, 2708, 2730, 2754, 2764, 2786, 2804, 2822, 2842,
  2864, 2886, 2904, 2920, 2942, 2960, 2980, 3000, 3018, 3038, 3056, 3074, 3088, 3102, 3116, 3128,
  3140, 3152, 3164, 3178, 3190, 3212, 3224, 3240, 3252, 3268, 3280, 3304, 3318, 3334, 3350, 3374,
  3388, 3402, 3414, 3426, 3436, 3444, 3450, 3460, 3468, 3476, 3484, 3496, 3508, 3530, 3542, 3558,
  3568, 3580, 3598, 3606, 3618, 3624, 3630, 3640, 3642, 3654, 3662, 3676, 3684, 3692, 3698, 3704,
  3716, 3720, 3726, 3732, 3736, 3740, 3740, 3740, 3746, 3750, 3742, 3744, 3746, 3744, 3742, 3744,
  3748, 3750, 3748, 3754, 3760, 3766, 3770, 3774,
]


def cc_sp(lead=None, **params):
  lead_ns = NS(**{"status": lead is not None, "dRel": 0.0, "vRel": 0.0, "vLead": 0.0, **(lead or {})})
  return NS(leadOne=lead_ns, params=[NS(key=k, value=v) for k, v in params.items()])


def cs(mph=0.0, a_ego=0.0, rpm=1500.0, standstill=False, gas=False, brake=False, gear=0, target=None):
  return NS(engine_rpm=rpm, gear_actual=gear, gear_target=gear if target is None else target, out=NS(vEgo=mph * MPH, aEgo=a_ego, gasPressed=gas, brakePressed=brake,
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

  def test_rpm_governor_holds_steady_over_the_limit(self):
    self.run_long(1.0, frames=200, rpm=2900)
    self.assertAlmostEqual(self.run_long(1.0, frames=100, rpm=3200)[1], 1.0)  # not lifted: a lift makes the PCM hold the gear
    self.assertAlmostEqual(self.run_long(1.5, frames=50, rpm=3200)[1], 1.0)  # and not raised
    self.assertAlmostEqual(self.run_long(0.4, frames=1, rpm=3200)[1], 0.4)  # the planner may still lower it
    self.assertAlmostEqual(self.run_long(1.0, frames=1, rpm=2700)[1], 0.4)  # hysteresis: still held 300 rpm under the limit
    self.assertAlmostEqual(self.run_long(1.0, frames=1, rpm=2500)[1], 0.4 + 1.8 * 0.02)  # released, ramps back in

  def test_rpm_governor_cuts_past_the_margin(self):
    self.run_long(1.0, frames=200)
    self.assertAlmostEqual(self.run_long(1.0, frames=10, rpm=3450)[1], 1.0 - 10 * 2.5 * 0.02)
    self.assertAlmostEqual(self.run_long(1.0, frames=5, rpm=3300)[1], 1.0 - 15 * 2.5 * 0.02)  # keeps cutting until let go
    self.assertEqual(self.run_long(1.0, frames=100, rpm=3450)[1], 0.0)  # coasts, never brakes
    self.assertAlmostEqual(self.run_long(1.0, frames=1, rpm=2500)[1], 1.8 * 0.02)

  def test_no_stale_state_after_a_brake(self):
    self.run_long(1.0, frames=200, rpm=3500)
    self.assertTrue(self.mav.rpm_cut)
    self.mav.update_long(cc(), cc_sp(), cs(20, rpm=3300), -1.0, INACTIVE, True)
    self.assertFalse(self.mav.rpm_hold or self.mav.rpm_cut)
    _, gas = self.run_long(0.5, frames=50, rpm=3300)
    self.assertAlmostEqual(gas, 0.0)  # over the limit it may not rise from where it restarts

  def test_logged_first_gear_launch(self):
    """2026-12-21 evening, first gear, request 2.0: the lift from 3000 rpm kept the truck in first gear for 3.1 s, to 3850 rpm."""
    self.run_long(2.0, frames=200, mph=9, rpm=LOGGED_CLIMB[0], MavLaunchAccelMax=b"2.0")
    sent = [(r, self.run_long(2.0, mph=13, rpm=r, MavLaunchAccelMax=b"2.0")[1]) for r in LOGGED_CLIMB]
    self.assertEqual({g for r, g in sent if r <= 3400}, {2.0})  # the PCM sees no lift
    self.assertLess(sent[-1][1], 0.1)  # the backstop still works if it never shifts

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


class TestFirstGearRules(unittest.TestCase):
  """Launch Strength and Ramp 2.0, limit 3000, as in the truck. Speeds, rpm and requests follow the logged launches."""
  P = {"MavLaunchAccelMax": b"2.0", "MavLaunchJerk": b"2.0", "MavRpmLimit": b"3000.0"}

  def setUp(self):
    self.mav = MaverickTune()

  def step(self, req, mph, rpm, gear, target=None, long_active=True, **params):
    gas = req if req >= CarControllerParams.MIN_GAS else INACTIVE
    out = self.mav.update_long(cc(long_active), cc_sp(**{**self.P, **params}), cs(mph, rpm=rpm, gear=gear, target=target), req, gas, gas == INACTIVE)
    self.assertLessEqual(out[1], gas + 1e-9)  # never more than asked
    self.assertLessEqual(out[0], req + 1e-9)
    return out[1]

  def launch(self, v_min, held=True, shift_rpm=2100, **params):
    """Slow in third, drop to first at 6-7 mph, slow to v_min, then a request rising 1.4 m/s^2 per second to 2.0 at the
    logged pace (7 rpm per 0.01 s of a 2.0 pull). Returns [(rpm, mph, gas, target)] from the gas on."""
    for _ in range(25): self.step(-0.8, max(v_min, 7.0) + 0.5, 1100, 3, **params)
    for _ in range(10): self.step(-0.8, max(v_min, 6.0), 1000, 3, 1, **params)
    for _ in range(50): self.step(-0.6, v_min, 900, 1, **params)
    out, mph, lag, t = [], v_min, 0.0, 0.0
    while t < 7.0:
      rpm = max(255 + 202 * mph + 69 * lag, 900.0)
      target = 3 if out and (out[-1][3] == 3 or (not held and rpm > shift_rpm)) else 1
      g = self.step(min(1.4 * t, 2.0), mph, rpm, 1, target, **params)
      out.append((rpm, mph, g, target))
      lag += (max(g, 0.0) - lag) * 0.02 / 0.25
      mph += 0.9 * lag * 0.02 * 2.23694
      t += 0.02
    return out

  def test_four_held_launches(self):
    """2026-12-21, 22, 23 and 30: slowest 3.9, 6.3, 5.7 and 7.4 mph after the drop into first; the upshift never comes here."""
    for v_min in (3.9, 6.3, 5.7, 7.4):
      with self.subTest(v_min=v_min):
        self.mav = MaverickTune()
        out = self.launch(v_min)
        self.assertLessEqual(max(g for _, _, g, _ in out), ROLL_CAP + 1e-9)
        self.assertLess(max(r for r, _, _, _ in out), 2950)
        self.assertEqual(out[-1][2], 0.0)

  def test_catch_alone(self):
    """The same after a near stop, where the cap does not apply: a held gear is still caught."""
    out = self.launch(0.5)
    self.assertAlmostEqual(max(g for _, _, g, _ in out), 2.0)
    self.assertLess(max(r for r, _, _, _ in out), 3100)

  def test_launch_from_a_stop_is_untouched(self):
    for on in (b"1", b"0"):
      self.mav = MaverickTune()
      out = self.launch(0.0, held=False, MavFirstGearRules=on)
      sent = [g for r, _, g, _ in out if r < 2600]
      self.assertAlmostEqual(max(sent), 2.0)
      if on == b"1": with_rules = sent
    self.assertEqual(with_rules, sent)

  def test_stop_then_go_in_first(self):
    """Rolling in first, then below 1.5 mph: a launch from a stop, no cap."""
    self.step(-0.5, 6.0, 1000, 3, 1)
    self.step(-0.5, 4.0, 900, 1)
    self.step(-0.5, 1.0, 750, 1)
    self.assertGreater(max(self.step(2.0, 5.0, 1600, 1) for _ in range(100)), 1.9)

  def test_cap_ends_with_the_upshift_command(self):
    self.launch(5.0)
    self.mav = MaverickTune()
    for _ in range(20): self.step(-0.5, 6.0, 1000, 3, 1)
    for _ in range(100): g = self.step(2.0, 6.0, 1800, 1)
    self.assertAlmostEqual(g, ROLL_CAP)
    self.assertAlmostEqual(self.step(2.0, 7.5, 1900, 1, 3), ROLL_CAP + 2.0 * 0.02)  # builds up at the launch ramp

  def test_cap_does_not_step_the_gas(self):
    """A drop into first with the gas on: eased to the cap, not stepped."""
    for _ in range(100): self.step(2.0, 6.0, 1500, 3)
    self.assertAlmostEqual(self.step(2.0, 6.0, 1500, 1), 2.0 - 2.5 * 0.02)

  def test_catch_lets_go(self):
    self.mav.gas_last, self.mav.gas_was_active = 1.0, True
    self.step(1.0, 0.0, 700, 1)  # from a stop
    for _ in range(80): self.step(1.0, 11.0, 2750, 1)
    self.assertEqual(self.mav.gas_last, 0.0)
    self.assertEqual(self.step(1.0, 11.0, 2400, 1), 0.0)
    self.assertAlmostEqual(self.step(1.0, 10.0, 2250, 1), 0.04)  # slowed down without a shift: gas again
    for _ in range(80): self.step(1.0, 11.0, 2750, 1)
    self.assertAlmostEqual(self.step(1.0, 11.0, 2750, 1, 3), 0.04)  # upshift commanded

  def test_no_lift_once_the_upshift_is_commanded(self):
    for _ in range(100): self.step(2.0, 20.0, 2900, 3)
    self.assertAlmostEqual([self.step(2.0, 22.0, 3500, 3, 4) for _ in range(50)][-1], 2.0)  # held, not lifted
    self.assertAlmostEqual(self.step(2.0, 22.0, 3500, 3, 3), 2.0 - 2.5 * 0.02)  # not commanded: lifted

  def test_invalid_gear_is_the_limit_alone(self):
    for gear, target in ((0, 0), (15, 15), (1, 15), (15, 1), (14, 14)):
      with self.subTest(gear=gear, target=target):
        self.mav, ref = MaverickTune(), MaverickTune()
        for rpm in [1500] * 150 + LOGGED_CLIMB:
          g = self.step(2.0, 9.0, rpm, gear, target)
          _, r = ref.update_long(cc(), cc_sp(**self.P, MavFirstGearRules=b"0"), cs(9.0, rpm=rpm, gear=1), 2.0, 2.0, False)
          self.assertEqual(g, r)
        self.assertFalse(self.mav.gear_rules_failed)

  def test_driver_and_brake_reset(self):
    for _ in range(100): self.step(2.0, 11.0, 2900, 1)
    self.assertTrue(self.mav.held_cut)
    self.step(2.0, 11.0, 2900, 1, long_active=False)
    self.assertFalse(self.mav.held_cut)
    self.assertIsNotNone(self.mav.first_min_v)  # the slowest speed is still followed

  def test_fault_is_logged_once_and_the_limit_goes_on(self):
    bad = NS(engine_rpm=3500.0, out=cs(11.0).out)  # no gear fields
    with mock.patch.object(maverick_tune, "carlog") as lg:
      out = [self.mav.update_long(cc(), cc_sp(**self.P), bad, 2.0, 2.0, False)[1] for _ in range(20)]
    self.assertEqual(lg.exception.call_count, 1)
    self.assertTrue(self.mav.gear_rules_failed)
    self.assertEqual(out[-1], 0.0)  # over the limit it may not rise

  def test_rule_changes_are_logged(self):
    with mock.patch.object(maverick_tune, "carlog") as lg:
      self.launch(6.0)
      for _ in range(3): self.step(2.0, 13.0, 2800, 1, 3)
    text = [c.args[0] for c in lg.warning.call_args_list]
    self.assertIn("roll cap", text[0])
    self.assertIn("held gear", text[1])
    self.assertLess(len(text), 6)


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
