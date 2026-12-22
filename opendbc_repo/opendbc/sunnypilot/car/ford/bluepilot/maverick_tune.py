"""
Maverick tune (byu208 fork, not upstream BluePilot): stop-and-go comfort for a Ford Q3 truck.

Three behaviors, each behind its own setting (published by the host in CarControlSP.params, like
BPX_LONG_PARAMS):

1. Traffic launch (MavLaunchGovernor): below ~40 mph the gas request is capped by speed
   (MavLaunchAccelMax at a standstill, rising to the stock 2.0 m/s^2 at 40 mph) and may rise no
   faster than MavLaunchJerk. Since 2026-12-10 the defaults (1.6 m/s^2, 1.8 m/s^3) pull away briskly
   when the lead moves; the RPM governor, not the launch cap, keeps the shifts sensible.
2. RPM governor (same setting, limit MavRpmLimit): when the engine is heading over the limit (the
   rpm it will reach in RPM_LEAD_T at its present rate of climb) the gas request is walked down to a
   light RPM_EASE_GAS, and past the limit slowly on toward zero (coast, never brake), so the PCM sees a
   lighter pedal and upshifts. It lets go once that predicted rpm is 400 below the limit; the launch
   jerk limit then brings the request back smoothly. Until 2026-12-22 it waited for the limit itself
   and eased at 1.0 m/s^3: the PCM took up to 0.8 s more to upshift, and a full-gas launch ran on to
   3440 rpm.
3. Standstill auto-resume (MavAutoResume): Ford's stop-and-go holds the truck after about 3 s at a
   standstill (AccStopMde_D_Rq == 3, cruiseState.standstill) until Resume is pressed. Upstream
   presses Resume only while the planner says not to stop; this also presses it, in short pulses,
   when the lead is pulling away or, with no lead, when the planner asks for gas.

Every behavior here only lowers the gas request or presses Resume, which the panda already allows
while controls are allowed (ford.h). None of it raises acceleration, brake or steering limits.
"""
from collections import deque

import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.ford.values import CarControllerParams

MAV_PARAMS = {
  "MavLaunchGovernor": True,
  "MavLaunchAccelMax": 1.6,  # m/s^2 at 0-10 mph (stock 2.0)
  "MavRpmLimit": 3000.0,     # rpm; 0 turns the RPM governor off
  "MavAutoResume": True,
  "MavLaunchJerk": 1.8,       # m/s^3: how fast the gas request may rise
  "MavResumeLeadSpeed": 0.3,  # m/s: the lead is pulling away at least this fast
  "MavResumeLeadGap": 1.5,    # m: and is at least this far ahead
}

# hard bounds for the settings, whatever is published (the settings menu has narrower ranges)
LAUNCH_JERK_RANGE = (0.2, 2.0)
RESUME_LEAD_SPEED_RANGE = (0.1, 2.0)
RESUME_LEAD_GAP_RANGE = (0.5, 10.0)

ACC_DT = DT_CTRL * CarControllerParams.ACC_CONTROL_STEP  # ACCDATA period, 0.02 s

# gas cap by speed: launch max to 10 mph, then back to the stock 2.0 m/s^2 by 40 mph
LAUNCH_CAP_BP = [0.0, 4.5, 9.0, 18.0]  # m/s (0, 10, 20, 40 mph)
LAUNCH_CAP_EXTRA = [0.0, 0.0, 0.4, None]  # added to the launch max; None means ACCEL_MAX
LAUNCH_JERK = 1.8  # m/s^3: default max rise of the gas request (MavLaunchJerk)
RPM_DECAY = 2.5  # m/s^3: how fast the request falls to RPM_EASE_GAS while the governor holds (1.0 until 2026-12-22)
RPM_DECAY_LOW = 1.0  # m/s^3: and from there to zero, only past the limit (logged full-gas upshifts began at 0.7 to 1.8)
RPM_HYST = 400.0  # predicted rpm this far below the limit before the governor lets go
RPM_LEAD_T = 0.4  # s: act on the rpm this far ahead (the PCM takes up to 0.8 s to upshift)
RPM_EASE_GAS = 0.6  # m/s^2: the request is eased no lower than this until the limit itself is passed
RPM_RATE_STEPS = 10  # ACCDATA steps (0.2 s) the rate of climb is measured over

# auto-resume
RESUME_LEAD_MIN_V = 0.5  # m/s: the lead is moving
RESUME_LEAD_MIN_VREL = 0.3  # m/s: and pulling away from us
RESUME_LEAD_MIN_D = 1.5  # m (default of MavResumeLeadGap)
RESUME_NO_LEAD_ACCEL = 0.3  # m/s^2: planner asks for this much with no lead
RESUME_PRESS_FRAMES = 40  # 0.4 s pressed
RESUME_CYCLE_FRAMES = 100  # then released for the rest of 1 s
RESUME_MAX_CYCLES = 6  # per standstill


def published(CC_SP, key: str):
  """A setting's published value as its default's type, or the default when it is not published."""
  default = MAV_PARAMS[key]
  for p in CC_SP.params:
    if p.key == key:
      v = p.value.decode() if isinstance(p.value, (bytes, bytearray)) else str(p.value)
      v = v.strip()
      if isinstance(default, bool):
        return v.lower() in ("1", "true")
      try:
        return float(v)
      except ValueError:
        return default
  return default


def launch_cap(v_ego: float, launch_max: float) -> float:
  caps = [launch_max + e if e is not None else CarControllerParams.ACCEL_MAX for e in LAUNCH_CAP_EXTRA]
  caps = [min(c, CarControllerParams.ACCEL_MAX) for c in caps]
  return float(np.interp(v_ego, LAUNCH_CAP_BP, caps))


class MaverickTune:
  def __init__(self):
    self.gas_last = 0.0
    self.gas_was_active = False
    self.rpm_hold = False
    self.rpm_over = False  # the limit itself was passed during this hold
    self.rpm_hist = deque(maxlen=RPM_RATE_STEPS + 1)
    self.resume_frame = 0
    self.resume_cycles = 0

  def rpm_rate(self) -> float:
    """Engine speed change in rpm/s over the last RPM_RATE_STEPS steps; 0 until there is that much history."""
    if len(self.rpm_hist) <= RPM_RATE_STEPS:
      return 0.0
    return (self.rpm_hist[-1] - self.rpm_hist[0]) / (RPM_RATE_STEPS * ACC_DT)

  def update_long(self, CC, CC_SP, CS, accel: float, gas: float, brake_actuate: bool) -> tuple[float, float]:
    """The ACCDATA accel and gas after the gentle launch and the RPM governor. Called at 50 Hz."""
    inactive = CarControllerParams.INACTIVE_GAS
    rpm = float(getattr(CS, "engine_rpm", 0.0))
    self.rpm_hist.append(rpm)  # also while inactive, so the rate is right from the first active step
    if not published(CC_SP, "MavLaunchGovernor") or not CC.longActive or brake_actuate or gas == inactive:
      self.gas_was_active = False
      self.rpm_hold = self.rpm_over = False
      return accel, gas

    if not self.gas_was_active:
      self.gas_last = min(gas, max(CS.out.aEgo, 0.0))
      self.gas_was_active = True

    launch_max = float(np.clip(published(CC_SP, "MavLaunchAccelMax"), 0.5, CarControllerParams.ACCEL_MAX))
    cap = launch_cap(CS.out.vEgo, launch_max)
    new_gas = min(gas, cap)
    jerk = float(np.clip(published(CC_SP, "MavLaunchJerk"), *LAUNCH_JERK_RANGE))
    new_gas = min(new_gas, self.gas_last + jerk * ACC_DT)

    rpm_limit = published(CC_SP, "MavRpmLimit")
    rpm_ahead = rpm + RPM_LEAD_T * self.rpm_rate()
    if rpm_limit > 0:
      # the rpm must be near the limit already: a downshift at 2000 rpm also climbs fast, but stops well short
      if rpm > rpm_limit or (rpm_ahead > rpm_limit and rpm > rpm_limit - RPM_HYST):
        self.rpm_hold = True
      elif rpm_ahead < rpm_limit - RPM_HYST:
        self.rpm_hold = False
    else:
      self.rpm_hold = False
    self.rpm_over = self.rpm_hold and (self.rpm_over or rpm > rpm_limit)
    if self.rpm_hold:
      eased = max(self.gas_last - RPM_DECAY * ACC_DT, RPM_EASE_GAS)
      if self.rpm_over:
        eased = min(eased, max(self.gas_last - RPM_DECAY_LOW * ACC_DT, 0.0))
      new_gas = min(new_gas, eased)

    new_gas = max(new_gas, CarControllerParams.MIN_GAS)
    self.gas_last = new_gas
    # positive accel is not a brake request; keep the two consistent
    return min(accel, max(new_gas, 0.0)) if accel > 0 else accel, new_gas

  def want_resume(self, CC, CC_SP, CS) -> bool:
    """True while Resume should be held for the standstill auto-resume. Called at 100 Hz."""
    if not (published(CC_SP, "MavAutoResume") and CC.enabled and CS.out.cruiseState.standstill) or \
       CS.out.brakePressed or CS.out.gasPressed or CC.cruiseControl.cancel:
      self.resume_frame = 0
      self.resume_cycles = 0
      return False

    lead = CC_SP.leadOne
    if lead.status:
      min_vrel = float(np.clip(published(CC_SP, "MavResumeLeadSpeed"), *RESUME_LEAD_SPEED_RANGE))
      min_d = float(np.clip(published(CC_SP, "MavResumeLeadGap"), *RESUME_LEAD_GAP_RANGE))
      go = lead.vLead > RESUME_LEAD_MIN_V and lead.vRel > min_vrel and lead.dRel > min_d
    else:
      go = CC.actuators.accel > RESUME_NO_LEAD_ACCEL
    if not go:
      self.resume_frame = 0
      return False

    if self.resume_cycles >= RESUME_MAX_CYCLES:
      return False
    pressed = self.resume_frame < RESUME_PRESS_FRAMES
    self.resume_frame += 1
    if self.resume_frame >= RESUME_CYCLE_FRAMES:
      self.resume_frame = 0
      self.resume_cycles += 1
    return pressed
