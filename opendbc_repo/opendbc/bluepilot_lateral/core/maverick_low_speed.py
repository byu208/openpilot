"""
Maverick tune (byu208): the left-lane shift below BluePilot's lane-positioning speed range (MavLeftLaneLowSpeed).

BluePilot's lane positioning (lateral_curv_ext.py) acts through the path-angle PID, scaled by
interp(v, [0, 9, 15], [0, 0, 1]): nothing below 9 m/s. Motorcycles split lanes mostly in slow and stop-and-go traffic,
so with MavLeftLaneLowSpeed on (published by the host, default off) and a left-lane shift being applied, this adds a
small curvature correction toward the shifted target instead, through the curvature channel the model already steers
with at every speed, so every existing limit applies after it (BluePilot's rate limit, the Ford curvature limits,
the panda checks).

Control law, in distance travelled rather than time, so it behaves the same at walking pace and at 30 mph:
  e      = lane-centre y at x=0 + target offset          (m; target offset = In-Lane Offset - shift, negative = left;
                                                           model y positive = right, so e > 0 means move right)
  psi    = -(lane-centre y at 6 m - at 0 m) / 6          (rad, truck heading relative to the lane, positive = right)
  psi_d  = clip(0.1 * e, +-min(0.05, 0.1 m/s / v))        (desired heading; never asks for more than 0.1 m/s sideways)
  kappa  = clip(0.2 * (psi_d - psi), +-0.003)              (1/m, openpilot sign: positive = right)
In distance, e'' + 0.2 e' + 0.02 e = 0: a 44 m wavelength with damping 0.71, so a 0.25 m shift settles over roughly
30-40 m of travel. The output is weighted by fade(v) * (1 - BluePilot's speed factor): zero at standstill (fade
0.5-1.5 m/s), full from 1.5 to 9 m/s, then handing over linearly to BluePilot's loop by 15 m/s, so the two weights
never sum to more than 1. It ramps in at 0.002 1/m per second and drops to zero at once on: the switch off, no
shift, driver steering (and for 1 s after), a blinker, a lane change, a steering reset (human turn, standstill),
lane positioning or Lanefull off, or own lane lines below the positioning blend's full confidence.

Not verified on the truck (2026-12-15). The model's own curvature pulls back toward the position it prefers, and this
law has no integrator (an integrator at low speed winds up while stopped, which is why it is left out), so the shift
actually reached at low speed may be smaller than the target; that is what the lab drive measures.
"""
import math

from numpy import clip, interp

FADE_IN_BP = (0.5, 1.5)  # m/s
POSITION_GAIN = 0.1  # rad of desired heading per metre of position error
HEADING_GAIN = 0.2  # 1/m of curvature per rad of heading error
HEADING_MAX = 0.05  # rad
LATERAL_SPEED_MAX = 0.1  # m/s
CURVATURE_MAX = 0.003  # 1/m
CURVATURE_RATE = 0.002  # 1/m per s
HEADING_LOOKAHEAD = 6.0  # m
LINE_CONF_MIN = 0.8  # min(pL, pR, width tolerance), as the positioning blend's full-lane-line point
RELEASE_HOLD_S = 1.0  # s after the driver lets go of the wheel
DT = 0.05  # s, one lateral frame (20 Hz)


def lane_centre(left_x, left_y, right_x, right_y, x: float) -> float:
  return float((interp(x, left_x, left_y) + interp(x, right_x, right_y)) / 2.0)


def weight(v_ego: float, speed_factor: float) -> float:
  """This correction's share: fades in from standstill and hands over to BluePilot's loop (speed_factor) above 9 m/s."""
  return float(interp(v_ego, FADE_IN_BP, (0.0, 1.0))) * (1.0 - float(speed_factor))


def raw_correction(v_ego: float, centre_0: float, centre_ahead: float, target_offset: float) -> float:
  e = centre_0 + target_offset
  psi = -(centre_ahead - centre_0) / HEADING_LOOKAHEAD
  psi_max = min(HEADING_MAX, LATERAL_SPEED_MAX / max(v_ego, 0.1))
  psi_d = float(clip(POSITION_GAIN * e, -psi_max, psi_max))
  return float(clip(HEADING_GAIN * (psi_d - psi), -CURVATURE_MAX, CURVATURE_MAX))


class LowSpeedShift:
  def __init__(self):
    self.curvature = 0.0  # 1/m, the correction applied this frame
    self.release_timer = 0.0

  def reset(self) -> None:
    self.curvature = 0.0
    self.release_timer = 0.0

  def update(self, enabled: bool, shift: float, v_ego: float, steering_pressed: bool, blinker: bool, lane_change: bool,
             reset_steering: bool, line_conf: float, centre_0: float, centre_ahead: float, target_offset: float,
             speed_factor: float) -> float:
    if steering_pressed:
      self.release_timer = RELEASE_HOLD_S
    else:
      self.release_timer = max(0.0, self.release_timer - DT)
    finite = all(math.isfinite(x) for x in (v_ego, line_conf, centre_0, centre_ahead, target_offset, speed_factor))
    if (not enabled or not shift > 0.0 or steering_pressed or self.release_timer > 0.0 or blinker or lane_change
        or reset_steering or not finite or line_conf < LINE_CONF_MIN):
      self.curvature = 0.0
      return 0.0
    target = weight(v_ego, speed_factor) * raw_correction(v_ego, centre_0, centre_ahead, target_offset)
    step = CURVATURE_RATE * DT
    self.curvature = float(clip(target, self.curvature - step, self.curvature + step))
    return self.curvature
