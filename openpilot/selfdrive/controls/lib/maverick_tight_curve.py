"""
Maverick tune (byu208): "Curve Too Tight", a warning that the curve asks for more than the car can be told to steer.

The Ford curvature message, the car code and the panda all stop at CURVATURE_MAX (0.020 1/m, a circle of about 50 m
radius), at any speed. When the driving model needs a tighter turn, the command stays pinned there and the truck runs
wide, without a word. This looks at the curvature openpilot asks for before that limit and says so early.

controlsd (controlsd_ext.py) runs TightCurveWarning every frame and publishes the result in CarControlSP.params as
MavTightCurve; the road view draws it (ui/bp/onroad/mav_tight_curve_bp.py) and the logs keep it. It is display only: the
car code does not read MavTightCurve, and no steering, speed, limit, engagement or sound depends on it.

Inputs are plain numbers, so the detector can be tested and replayed without the messaging stack. Thresholds were
checked on 2026-12-29 against the logged drives (about 1.5 h with steering active).
"""

KEY = "MavTightCurve"  # the published state, "1" or "0"
SETTING = "MavTightCurveWarning"  # the switch in the Maverick settings

ENTER_RATIO = 1.15  # request over limit: a little more than the limit is steered almost as asked
ENTER_S = 0.3  # s the request must stay there: a one-frame spike of the model is not a curve
CLEAR_RATIO = 1.0
CLEAR_S = 0.5
V_MIN = 1.0  # m/s: at a standstill the request means nothing yet
# s without the driver steering before it may show. In a hand-steered turn the wheel torque dips under the steeringPressed
# threshold for a few tenths of a second at a time, and the request is far off then because the driver is not on its path.
DRIVER_QUIET_S = 1.0


class TightCurveWarning:
  def __init__(self):
    self.active = False
    self._quiet_s = DRIVER_QUIET_S
    self._over_s = 0.0
    self._under_s = 0.0

  def _drop(self) -> None:
    self.active = False
    self._over_s = self._under_s = 0.0

  def update(self, request: float, limit: float, v_ego: float, lat_active: bool, steering_pressed: bool, dt: float) -> bool:
    """One frame. request: curvature asked for before the limit (1/m, either sign); limit: the largest the car takes."""
    self._quiet_s = 0.0 if steering_pressed else min(self._quiet_s + dt, DRIVER_QUIET_S)
    if not lat_active or steering_pressed or v_ego <= V_MIN:
      self._drop()
      return False

    request = abs(request)
    if self.active:
      self._under_s = self._under_s + dt if request < CLEAR_RATIO * limit else 0.0
      if self._under_s >= CLEAR_S - 1e-6:
        self._drop()
    else:
      self._over_s = self._over_s + dt if request >= ENTER_RATIO * limit else 0.0
      self.active = self._over_s >= ENTER_S - 1e-6 and self._quiet_s >= DRIVER_QUIET_S - 1e-6
    return self.active


def entry(active: bool) -> dict:
  """The CarControlSP.params entry."""
  return {"key": KEY, "value": b"1" if active else b"0"}
