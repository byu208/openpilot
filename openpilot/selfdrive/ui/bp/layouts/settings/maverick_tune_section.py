"""
Maverick tune (byu208): the "Maverick Tune" section of the BluePilot settings page (TICI UI).

Gentle launch, standstill auto-resume and curve speed, each adjustable. Values live in the Maverick
settings file (openpilot.common.maverick_settings), not Params: the prebuilt params library cannot
register new keys. Changes reach the car code within about a second, also while driving.
"""
from openpilot.common import maverick_settings as mav
from openpilot.common.swaglog import cloudlog
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.widgets.list_view import toggle_item, button_item, ListItem
from openpilot.selfdrive.ui.bp.widgets.float_control_item import FloatControlAction


class MaverickFloatAction(FloatControlAction):
  """The +/- stepper, backed by the Maverick settings file instead of Params."""

  def __init__(self, key: str, step: float, suffix: str = "", integer: bool = False, enabled=True):
    _, lo, hi = mav.SETTINGS[key]
    super().__init__(param=key, min_value=lo, max_value=hi, step=step, enabled=enabled, suffix=suffix, integer=integer)

  def _get_value(self) -> float:
    try:
      return float(mav.get(self.param))
    except Exception:
      return float(mav.SETTINGS[self.param][0])

  def _set_value(self, value: float):
    value = max(self.min_value, min(self.max_value, round(value, 3)))
    try:
      mav.put(self.param, int(round(value)) if self.integer else value)
    except Exception:
      cloudlog.exception(f"Maverick setting {self.param} not saved")


def _stepper(title, description, key: str, step: float, suffix: str = "", integer: bool = False, enabled=True) -> ListItem:
  return ListItem(title=title, description=description, icon="",
                  action_item=MaverickFloatAction(key, step, suffix=suffix, integer=integer, enabled=enabled))


def _put_bool(key: str, state: bool) -> None:
  try:
    mav.put(key, bool(state))
  except Exception:
    cloudlog.exception(f"Maverick setting {key} not saved")


class MaverickTuneSection:
  """The items of the Maverick Tune section, and a refresh for the toggles."""

  def __init__(self):
    launch_on = lambda: bool(mav.get("MavLaunchGovernor"))
    resume_on = lambda: bool(mav.get("MavAutoResume"))

    self.launch_toggle = toggle_item(
      lambda: tr("Gentle Launch"),
      lambda: tr("In stop-and-go, limit and smooth the gas when pulling away, and ease off above the rpm limit so "
                 "the transmission upshifts. Off: stock BluePilot launches."),
      initial_state=launch_on(),
      callback=lambda state: _put_bool("MavLaunchGovernor", state),
    )
    self.launch_strength = _stepper(
      lambda: tr("Launch Strength"),
      lambda: tr("Strongest acceleration allowed when pulling away (0-10 mph, in m/s per second). Higher is more aggressive. "
                 "Default 1.0."),
      "MavLaunchAccelMax", 0.1, enabled=launch_on)
    self.launch_ramp = _stepper(
      lambda: tr("Launch Ramp"),
      lambda: tr("How fast the gas may build up. Higher reaches full launch strength sooner. Default 0.8."),
      "MavLaunchJerk", 0.1, enabled=launch_on)
    self.rpm_limit = _stepper(
      lambda: tr("Upshift RPM"),
      lambda: tr("Above this engine speed the gas eases off so the truck upshifts. Higher is more aggressive. "
                 "Default 3000."),
      "MavRpmLimit", 100, integer=True, enabled=launch_on)

    self.resume_toggle = toggle_item(
      lambda: tr("Auto-Resume From Stop"),
      lambda: tr("After Ford's 3-second standstill hold, press Resume automatically when the car ahead pulls away "
                 "(or, with no car ahead, when openpilot wants to go)."),
      initial_state=resume_on(),
      callback=lambda state: _put_bool("MavAutoResume", state),
    )
    self.resume_speed = _stepper(
      lambda: tr("Resume: Lead Pull-Away Speed"),
      lambda: tr("How fast the car ahead must be pulling away before resuming (m/s). Lower resumes sooner. "
                 "Default 0.3."),
      "MavResumeLeadSpeed", 0.1, suffix=" m/s", enabled=resume_on)
    self.resume_gap = _stepper(
      lambda: tr("Resume: Lead Gap"),
      lambda: tr("How far ahead the car in front must be before resuming (m). Lower resumes sooner. Default 3.0."),
      "MavResumeLeadGap", 0.5, suffix=" m", enabled=resume_on)

    self.curve_accel = _stepper(
      lambda: tr("Curve Speed"),
      lambda: tr("Sideways acceleration allowed in curves. Lower slows down more for curves; 2.0 is stock. "
                 "Needs the vision curve speed control (Smart Cruise Control - Vision) on. Default 1.6."),
      "MavCurveLatAccel", 0.1)

    self.reset_btn = button_item(
      lambda: tr("Reset Maverick Tune"),
      lambda: tr("RESET"),
      lambda: tr("Put every Maverick setting back to its default."),
      callback=self._reset,
    )

  def items(self) -> list:
    return [self.launch_toggle, self.launch_strength, self.launch_ramp, self.rpm_limit,
            self.resume_toggle, self.resume_speed, self.resume_gap,
            self.curve_accel, self.reset_btn]

  def refresh(self) -> None:
    self.launch_toggle.action_item.set_state(bool(mav.get("MavLaunchGovernor")))
    self.resume_toggle.action_item.set_state(bool(mav.get("MavAutoResume")))

  def _reset(self) -> None:
    try:
      mav.reset()
    except Exception:
      cloudlog.exception("Maverick settings not reset")
    self.refresh()
