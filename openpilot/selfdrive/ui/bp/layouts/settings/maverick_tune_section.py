"""
Maverick tune (byu208): the "Maverick Tune" section of the BluePilot settings page (TICI UI).

Traffic launch, standstill auto-resume, curve speed (camera and map), blinker turn assist, calibration, the
left-lane shift for motorcycles, the stop sign and light indicators, and the tight curve warning, each adjustable. Values
live in the Maverick settings file (openpilot.common.maverick_settings), not Params: the prebuilt params library cannot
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
      lambda: tr("Traffic Launch"),
      lambda: tr("In stop-and-go, pull away briskly when the car ahead moves, with a smooth build-up of gas, and limit "
                 "the engine speed. Off: stock BluePilot launches."),
      initial_state=launch_on(),
      callback=lambda state: _put_bool("MavLaunchGovernor", state),
    )
    self.launch_strength = _stepper(
      lambda: tr("Launch Strength"),
      lambda: tr("Strongest acceleration allowed when pulling away (0-10 mph, in m/s per second). Higher is more aggressive. "
                 "Default 1.6 (stock 2.0)."),
      "MavLaunchAccelMax", 0.1, enabled=launch_on)
    self.launch_ramp = _stepper(
      lambda: tr("Launch Ramp"),
      lambda: tr("How fast the gas may build up. Higher reaches full launch strength sooner. Default 1.8."),
      "MavLaunchJerk", 0.1, enabled=launch_on)
    self.rpm_limit = _stepper(
      lambda: tr("Upshift RPM"),
      lambda: tr("Above this engine speed openpilot gives no more gas. 400 rpm higher it eases off the gas, unless the "
                 "truck is already shifting up. Default 3000."),
      "MavRpmLimit", 100, integer=True, enabled=launch_on)
    self.first_gear_toggle = toggle_item(
      lambda: tr("Gentler launch from a slow roll"),
      lambda: tr("When the truck speeds up again without having stopped, ask for less gas until the transmission leaves "
                 "first gear, and ease off if the shift is overdue. This keeps the engine from revving high in first "
                 "gear. Launches from a stop stay as they are. Off: only the Upshift RPM limit works."),
      initial_state=bool(mav.get("MavFirstGearRules")),
      callback=lambda state: _put_bool("MavFirstGearRules", state),
      enabled=launch_on,
    )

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
      lambda: tr("How far ahead the car in front must be before resuming (m). Lower resumes sooner. Default 1.5."),
      "MavResumeLeadGap", 0.25, suffix=" m", enabled=resume_on)

    self.curve_accel = _stepper(
      lambda: tr("Curve Speed"),
      lambda: tr("Sideways acceleration allowed in curves the camera sees. Map curves use this plus 0.2, at most 1.8. "
                 "In a curve the truck keeps the speed it slowed to unless it feels more than 1.8. Lower slows down "
                 "more for curves; 2.0 is stock. Default 1.6."),
      "MavCurveLatAccel", 0.1)
    self.vision_curve_toggle = toggle_item(
      lambda: tr("Slow For Curves Seen Ahead"),
      lambda: tr("Slow down for curves the camera sees. On here turns it on even if Smart Cruise Control - Vision is off."),
      initial_state=bool(mav.get("MavVisionCurve")),
      callback=lambda state: _put_bool("MavVisionCurve", state),
    )
    map_on = lambda: bool(mav.get("MavMapCurve"))
    self.map_curve_toggle = toggle_item(
      lambda: tr("Slow For Curves On The Map"),
      lambda: tr("Slow down early for curves on the offline map, before the camera can see them. Needs the map "
                 "downloaded (OSM settings). On here turns it on even if Smart Cruise Control - Map is off."),
      initial_state=map_on(),
      callback=lambda state: _put_bool("MavMapCurve", state),
    )
    self.curve_lead = _stepper(
      lambda: tr("Map Curve: Slow Down Early"),
      lambda: tr("Be down to the curve speed this many seconds before a map curve; the slowdown before it is gentle "
                 "and starts early. Higher slows down sooner. Default 1.5."),
      "MavCurveLeadTime", 0.5, suffix=" s", enabled=map_on)
    self.map_needs_camera_toggle = toggle_item(
      lambda: tr("Map Curves: Wait For The Camera"),
      lambda: tr("Slow for a map curve only once the camera also sees a curve ahead nearly as sharp as the map's. This "
                 "stops slowdowns for curves the truck is not on (a nearby ramp or a map error); for a real curve the "
                 "map slowdown can start a little later. Off: the map alone decides."),
      initial_state=bool(mav.get("MavMapNeedsCamera")),
      callback=lambda state: _put_bool("MavMapNeedsCamera", state),
      enabled=map_on,
    )
    def curves_on() -> bool:
      return bool(mav.get("MavMapCurve")) or bool(mav.get("MavVisionCurve"))
    self.curve_brake = _stepper(
      lambda: tr("Curve Slowdown Strength"),
      lambda: tr("Strongest braking for a curve, camera or map (m/s per second; set-speed changes stay at 0.5). "
                 "Default 0.8."),
      "MavCurveBrake", 0.1, enabled=curves_on)
    self.turn_assist_toggle = toggle_item(
      lambda: tr("Blinker Turn Assist"),
      lambda: tr("Below the Lane Turn speed (19 mph by default), holding the blinker asks openpilot to steer into the "
                 "turn. The Maverick can only steer gently (about a 50 m circle), so take tight turns yourself. "
                 "On here turns it on even if sunnypilot's lane turn setting is off."),
      initial_state=bool(mav.get("MavTurnAssist")),
      callback=lambda state: _put_bool("MavTurnAssist", state),
    )
    self.lane_change_cancel_toggle = toggle_item(
      lambda: tr("Cancel a lane change when I steer back"),
      lambda: tr("In the first two and a half seconds of a lane change, steering firmly the other way for a quarter of a "
                 "second stops it, and openpilot stays in your lane. Lighter or later steering (settling into the new "
                 "lane) does not. To change lanes again, switch the blinker off and on. Switching the blinker off alone "
                 "does not stop a lane change. Off: the lane change runs until it finishes."),
      initial_state=bool(mav.get("MavLaneChangeCancel")),
      callback=lambda state: _put_bool("MavLaneChangeCancel", state),
    )
    self.fast_calib_toggle = toggle_item(
      lambda: tr("Calibration: Re-learn Quickly After Remount"),
      lambda: tr("If the device sits a little differently after it goes back on its mount, learn the new angle "
                 "within about 75 seconds of steady straight driving above 15 mph, instead of over several drives. "
                 "Steering stays available throughout. Takes effect at the next drive. Off: stock calibration."),
      initial_state=bool(mav.get("MavFastCalib")),
      callback=lambda state: _put_bool("MavFastCalib", state),
    )
    def left_lane_on() -> bool:
      return bool(mav.get("MavLeftLaneBias"))
    self.left_lane_toggle = toggle_item(
      lambda: tr("Left Lane: Make Room For Motorcycles"),
      lambda: tr("In the leftmost lane of a road with two or more lanes your way (a wall, median or oncoming lane on the "
                 "left, a lane on the right), sit a little further left so motorcycles have room to pass on the right. "
                 "Needs both lane lines and steering engaged, and 20 mph or more unless Slow Traffic below is on; it "
                 "waits 2 seconds before moving and pauses for the blinker and lane changes. Narrow lanes get less or "
                 "none."),
      initial_state=left_lane_on(),
      callback=lambda state: _put_bool("MavLeftLaneBias", state),
    )
    self.left_lane_offset = _stepper(
      lambda: tr("Left Lane: Shift Left By"),
      lambda: tr("How much further left to sit in the leftmost lane (metres), on top of the In-Lane Offset. It is "
                 "always limited so the mirror stays about 0.30 m from the left line (less in narrow lanes, half next "
                 "to a wall). Default 0.25."),
      "MavLeftLaneOffset", 0.05, suffix=" m", enabled=left_lane_on)
    self.left_lane_low_speed_toggle = toggle_item(
      lambda: tr("Left Lane: Also In Slow Traffic"),
      lambda: tr("Also move over below 20 mph and in stop-and-go traffic, where motorcycles pass most, with a gentle "
                 "steering nudge (it takes about 100 feet of driving to move over). Keeps the position through stops "
                 "for up to a minute. Stops at once when you steer, signal or change lanes, or the lane lines are "
                 "unclear. New: off until tested on a drive."),
      initial_state=bool(mav.get("MavLeftLaneLowSpeed")),
      callback=lambda state: _put_bool("MavLeftLaneLowSpeed", state),
      enabled=left_lane_on,
    )

    self.stop_indicators_toggle = toggle_item(
      lambda: tr("Stop sign and light indicators"),
      lambda: tr("Show a stop sign or traffic light icon and the distance to it when one is ahead on your road (from the "
                 "map), brighter when openpilot plans to stop there, and a stop line when it plans to stop with neither on "
                 "the map. The light icon does not show the light's color. No icon does not mean no stop sign: the map "
                 "misses some. Display only, it changes nothing about how the truck drives."),
      initial_state=bool(mav.get("MavStopIndicators")),
      callback=lambda state: _put_bool("MavStopIndicators", state),
    )

    self.tight_curve_toggle = toggle_item(
      lambda: tr("Curve too tight warning"),
      lambda: tr("Show a banner when openpilot wants to turn tighter than it can steer this truck (a circle of about 50 m, "
                 "at any speed), so you can steer the curve yourself before the truck runs wide. It goes away when you "
                 "steer. Screen only, no sound, and it changes nothing about how the truck drives. No banner does not "
                 "mean openpilot will make the curve."),
      initial_state=bool(mav.get("MavTightCurveWarning")),
      callback=lambda state: _put_bool("MavTightCurveWarning", state),
    )

    self.reset_btn = button_item(
      lambda: tr("Reset Maverick Tune"),
      lambda: tr("RESET"),
      lambda: tr("Put every Maverick setting back to its default."),
      callback=self._reset,
    )

  def items(self) -> list:
    return [self.launch_toggle, self.launch_strength, self.launch_ramp, self.rpm_limit, self.first_gear_toggle,
            self.resume_toggle, self.resume_speed, self.resume_gap,
            self.curve_accel, self.vision_curve_toggle, self.map_curve_toggle, self.map_needs_camera_toggle,
            self.curve_lead, self.curve_brake,
            self.turn_assist_toggle, self.lane_change_cancel_toggle, self.fast_calib_toggle, self.left_lane_toggle, self.left_lane_offset,
            self.left_lane_low_speed_toggle, self.stop_indicators_toggle, self.tight_curve_toggle, self.reset_btn]

  def refresh(self) -> None:
    self.launch_toggle.action_item.set_state(bool(mav.get("MavLaunchGovernor")))
    self.first_gear_toggle.action_item.set_state(bool(mav.get("MavFirstGearRules")))
    self.resume_toggle.action_item.set_state(bool(mav.get("MavAutoResume")))
    self.vision_curve_toggle.action_item.set_state(bool(mav.get("MavVisionCurve")))
    self.map_curve_toggle.action_item.set_state(bool(mav.get("MavMapCurve")))
    self.map_needs_camera_toggle.action_item.set_state(bool(mav.get("MavMapNeedsCamera")))
    self.turn_assist_toggle.action_item.set_state(bool(mav.get("MavTurnAssist")))
    self.lane_change_cancel_toggle.action_item.set_state(bool(mav.get("MavLaneChangeCancel")))
    self.fast_calib_toggle.action_item.set_state(bool(mav.get("MavFastCalib")))
    self.left_lane_toggle.action_item.set_state(bool(mav.get("MavLeftLaneBias")))
    self.left_lane_low_speed_toggle.action_item.set_state(bool(mav.get("MavLeftLaneLowSpeed")))
    self.stop_indicators_toggle.action_item.set_state(bool(mav.get("MavStopIndicators")))
    self.tight_curve_toggle.action_item.set_state(bool(mav.get("MavTightCurveWarning")))

  def _reset(self) -> None:
    try:
      mav.reset()
    except Exception:
      cloudlog.exception("Maverick settings not reset")
    self.refresh()
