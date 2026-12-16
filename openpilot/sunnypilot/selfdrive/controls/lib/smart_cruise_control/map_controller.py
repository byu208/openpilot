import json
import math
import platform

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.navd.helpers import Coordinate
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V

MapState = VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.MapState

ACTIVE_STATES = (MapState.turning, )
ENABLED_STATES = (MapState.enabled, MapState.overriding, *ACTIVE_STATES)

R = 6373000.0  # approximate radius of earth in meters
TO_RADIANS = math.pi / 180
TO_DEGREES = 180 / math.pi
TARGET_JERK = -0.6  # m/s^3 There's some jounce limits that are not consistent so we're fudging this some
TARGET_ACCEL = -1.2  # m/s^2 should match up with the long planner limit
TARGET_OFFSET = 1.0  # seconds - This controls how soon before the curve you reach the target velocity. It also helps
                     # reach the target velocity when inaccuracies in the distance modeling logic would cause overshoot.
                     # The value is multiplied against the target velocity to determine the additional distance. This is
                     # done to keep the distance calculations consistent but results in the offset actually being less
                     # time than specified depending on how much of a speed differential there is between v_ego and the
                     # target velocity.


# Maverick tune (byu208): mapd v1.12.0 computes each curve speed as sqrt(TARGET_LAT_ACCEL / curvature) with
# TARGET_LAT_ACCEL 2.0 m/s^2 (nothing here sets MapTargetLatA), which is the Ford Q3 EPS limit itself.
MAPD_TARGET_LAT_ACCEL = 2.0

# MavMapNeedsCamera: a map curve speed applies only while the camera also sees a curve, i.e. the lateral accel SCC-V
# predicts from the driving model (97th percentile of the plan) is at least CAMERA_CURVE_ON m/s^2, until it falls
# below CAMERA_CURVE_OFF. From route 00000005 (2026-12-14): a phantom map curve on a straight freeway peaked at
# 1.15 (during a lane change) and 0.80-1.11 before it, so 0.8 would have let 4 s of it through; the real curves
# crossed 1.3 within 0.25 s of the map turning (freeway) or were already above 1.9 (surface streets).
# Route 00000008 (2026-12-15): at that same phantom spot the camera touched 1.46-1.47 and the gate let a 10 mph
# slowdown through on a bend that peaked at 0.94 m/s^2; the real freeway curve crossed 1.5 within 0.25 s (route 5)
# and 0.75 s (route 8) of 1.3. So ON is 1.5; OFF stays 1.0.
CAMERA_CURVE_ON = 1.5  # m/s^2 (1.3 until 2026-12-15)
CAMERA_CURVE_OFF = 1.0  # m/s^2

# The map's curve speeds use Curve Speed + MAP_LAT_ACCEL_MARGIN, at most MAP_LAT_ACCEL_MAX. Until 2026-12-16 they were
# capped at 1.4 m/s^2 because the map underestimated the freeway curve on routes 5 and 8 by about 30%; on drive b
# (2026-12-16) that cap held the real freeway curve (296 m radius) to 47.8 mph, 9 mph under its limit, while the truck
# took its apex at 1.8-1.96 m/s^2 without trouble. 1.4 + 0.2 = 1.6 for the owner's setting.
MAP_LAT_ACCEL_MARGIN = 0.2  # m/s^2
MAP_LAT_ACCEL_MAX = 1.8  # m/s^2 (1.4 until 2026-12-16)
# The map target is approached by a distance-aware ramp, like the camera approach (vision_controller.py): the highest
# speed now from which the truck, braking at MAP_RAMP_DECEL after MAP_RAMP_LAG s, reaches the curve speed
# MavCurveLeadTime s (at the curve speed) before the curve point. Earlier and gentler than the old step to the curve
# speed planned at MavCurveBrake; the cruise law still brakes at most -MavCurveBrake.
MAP_RAMP_DECEL = 0.6  # m/s^2
MAP_RAMP_LAG = 1.0  # s
# MavMapNeedsCamera, 2026-12-16: the map acts only while the camera's sharpest predicted curvature ahead is at least
# MAP_GATE_ON x the map curve's curvature, until it falls below MAP_GATE_OFF x (replaces the p97 1.5 / 1.0 gate).
# Fitted on routes 5, 8 and b (one phantom site driven 3 times, peaks 0.58-0.60; one real freeway curve driven 3
# times, 0.23-0.89 at map onset rising to 0.95-1.48; surface curves 1.4-1.7 at onset): 0.65 opens the real curve
# 0.6 s before entry on route 5 (0.71 would open it after entry). The camera's curvature flickers frame to frame, so
# OFF is well below ON: with OFF = ON the gate re-closed 5 times inside the real curves; at 0.50 never.
MAP_GATE_ON = 0.65
MAP_GATE_OFF = 0.50


def map_lat_accel(setting: float) -> float:
  """The map's sideways limit for a Curve Speed setting: setting + 0.2, at most 1.8 (and at least 1.0)."""
  return float(np.clip(float(setting) + MAP_LAT_ACCEL_MARGIN, 1.0, MAP_LAT_ACCEL_MAX))


def map_ramp_speed(v_ego: float, tv: float, dist: float, lead: float) -> float:
  """Highest speed now from which the truck reaches tv lead seconds (at tv) before a curve point dist metres ahead,
  braking at MAP_RAMP_DECEL after MAP_RAMP_LAG s."""
  room = max(0.0, dist - tv * lead - v_ego * MAP_RAMP_LAG)
  return float((tv * tv + 2.0 * MAP_RAMP_DECEL * room) ** 0.5)


def _maverick_map_settings() -> tuple[bool, float, float, float]:
  """(switch on, sideways limit m/s^2, lead time s, planned slowdown m/s^2, negative) from the Maverick settings."""
  from openpilot.common import maverick_settings as mav
  try:
    lat = map_lat_accel(mav.get("MavCurveLatAccel"))
    lead = float(mav.get("MavCurveLeadTime"))
    brake = -abs(float(mav.get("MavCurveBrake")))
  except Exception:
    lat, lead, brake = (map_lat_accel(mav.SETTINGS["MavCurveLatAccel"][0]), mav.SETTINGS["MavCurveLeadTime"][0],
                        -mav.SETTINGS["MavCurveBrake"][0])
  return mav.on("MavMapCurve"), lat, lead, brake


def scale_velocities(velocities: list, lat_accel: float) -> list:
  """Curve speeds for lat_accel instead of mapd's: v scales with the square root of the sideways limit."""
  k = (lat_accel / MAPD_TARGET_LAT_ACCEL) ** 0.5
  return [{**v, "velocity": v["velocity"] * k} for v in velocities if isinstance(v, dict) and "velocity" in v]
# End Maverick tune


def velocities_from_param(param: str, params: Params):
  if params is None:
    params = Params()

  json_str = params.get(param)
  if json_str is None:
    return None

  velocities = json.loads(json_str)

  return velocities


def calculate_accel(t, target_jerk, a_ego):
  return a_ego + target_jerk * t


def calculate_velocity(t, target_jerk, a_ego, v_ego):
  return v_ego + a_ego * t + target_jerk/2 * (t ** 2)


def calculate_distance(t, target_jerk, a_ego, v_ego):
  return t * v_ego + a_ego/2 * (t ** 2) + target_jerk/6 * (t ** 3)


# points should be in radians
# output is meters
def distance_to_point(ax, ay, bx, by):
  a = math.sin((bx-ax)/2)*math.sin((bx-ax)/2) + math.cos(ax) * math.cos(bx)*math.sin((by-ay)/2)*math.sin((by-ay)/2)
  c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

  return R * c  # in meters


class SmartCruiseControlMap:
  v_target: float = 0
  a_target: float = 0.
  v_ego: float = 0.
  a_ego: float = 0.
  output_v_target: float = V_CRUISE_UNSET
  output_a_target: float = 0.

  def __init__(self):
    self.params = Params()
    self.mem_params = Params("/dev/shm/params") if platform.system() != "Darwin" else self.params
    self.enabled = self.params.get_bool("SmartCruiseControlMap")
    self.long_enabled = False
    self.long_override = False
    self.is_enabled = False
    self.is_active = False
    self.state = MapState.disabled
    self.v_cruise = 0
    self.target_lat = 0.0
    self.target_lon = 0.0
    self.frame = -1

    self.gps_location_service = get_gps_location_service(self.params)
    self.last_position = Coordinate(0.0, 0.0)
    self.target_velocities = velocities_from_param("MapTargetVelocities", self.mem_params) or []

    # Maverick tune (byu208): on BluePilot the Maverick settings switch it on and shape the slowdown
    from openpilot.common.bluepilot import is_bluepilot
    self.maverick = is_bluepilot()
    self.mav_on = False
    self.lat_accel = MAPD_TARGET_LAT_ACCEL
    self.target_offset = TARGET_OFFSET
    self.target_accel = TARGET_ACCEL
    self.needs_camera = False
    self.camera_sees_curve = False
    self.camera_gated = False  # the map wants to slow but the camera sees no curve
    self.mav_ramp = self.maverick  # the distance-aware ramp; False after a fault (back to the step to the curve speed)
    self.mav_agree_gate = self.maverick  # the curvature agreement gate; False after a fault (back to the p97 gate)
    self.mav_curve_v = 0.0  # m/s, the curve speed of the curve point the ramp aims at (0: none)
    self.mav_curve_k = 0.0  # 1/m, that curve's curvature (sideways limit / curve speed^2)
    self.mav_gate_ratio = float("nan")  # camera's sharpest predicted curvature / the map curve's
    self._read_maverick()
    # End Maverick tune

  def _read_maverick(self) -> None:
    if self.maverick:
      self.mav_on, self.lat_accel, self.target_offset, self.target_accel = _maverick_map_settings()
      from openpilot.common import maverick_settings as mav
      self.needs_camera = mav.on("MavMapNeedsCamera")

  def apply_camera_gate(self, predicted_lat_accel: float, predicted_curvature: float | None = None) -> None:
    """Maverick tune (MavMapNeedsCamera): after update(), drop the map's curve speed while the camera sees no matching
    curve. With the camera's sharpest predicted curvature (1/m, SCC-V's model plan) and a map curve: the camera must
    see at least MAP_GATE_ON x the map curve's curvature, until it falls below MAP_GATE_OFF x. Otherwise (no
    curvature, or after a fault in that gate) the older gate on the SCC-V predicted lateral accel (m/s^2), hysteresis
    CAMERA_CURVE_ON / CAMERA_CURVE_OFF."""
    agree = False
    if self.maverick and self.mav_agree_gate and predicted_curvature is not None:
      try:
        agree = self._agreement_gate(float(predicted_curvature))
      except Exception:
        cloudlog.exception("Maverick map curve agreement gate failed; using the camera lateral accel gate from now on")
        self.mav_agree_gate = False
        self.camera_sees_curve = False
        agree = False
    if agree:
      pass
    elif not self.long_enabled or predicted_lat_accel != predicted_lat_accel:  # disengaged or NaN
      self.camera_sees_curve = False
    elif predicted_lat_accel >= CAMERA_CURVE_ON:
      self.camera_sees_curve = True
    elif predicted_lat_accel < CAMERA_CURVE_OFF:
      self.camera_sees_curve = False

    self.camera_gated = self.maverick and self.needs_camera and self.is_active and not self.camera_sees_curve
    if self.camera_gated:
      self.is_active = False
      self.output_v_target = V_CRUISE_UNSET

  def _agreement_gate(self, k_cam: float) -> bool:
    """Sets camera_sees_curve from the curvature ratio; False when it cannot judge (no camera curvature: NaN)."""
    if k_cam != k_cam:
      return False
    if not self.long_enabled or self.mav_curve_v <= 0.:
      self.mav_curve_k, self.mav_gate_ratio = 0., float("nan")
      self.camera_sees_curve = False
      return True
    self.mav_curve_k = self.lat_accel / self.mav_curve_v ** 2
    self.mav_gate_ratio = k_cam / self.mav_curve_k
    if self.mav_gate_ratio >= MAP_GATE_ON:
      self.camera_sees_curve = True
    elif self.mav_gate_ratio < MAP_GATE_OFF:
      self.camera_sees_curve = False
    return True

  def get_v_target_from_control(self) -> float:
    if self.is_active:
      return max(self.v_target, MIN_V)

    return V_CRUISE_UNSET

  def get_a_target_from_control(self) -> float:
    return self.a_ego

  def update_params(self):
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.enabled = self.params.get_bool("SmartCruiseControlMap")
      self._read_maverick()  # Maverick tune
    self.enabled = self.enabled or self.mav_on  # Maverick tune: either switch turns it on

  def update_calculations(self, sm: messaging.SubMaster) -> None:
    gps = sm[self.gps_location_service]
    self.last_position = Coordinate(gps.latitude, gps.longitude)
    lat = self.last_position.latitude
    lon = self.last_position.longitude

    self.target_velocities = velocities_from_param("MapTargetVelocities", self.mem_params) or []
    if self.maverick:  # Maverick tune: curve speeds for the Maverick sideways limit
      self.target_velocities = scale_velocities(self.target_velocities, self.lat_accel)

    if self.last_position is None or self.target_velocities is None:
      return

    min_dist = 1000
    min_idx = 0
    distances = []

    # find our location in the path
    for i in range(len(self.target_velocities)):
      target_velocity = self.target_velocities[i]
      tlat = target_velocity["latitude"]
      tlon = target_velocity["longitude"]
      d = distance_to_point(lat * TO_RADIANS, lon * TO_RADIANS, tlat * TO_RADIANS, tlon * TO_RADIANS)
      distances.append(d)
      if d < min_dist:
        min_dist = d
        min_idx = i

    # only look at values from our current position forward
    forward_points = self.target_velocities[min_idx:]
    forward_distances = distances[min_idx:]

    # Maverick tune (byu208): the distance-aware ramp. A fault is logged once and switches back to the step below.
    if self.maverick and self.mav_ramp:
      try:
        self._mav_ramp(forward_points, forward_distances)
        return
      except Exception:
        cloudlog.exception("Maverick map curve ramp failed; using the map's step to the curve speed from now on")
        self.mav_ramp = False
        self.v_target, self.target_lat, self.target_lon = 0.0, 0.0, 0.0

    # find velocities that we are within the distance we need to adjust for
    valid_velocities = []
    for i in range(len(forward_points)):
      target_velocity = forward_points[i]
      tlat = target_velocity["latitude"]
      tlon = target_velocity["longitude"]
      tv = target_velocity["velocity"]
      if tv > self.v_ego:
        continue

      d = forward_distances[i]

      a_diff = (self.a_ego - self.target_accel)
      accel_t = abs(a_diff / TARGET_JERK)
      min_accel_v = calculate_velocity(accel_t, TARGET_JERK, self.a_ego, self.v_ego)

      max_d = 0
      if tv > min_accel_v:
        # calculate time needed based on target jerk
        a = 0.5 * TARGET_JERK
        b = self.a_ego
        c = self.v_ego - tv
        t_a = -1 * ((b**2 - 4 * a * c) ** 0.5 + b) / (2 * a)
        t_b = ((b**2 - 4 * a * c) ** 0.5 - b) / (2 * a)
        if not isinstance(t_a, complex) and t_a > 0:
          t = t_a
        else:
          t = t_b
        if isinstance(t, complex):
          continue

        max_d = max_d + calculate_distance(t, TARGET_JERK, self.a_ego, self.v_ego)
      else:
        t = accel_t
        max_d = calculate_distance(t, TARGET_JERK, self.a_ego, self.v_ego)

        # calculate additional time needed based on target accel
        t = abs((min_accel_v - tv) / self.target_accel)
        max_d += calculate_distance(t, 0, self.target_accel, min_accel_v)

      if d < max_d + tv * self.target_offset:
        valid_velocities.append((float(tv), tlat, tlon))

    # Find the smallest velocity we need to adjust for
    min_v = 100.0
    target_lat = 0.0
    target_lon = 0.0
    for tv, lat, lon in valid_velocities:
      if tv < min_v:
        min_v = tv
        target_lat = lat
        target_lon = lon

    if self.v_target < min_v and not (self.target_lat == 0 and self.target_lon == 0):
      for i in range(len(forward_points)):
        target_velocity = forward_points[i]
        tlat = target_velocity["latitude"]
        tlon = target_velocity["longitude"]
        tv = target_velocity["velocity"]
        if tv > self.v_ego:
          continue

        if tlat == self.target_lat and tlon == self.target_lon and tv == self.v_target:
          return

      # not found so let's reset
      self.v_target = 0.0
      self.target_lat = 0.0
      self.target_lon = 0.0

    self.v_target = min_v
    self.target_lat = target_lat
    self.target_lon = target_lon

  def _mav_ramp(self, forward_points: list, forward_distances: list) -> None:
    """Maverick tune: v_target = the lowest ramp speed (map_ramp_speed) over the curve points ahead that are slower
    than the truck, while it is below the truck's speed; else 0 (nothing to slow for). mav_curve_v is the curve speed
    of that point (for the camera agreement gate)."""
    best_v, best_tv, best = float("inf"), 0.0, (0.0, 0.0)
    for point, d in zip(forward_points, forward_distances, strict=True):
      tv = float(point["velocity"])
      if not tv < self.v_ego:
        continue
      vr = map_ramp_speed(self.v_ego, tv, float(d), self.target_offset)
      if vr < best_v:
        best_v, best_tv, best = vr, tv, (point["latitude"], point["longitude"])
    if best_v < self.v_ego:
      self.v_target, self.mav_curve_v = best_v, best_tv
      self.target_lat, self.target_lon = best
    else:
      self.v_target, self.mav_curve_v = 0.0, 0.0
      self.target_lat, self.target_lon = 0.0, 0.0

  def _update_state_machine(self) -> tuple[bool, bool]:
    # ENABLED, TURNING
    if self.state != MapState.disabled:
      if not self.long_enabled or not self.enabled:
        self.state = MapState.disabled
      elif self.long_override:
        self.state = MapState.overriding

      else:
        # ENABLED
        if self.state == MapState.enabled:
          if self.v_cruise > self.v_target != 0:
            self.state = MapState.turning

        # TURNING
        elif self.state == MapState.turning:
          if self.v_cruise <= self.v_target or self.v_target == 0:
            self.state = MapState.enabled

        # OVERRIDING
        elif self.state == MapState.overriding:
          if not self.long_override:
            if self.v_cruise > self.v_target != 0:
              self.state = MapState.turning
            else:
              self.state = MapState.enabled

    # DISABLED
    elif self.state == MapState.disabled:
      if self.long_enabled and self.enabled:
        if self.long_override:
          self.state = MapState.overriding
        else:
          self.state = MapState.enabled

    enabled = self.state in ENABLED_STATES
    active = self.state in ACTIVE_STATES

    return enabled, active

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego, a_ego, v_cruise) -> None:
    self.long_enabled = long_enabled
    self.long_override = long_override
    self.v_ego = v_ego
    self.a_ego = a_ego
    self.v_cruise = v_cruise

    self.update_params()
    self.update_calculations(sm)
    if not (self.maverick and self.mav_ramp):  # Maverick tune: the step's target is the curve speed itself
      self.mav_curve_v = self.v_target if 0.0 < self.v_target < 100.0 else 0.0

    self.is_enabled, self.is_active = self._update_state_machine()

    self.output_v_target = self.get_v_target_from_control()
    self.output_a_target = self.get_a_target_from_control()

    self.frame += 1
