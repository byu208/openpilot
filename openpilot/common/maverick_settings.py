"""
Maverick tune (byu208): the Maverick settings, stored in their own JSON file.

This fork is BluePilot's prebuilt branch, so the compiled params library (params_keys.h) cannot learn
new keys and Params refuses unknown ones. The settings menu writes here, controlsd publishes these
values to the Ford car code (CarControlSP.params, read by maverick_tune.published) and the curve speed
controller reads MavCurveLatAccel. Every value is clamped to its range on read, so a bad file can
never ask for more than the range allows.
"""
import json
import os
import tempfile
import time
from pathlib import Path

PATH = Path(os.environ.get("MAV_SETTINGS_PATH", "/data/maverick_tune.json"))

# key: (default, min, max); bools have min/max None
SETTINGS: dict[str, tuple] = {
  # traffic launch and rpm governor
  "MavLaunchGovernor": (True, None, None),
  "MavLaunchAccelMax": (1.6, 0.6, 2.0),  # m/s^2: strongest launch at 0-10 mph (stock 2.0)
  "MavLaunchJerk": (1.8, 0.4, 2.0),  # m/s^3: how fast the gas may build
  "MavRpmLimit": (3000.0, 2500.0, 4500.0),  # rpm: no more gas above this; 400 rpm higher the gas is lifted
  "MavFirstGearRules": (True, None, None),  # gentler launch from a slow roll until the upshift is commanded; lift if it is overdue
  # standstill auto-resume
  "MavAutoResume": (True, None, None),
  "MavResumeLeadSpeed": (0.3, 0.1, 1.5),  # m/s: how fast the lead must be pulling away
  "MavResumeLeadGap": (1.5, 0.5, 2.0),  # m: how far ahead the lead must be (radar distance)
  # curves
  "MavCurveLatAccel": (1.6, 1.2, 2.0),  # m/s^2: lower slows more for curves (camera; the map uses it + 0.2, at most 1.8)
  "MavVisionCurve": (True, None, None),  # slow for curves the camera sees (sunnypilot SCC-V), whatever its own toggle
  "MavMapCurve": (True, None, None),  # slow for curves on the offline map (sunnypilot SCC-M), whatever its own toggle
  "MavCurveLeadTime": (1.5, 1.0, 5.0),  # s: be down to the map curve speed this long before the curve (2.5 until 2026-12-15)
  "MavCurveBrake": (0.8, 0.5, 1.5),  # m/s^2: strongest curve slowdown (camera or map; the map plans its ramp at 0.6); 1.5 = planner hard bound
  "MavMapNeedsCamera": (True, None, None),  # act on a map curve only while the camera also sees a curve ahead
  # turns
  "MavTurnAssist": (True, None, None),  # blinker held below LaneTurnValue asks the model to turn (sunnypilot lane turn)
  # camera calibration
  "MavFastCalib": (True, None, None),  # calibrationd: a saved calibration counts as 16 of 50 blocks at start (re-learns in 75 s), saved more often
  # lane position
  "MavLeftLaneBias": (True, None, None),  # leftmost lane of a multilane road: sit further left (room for motorcycles)
  "MavLeftLaneOffset": (0.25, 0.0, 0.40),  # m: how far further left, before the clamp (maverick_left_lane.py)
  "MavLeftLaneLowSpeed": (False, None, None),  # also below 20 mph and through stops (car code curvature correction); off until verified
  # lane changes
  "MavLaneChangeCancel": (True, None, None),  # modeld desire_helper: steering against a started lane change for 0.25 s cancels it
  # display
  "MavStopIndicators": (True, None, None),  # UI only: stop sign and traffic light ahead, with the distance (mav_stop_indicators_bp.py)
  "MavTightCurveWarning": (True, None, None),  # screen only: openpilot asks for a tighter curve than it can steer (maverick_tight_curve.py)
}


def on(key: str) -> bool:
  """A Maverick feature switch, never raising: its default if the file cannot be read."""
  try:
    return bool(get(key))
  except Exception:
    return bool(SETTINGS[key][0])

_cache: dict = {}
_cache_mtime: float | None = None
_cache_checked = 0.0
CHECK_PERIOD = 1.0  # s between file stat checks


def _clamp(key: str, value):
  default, lo, hi = SETTINGS[key]
  if isinstance(default, bool):
    if isinstance(value, str):
      return value.strip().lower() in ("1", "true")
    return bool(value)
  try:
    v = float(value)
  except (TypeError, ValueError):
    return default
  if v != v:  # NaN
    return default
  return min(max(v, lo), hi)


def _load() -> dict:
  global _cache, _cache_mtime, _cache_checked
  now = time.monotonic()
  if _cache_mtime is not None and now - _cache_checked < CHECK_PERIOD:
    return _cache
  _cache_checked = now
  try:
    mtime = PATH.stat().st_mtime
  except OSError:
    _cache, _cache_mtime = {}, -1.0
    return _cache
  if mtime != _cache_mtime:
    try:
      raw = json.loads(PATH.read_text())
      _cache = raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
      _cache = {}
    _cache_mtime = mtime
  return _cache


def get(key: str):
  """The setting's value, clamped to its range, or its default."""
  data = _load()
  return _clamp(key, data[key]) if key in data else SETTINGS[key][0]


def get_all() -> dict:
  return {k: get(k) for k in SETTINGS}


def put(key: str, value) -> None:
  """Store a value (clamped). Written atomically, so a reader never sees half a file."""
  global _cache_mtime
  if key not in SETTINGS:
    raise KeyError(key)
  data = {k: v for k, v in _load().items() if k in SETTINGS}
  data[key] = _clamp(key, value)
  PATH.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp = tempfile.mkstemp(dir=PATH.parent, prefix=".maverick_tune.")
  try:
    with os.fdopen(fd, "w") as f:
      json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, PATH)
  except BaseException:
    try:
      os.unlink(tmp)
    except OSError:
      pass
    raise
  _cache_mtime = None  # re-read on the next get


def reset() -> None:
  """Back to every default."""
  global _cache_mtime
  try:
    PATH.unlink()
  except FileNotFoundError:
    pass
  _cache_mtime = None


def published_entries() -> list[dict]:
  """CarControlSP.params entries, in Params' wire format (bools as 1/0)."""
  out = []
  for key, value in get_all().items():
    encoded = (b"1" if value else b"0") if isinstance(value, bool) else str(value).encode()
    out.append({"key": key, "value": encoded})
  return out
