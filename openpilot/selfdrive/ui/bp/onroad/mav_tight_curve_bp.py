"""
Maverick (byu208): the "Curve Too Tight" banner on the comma 3X road view.

controlsd decides (selfdrive/controls/lib/maverick_tight_curve.py) and publishes MavTightCurve in CarControlSP.params;
this reads it and hands the alert renderer an Alert to draw while selfdrived has nothing more important to say. The
prebuilt alert list (EventName) cannot learn a new event, so this is drawn by the UI alone: no sound, no engagement
effect, nothing sent.

Any exception is logged once and turns the banner off until the UI restarts.
"""
import time

import openpilot.cereal.messaging as messaging
from opendbc.bluepilot_lateral.core.values_ext import CURVATURE_MAX
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.maverick_tight_curve import KEY
from openpilot.selfdrive.ui.onroad.alert_renderer import Alert, AlertSize, AlertStatus
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.multilang import tr

SERVICE = "carControlSP"
STALE_S = 0.5  # s without a message: controlsd is not running, say nothing


def _published(params) -> bool:
  """MavTightCurve in a CarControlSP.params list. controlsd puts it last, so that is looked at first."""
  n = len(params)
  return any(params[i].value == b"1" for i in range(n - 1, -1, -1) if params[i].key == KEY)


class TightCurveBanner:
  def __init__(self):
    self.failed = False
    self.alert = Alert(text1=tr("Curve Too Tight"), text2=tr("Steer Now: Beyond openpilot's {} m Turn Limit").format(round(1 / CURVATURE_MAX)),
                       size=AlertSize.mid, status=AlertStatus.userPrompt)
    self._sm: messaging.SubMaster | None = None
    self._on = False

  def pick(self, alert: Alert | None) -> Alert | None:
    """The alert to draw: selfdrived's, unless the banner is on and that one is only information. Never raises."""
    if self.failed:
      return alert
    try:
      on = self._update()
    except Exception:
      self.failed = True
      self._sm = None
      cloudlog.exception("Maverick tight-curve banner failed, off for the rest of this run")
      return alert
    informational = alert is None or (alert.status == AlertStatus.normal and alert.size != AlertSize.full)
    return self.alert if on and informational else alert

  def _update(self) -> bool:
    if not ui_state.started:
      self._on = False
      return False
    if self._sm is None:
      self._sm = messaging.SubMaster([SERVICE])
    self._sm.update(0)
    if self._sm.updated[SERVICE]:
      self._on = _published(self._sm[SERVICE].params)
    return self._on and time.monotonic() - self._sm.recv_time[SERVICE] < STALE_S
