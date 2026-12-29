"""Maverick (byu208): the "Curve Too Tight" banner (onroad/mav_tight_curve_bp.py) and how the 3X alert renderer draws it.

CarControlSP is serialized and read back, so the code sees the capnp list it gets on the device. No window: fonts and the
drawing calls are replaced. The UI modules are imported inside the test's params prefix, because ui_state can write params."""
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import raylib_nb as rl

import openpilot.cereal.messaging as messaging
from openpilot.common.test import OpenpilotTestCase
from openpilot.system.ui.lib.application import gui_app

RECT = rl.Rectangle(0, 0, 2160, 1080)
SERVICE = "carControlSP"


def params(value: bytes | None, last=True):
  m = messaging.new_message("carControlSP")
  entries = [{"key": "FordPrefLateralControl", "value": b"1"}, {"key": "MavLeftLaneActive", "value": b"1"}]
  if value is not None:
    entries.insert(len(entries) if last else 0, {"key": "MavTightCurve", "value": value})
  m.carControlSP.params = entries
  return messaging.log_from_bytes(m.to_bytes()).carControlSP


class FakeSM:
  def __init__(self, msg, age=0.0):
    self.msg, self.updated = msg, {SERVICE: True}
    self.recv_time = {SERVICE: time.monotonic() - age}

  def update(self, timeout):
    pass

  def __getitem__(self, s):
    return self.msg


class TestTightCurveBanner(OpenpilotTestCase):
  def setUp(self):
    super().setUp()
    from openpilot.selfdrive.ui.bp.onroad import alert_renderer_bp, mav_tight_curve_bp
    from openpilot.selfdrive.ui.onroad.alert_renderer import Alert, AlertSize, AlertStatus
    from openpilot.selfdrive.ui.ui_state import ui_state
    self.renderer_module, self.mtc, self.ui_state = alert_renderer_bp, mav_tight_curve_bp, ui_state
    self.pill = Alert(text1="Turning Right", size=AlertSize.small, status=AlertStatus.normal)
    self.prompt = Alert(text1="Take Control", text2="Turn Exceeds Steering Limit", size=AlertSize.mid, status=AlertStatus.userPrompt)
    self.critical = Alert(text1="TAKE CONTROL IMMEDIATELY", size=AlertSize.full, status=AlertStatus.critical)
    self.reverse = Alert(text1="Reverse\nGear", size=AlertSize.full, status=AlertStatus.normal)
    for p in (mock.patch.object(ui_state, "started", True), mock.patch.object(gui_app, "font", return_value=rl.Font())):
      p.start()
      self.addCleanup(p.stop)
    self.banner = self.mtc.TightCurveBanner()

  def pick(self, alert, msg, age=0.0):
    self.banner._sm = FakeSM(msg, age)
    return self.banner.pick(alert)

  def test_reads_the_published_state(self):
    self.assertIs(self.pick(None, params(b"1")), self.banner.alert)
    self.assertIs(self.pick(None, params(b"1", last=False)), self.banner.alert)
    self.assertIsNone(self.pick(None, params(b"0")))
    self.assertIsNone(self.pick(None, params(None)))
    self.assertIsNone(self.pick(None, messaging.new_message("carControlSP").as_reader().carControlSP))  # empty list

  def test_text_names_the_limit(self):
    self.assertEqual((self.banner.alert.text1, self.banner.alert.text2),
                     ("Curve Too Tight", "Steer Now: Beyond openpilot's 50 m Turn Limit"))

  def test_only_information_gives_way(self):
    self.assertIs(self.pick(self.pill, params(b"1")), self.banner.alert)
    for a in (self.prompt, self.critical, self.reverse):
      self.assertIs(self.pick(a, params(b"1")), a)
    self.assertIs(self.pick(self.pill, params(b"0")), self.pill)

  def test_stale_message(self):
    self.assertIsNone(self.pick(None, params(b"1"), age=1.0))

  def test_offroad(self):
    self.assertIs(self.pick(None, params(b"1")), self.banner.alert)
    with mock.patch.object(self.ui_state, "started", False):
      self.assertIsNone(self.pick(None, params(b"1")))

  def test_error_logs_once_and_leaves_the_alert(self):
    with mock.patch.object(self.mtc.cloudlog, "exception") as log:
      self.assertIs(self.pick(self.prompt, None), self.prompt)
      self.assertIsNone(self.pick(None, params(b"1")))
    self.assertEqual(log.call_count, 1)

  def test_real_socket(self):
    pm = messaging.PubMaster([SERVICE])
    self.assertIsNone(self.banner.pick(None))
    m = messaging.new_message(SERVICE)
    m.carControlSP.params = [{"key": "MavTightCurve", "value": b"1"}]
    for _ in range(100):
      pm.send(SERVICE, m)
      if self.banner.pick(None) is self.banner.alert:
        return
      time.sleep(0.02)
    self.fail("the banner never saw the message")

  def draw(self, alert, msg):
    """One frame of the 3X alert renderer: (box, texts drawn, the alert the brightness hook got)."""
    renderer = self.renderer_module.AlertRendererBP()
    renderer._tight_curve = self.banner
    self.banner._sm = FakeSM(msg)
    with (mock.patch.object(self.renderer_module, "get_alert", return_value=alert),
          mock.patch("openpilot.selfdrive.ui.sunnypilot.onroad.alert_renderer.get_alert", return_value=alert),
          mock.patch.object(self.ui_state, "developer_ui", 0), mock.patch.object(self.ui_state, "onroad_brightness_handle_alerts") as hook,
          mock.patch.object(gui_app, "sunnypilot_ui", return_value=True),
          mock.patch.object(rl, "draw_rectangle_rounded") as box, mock.patch.object(rl, "draw_text_ex") as text):
      renderer._render(RECT)
    r = box.call_args.args[0] if box.call_args else None
    return r and SimpleNamespace(x=r.x, y=r.y, width=r.width, height=r.height), \
      " ".join(c.args[1] for c in text.call_args_list), hook.call_args.args[1]

  def test_drawn_as_a_mid_alert_whatever_it_covers(self):
    for under in (None, self.pill):
      box, text, hooked = self.draw(under, params(b"1"))
      self.assertEqual((box.x, box.y, box.width, box.height), (40, 700, 2080, 340))
      self.assertIn("Curve Too Tight", text)
      self.assertIs(hooked, self.banner.alert)  # wakes a dimmed screen like any alert

  def test_nothing_drawn_when_off(self):
    box, text, hooked = self.draw(None, params(b"0"))
    self.assertEqual((box, text, hooked), (None, "", None))


if __name__ == "__main__":
  unittest.main()
