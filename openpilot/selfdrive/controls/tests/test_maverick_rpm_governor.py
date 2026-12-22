"""Maverick tune (byu208): the rpm governor on live message types. carControl and carControlSP arrive as capnp readers and pass
through card's own conversion; hand-built stand-ins hid a crash on 2026-12-15."""
import unittest
from types import SimpleNamespace as NS

from opendbc.sunnypilot.car.ford.bluepilot.maverick_tune import MaverickTune
from openpilot.cereal import log
from openpilot.common import maverick_settings as mav
from openpilot.selfdrive.car.helpers import convert_carControlSP


def reader(service, fill):
  msg = log.Event.new_message()
  fill(msg.init(service))
  with log.Event.from_bytes(msg.to_bytes()) as evt:
    return evt.as_builder().as_reader()


class TestRpmGovernorLiveTypes(unittest.TestCase):
  def run_climb(self, params):
    def fill_cc(c):
      c.enabled = c.longActive = True
      c.actuators.accel = 2.0

    def fill_sp(c):
      c.params = params

    evt_cc, evt_sp = reader("carControl", fill_cc), reader("carControlSP", fill_sp)
    tune, sent = MaverickTune(), []
    for k in range(320):  # 4 s at 2300 rpm, then 600 rpm/s to 3740
      rpm = 2300.0 + max(0, k - 200) * 12.0
      cc_sp = convert_carControlSP(evt_sp.carControlSP)
      cs = NS(engine_rpm=rpm, out=NS(vEgo=9.0, aEgo=1.5))
      _, gas = tune.update_long(evt_cc.carControl, cc_sp, cs, evt_cc.carControl.actuators.accel, evt_cc.carControl.actuators.accel, False)
      sent.append((rpm, gas))
    return sent

  def test_published_settings(self):
    sent = self.run_climb(mav.published_entries())  # default limit 3000
    self.assertAlmostEqual(next(g for r, g in sent if r > 3300), 2.0)  # steady, so the PCM upshifts
    self.assertLess(sent[-1][1], 1.0)  # the backstop, from 3400

  def test_switched_off(self):
    params = [p if p["key"] != "MavLaunchGovernor" else {"key": p["key"], "value": b"0"} for p in mav.published_entries()]
    self.assertEqual({g for _, g in self.run_climb(params)}, {2.0})


if __name__ == "__main__":
  unittest.main()
