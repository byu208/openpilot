"""Maverick tune (byu208): the Tailscale keeper (openpilot/system/maverick_tailscale.py), with fake binaries."""
import json
import os
import tempfile
import unittest
from pathlib import Path

from openpilot.system import maverick_tailscale as ts

STATUS_NEEDS_LOGIN = {"BackendState": "NeedsLogin", "AuthURL": "https://login.tailscale.com/a/abc123", "TailscaleIPs": None}
STATUS_RUNNING = {"BackendState": "Running", "AuthURL": "", "TailscaleIPs": ["100.64.1.2", "fd7a:115c::1"]}


class TestMaverickTailscale(unittest.TestCase):
  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    d = Path(self._dir.name)
    self._old = {k: getattr(ts, k) for k in ("DIR", "TAILSCALED", "CLI", "SOCKET", "STATE_DIR", "LOGIN_URL", "STATUS", "LOG")}
    ts.DIR, ts.TAILSCALED, ts.CLI = d, d / "tailscaled", d / "tailscale"
    ts.SOCKET, ts.STATE_DIR, ts.LOGIN_URL, ts.STATUS, ts.LOG = (d / "s.sock", d / "state", d / "login_url",
                                                                d / "status.json", d / "tailscaled.log")

  def tearDown(self):
    for k, v in self._old.items():
      setattr(ts, k, v)
    self._dir.cleanup()

  def _fake_cli(self, status: dict | str):
    out = status if isinstance(status, str) else json.dumps(status)
    ts.CLI.write_text(f"#!/bin/sh\ncat <<'EOF'\n{out}\nEOF\n")
    os.chmod(ts.CLI, 0o755)

  def test_not_installed_does_not_run(self):
    self.assertFalse(ts.should_run(False, None, None))
    ts.TAILSCALED.write_text("#!/bin/sh\n")
    self.assertFalse(ts.should_run(False, None, None))  # not executable, and no cli
    os.chmod(ts.TAILSCALED, 0o755)
    self._fake_cli({})
    self.assertTrue(ts.should_run(True, None, None))

  def test_waiting_for_approval_writes_the_link(self):
    self._fake_cli(STATUS_NEEDS_LOGIN)
    info = ts.summary(ts.backend_status())
    self.assertEqual(info["state"], "NeedsLogin")
    self.assertFalse(ts.needs_login(info))  # a login is already waiting, do not start another
    ts.record(info)
    self.assertEqual(ts.LOGIN_URL.read_text().strip(), STATUS_NEEDS_LOGIN["AuthURL"])
    self.assertEqual(json.loads(ts.STATUS.read_text())["state"], "NeedsLogin")

  def test_connected_removes_the_link_and_keeps_addresses(self):
    ts.LOGIN_URL.write_text("old\n")
    self._fake_cli(STATUS_RUNNING)
    ts.record(ts.summary(ts.backend_status()))
    self.assertFalse(ts.LOGIN_URL.exists())
    self.assertEqual(json.loads(ts.STATUS.read_text())["ips"], STATUS_RUNNING["TailscaleIPs"])

  def test_fresh_daemon_needs_a_login(self):
    self._fake_cli({"BackendState": "NeedsLogin"})
    self.assertTrue(ts.needs_login(ts.summary(ts.backend_status())))

  def test_bad_or_missing_status_is_empty(self):
    self._fake_cli("not json")
    self.assertEqual(ts.backend_status(), {})
    ts.CLI.unlink()
    self.assertEqual(ts.backend_status(), {})
    self.assertEqual(ts.summary({})["state"], "")


if __name__ == "__main__":
  unittest.main()
