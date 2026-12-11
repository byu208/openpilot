"""
Maverick tune (byu208): keep Tailscale running on the comma, so the owner's own machines can reach it over SSH on any
network (phone hotspot, LTE, home), not only on the office LAN.

The binaries live in /data/tailscale; the office poller puts them there while the truck is parked. Without them this
process does not run. tailscaled runs in userspace-networking mode: it needs no root and changes no routes, DNS or
firewall on the device; connections that arrive over the tailnet are handed to local services (sshd on port 22).

It is never part of driving: selfdrived ignores it, tailscaled runs at the lowest CPU priority, and nothing here
touches openpilot. The first start waits for the owner to approve the device; the approval link is written to
/data/tailscale/login_url for the poller to pick up, and removed once the device is connected.
"""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

DIR = Path(os.environ.get("MAV_TAILSCALE_DIR", "/data/tailscale"))
TAILSCALED = DIR / "tailscaled"
CLI = DIR / "tailscale"
SOCKET = DIR / "tailscaled.sock"
STATE_DIR = DIR / "state"
LOGIN_URL = DIR / "login_url"
STATUS = DIR / "status.json"
LOG = DIR / "tailscaled.log"

HOSTNAME = "maverick-comma"
LOG_MAX = 1 << 20  # bytes; the log is restarted past this
CHECK_PERIOD = 30.0  # s between status checks
BACKOFF_MIN, BACKOFF_MAX = 5.0, 300.0  # s before restarting a tailscaled that died


def installed() -> bool:
  return TAILSCALED.is_file() and os.access(TAILSCALED, os.X_OK) and CLI.is_file() and os.access(CLI, os.X_OK)


def should_run(started, params, CP) -> bool:
  return installed()


def _cli(*args: str, timeout: float = 15.0) -> subprocess.CompletedProcess:
  return subprocess.run([str(CLI), f"--socket={SOCKET}", *args], capture_output=True, text=True, timeout=timeout)


def backend_status() -> dict:
  """tailscale status --json, or {} if tailscaled is not answering."""
  try:
    r = _cli("status", "--json")
    data = json.loads(r.stdout) if r.stdout.strip() else {}
    return data if isinstance(data, dict) else {}
  except Exception:
    return {}


def summary(status: dict) -> dict:
  """The parts of the status worth keeping: state, the device's tailnet addresses, the approval link."""
  self_node = status.get("Self") or {}
  ips = status.get("TailscaleIPs") or self_node.get("TailscaleIPs") or []
  return {"state": status.get("BackendState") or "", "ips": list(ips), "auth_url": status.get("AuthURL") or ""}


def _write_atomic(path: Path, text: str) -> None:
  tmp = path.with_name("." + path.name + ".tmp")
  tmp.write_text(text)
  os.replace(tmp, path)


def record(info: dict) -> None:
  """Keep status.json current, and login_url only while the device waits for approval."""
  if info["state"] == "NeedsLogin" and info["auth_url"]:
    _write_atomic(LOGIN_URL, info["auth_url"] + "\n")
  elif info["state"] == "Running":
    LOGIN_URL.unlink(missing_ok=True)
  _write_atomic(STATUS, json.dumps({"state": info["state"], "ips": info["ips"], "time": int(time.time())}) + "\n")


def needs_login(info: dict) -> bool:
  return info["state"] in ("NeedsLogin", "NoState") and not info["auth_url"]


def _start_daemon() -> subprocess.Popen:
  STATE_DIR.mkdir(parents=True, exist_ok=True)
  if LOG.exists() and LOG.stat().st_size > LOG_MAX:
    os.replace(LOG, LOG.with_suffix(".log.old"))
  with open(LOG, "ab") as log:
    return subprocess.Popen(["nice", "-n", "19", str(TAILSCALED), "--tun=userspace-networking",
                             f"--statedir={STATE_DIR}", f"--socket={SOCKET}", "--port=41641"],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def _start_login() -> subprocess.Popen:
  # waits until the owner approves; the link shows up in the status as AuthURL
  return subprocess.Popen([str(CLI), f"--socket={SOCKET}", "up", f"--hostname={HOSTNAME}",
                           "--accept-dns=false", "--accept-routes=false"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def _stop(p: subprocess.Popen | None) -> None:
  if p is not None and p.poll() is None:
    p.terminate()
    try:
      p.wait(timeout=5)
    except subprocess.TimeoutExpired:
      p.kill()


def main() -> None:
  def _exit(signum, frame):
    raise SystemExit(0)
  signal.signal(signal.SIGTERM, _exit)

  daemon: subprocess.Popen | None = None
  login: subprocess.Popen | None = None
  backoff = BACKOFF_MIN
  try:
    while installed():
      if daemon is None or daemon.poll() is not None:
        if daemon is not None:
          time.sleep(backoff)
          backoff = min(BACKOFF_MAX, backoff * 2)
        daemon = _start_daemon()
        time.sleep(5)

      info = summary(backend_status())
      if needs_login(info) and (login is None or login.poll() is not None):
        login = _start_login()
      if info["state"] == "Running":
        backoff = BACKOFF_MIN
      try:
        record(info)
      except OSError:
        pass
      time.sleep(CHECK_PERIOD)
  finally:
    _stop(login)
    _stop(daemon)


if __name__ == "__main__":
  main()
