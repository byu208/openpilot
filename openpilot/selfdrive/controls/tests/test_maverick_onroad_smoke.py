"""Maverick tune (byu208): onroad smoke test. Runs the real plannerd, controlsd and card process loops (openpilot's
process_replay, inside an OPENPILOT_PREFIX: own params and messaging namespace) on messages from a logged drive, and
fails if any of them dies or if a guarded Maverick addition logged a failure.

Why: on 2026-12-15 every unit test passed and the device booted clean parked, yet plannerd died on the first engaged
frame of the drive home: the new camera-curve code sliced a capnp list reader (modelV2.position.x), which unit tests
never saw because they fed Python lists. Only the live message types and the engaged-only code paths catch that class.

Needs a drive's rlog(s), which are not in the repository (they hold location and vehicle data). Give them with
  MAV_SMOKE_RLOGS=/data/media/0/realdata/<route>--<seg>/rlog.zst[,more]   (a few minutes; any Maverick drive)
Without it every test is skipped. Optional: MAV_SMOKE_SECONDS (default 180) limits the stretch replayed. On the
comma, controlsd + card replay at about 1.5x real time, so 180 s takes about 5 minutes; run it on its own.

plannerd is replayed twice: as logged, and with every carControl rewritten to engaged, so that Smart Cruise Control
(camera and map curve speeds, the Maverick approach target, the curve braking floor and jerk) runs on every frame of
the stretch whether or not the driver engaged. controlsd and card run together as logged, so the left-lane detector
(controlsd_ext) and the Ford lateral that applies its shift (lateral_curv_ext) see real modelV2 and CarControlSP.

A replayed process that dies would leave process_replay waiting forever (it waits for the process in C), so a watchdog
thread ends the whole run with exit status 3 and a "REPLAYED PROCESS DIED" line instead of hanging.
"""
import copy
import gc
import os
import sys
import threading
import time
import unittest

MARKERS = ("Maverick camera-curve approach failed", "Maverick left-lane shift failed",
           "Maverick low-speed left-lane correction failed", "Maverick in-curve hold failed",
           "Maverick map curve ramp failed", "Maverick map curve agreement gate failed",
           "Maverick tight-curve warning failed", "Maverick first-gear rules failed")


def _rlogs() -> list[str]:
  return [p for p in os.environ.get("MAV_SMOKE_RLOGS", "").split(",") if p]


def _load(seconds: float):
  from openpilot.tools.lib.logreader import LogReader
  msgs = []
  for f in _rlogs():
    msgs.extend(LogReader(f))
  msgs.sort(key=lambda m: m.logMonoTime)
  # from the first CAN frame: a few logged messages (e.g. initData) carry earlier timestamps than the segment
  t0 = next(m.logMonoTime for m in msgs if m.which() == "can")
  return [m for m in msgs if (m.logMonoTime - t0) / 1e9 <= seconds or m.which() in ("carParams", "initData")]


def _engaged(msgs):
  out = []
  for m in msgs:
    if m.which() == "carControl":
      b = m.as_builder()
      b.carControl.enabled = b.carControl.latActive = b.carControl.longActive = True
      m = b.as_reader()
    out.append(m)
  return out


def _configs(names):
  from openpilot.selfdrive.test.process_replay import process_replay as pr
  out = []
  for n in names:
    cfg = copy.deepcopy(pr.get_process_config(n))
    if n == "plannerd" and "longitudinalPlanSP" not in cfg.subs:
      cfg.subs = cfg.subs + ["longitudinalPlanSP"]
    if n == "controlsd" and "carControlSP" not in cfg.subs:
      cfg.subs = cfg.subs + ["carControlSP"]
    if n == "card":
      cfg.pubs = cfg.pubs + [s for s in ("carControlSP", "longitudinalPlanSP") if s not in cfg.pubs]
    out.append(cfg)
  return out


def _no_rt(cores, priority):
  gc.disable()


@unittest.skipUnless(_rlogs(), "set MAV_SMOKE_RLOGS to a drive's rlog(s) to run the onroad smoke test")
class TestMaverickOnroadSmoke(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    from openpilot.common.bluepilot import sentry
    from openpilot.selfdrive.test.process_replay import process_replay as pr
    import openpilot.common.realtime as rt
    sentry._off = True  # replay crashes stay out of the device's crash folder; the test fails on them anyway
    # Parked, the device's power save takes cores 4-7 offline, so the processes' core pinning fails (EINVAL): no
    # real-time priority or pinning in the replay. Forked children inherit this; also patched in modules that
    # imported it by name already. Restored in tearDownClass.
    cls._rt_orig = rt.config_realtime_process
    cls._rt_patched = [m for m in list(sys.modules.values()) if getattr(m, "config_realtime_process", None) is cls._rt_orig]
    for m in cls._rt_patched:
      m.config_realtime_process = _no_rt

    # watchdog: a replayed process exiting mid-replay ends the run (see the module docstring)
    cls._procs, cls._stopping = [], [False]
    cls._orig_start, cls._orig_stop = pr.ProcessContainer._start_process, pr.ProcessContainer.stop

    def start(container):
      cls._orig_start(container)
      cls._procs.append((container, container.process.proc))

    def stop(container):
      cls._stopping[0] = True
      return cls._orig_stop(container)
    pr.ProcessContainer._start_process, pr.ProcessContainer.stop = start, stop

    def watch():
      while True:
        time.sleep(0.2)
        for container, p in list(cls._procs):
          if p is not None and p.exitcode is not None and not cls._stopping[0]:
            err = ""
            try:
              if container.capture is not None:
                err = container.capture.read_outerr()[1][-4000:]
            except Exception:
              pass
            print(f"\n{err}\nREPLAYED PROCESS DIED: {container.cfg.proc_name} exited with {p.exitcode}", flush=True)
            for _, q in cls._procs:
              if q is not None and q.exitcode is None:
                q.kill()
            os._exit(3)
    threading.Thread(target=watch, daemon=True).start()

    cls.msgs = _load(float(os.environ.get("MAV_SMOKE_SECONDS", "180")))

  @classmethod
  def tearDownClass(cls):
    from openpilot.selfdrive.test.process_replay import process_replay as pr
    for m in cls._rt_patched:
      m.config_realtime_process = cls._rt_orig
    pr.ProcessContainer._start_process, pr.ProcessContainer.stop = cls._orig_start, cls._orig_stop

  def replay(self, names, msgs):
    from openpilot.selfdrive.test.process_replay import process_replay as pr
    store: dict = {}
    self._procs.clear()
    self._stopping[0] = False
    out = pr.replay_process(_configs(names), msgs, captured_output_store=store, disable_progress=True)
    for name, cap in store.items():
      text = (cap.get("out") or "") + (cap.get("err") or "")
      for marker in MARKERS:
        self.assertNotIn(marker, text, msg=f"{name} logged a guarded Maverick failure")
      self.assertNotIn("Traceback", text, msg=f"{name} printed a traceback:\n{text[-3000:]}")
    return out

  def test_plannerd_engaged_every_frame(self):
    msgs = _engaged(self.msgs)
    n_model = sum(1 for m in msgs if m.which() == "modelV2")
    out = self.replay(["plannerd"], msgs)
    plans = [m for m in out if m.which() == "longitudinalPlanSP"]
    self.assertGreater(len(plans), 0.9 * n_model)  # one plan per model frame, to the end
    states = {str(m.longitudinalPlanSP.smartCruiseControl.vision.state) for m in plans}
    # SCC-V ran engaged (enabled or a turn state), so the Maverick approach code ran on live message types
    self.assertTrue(states & {"enabled", "entering", "turning", "leaving", "overriding"}, msg=str(states))

  def test_plannerd_as_logged(self):
    n_model = sum(1 for m in self.msgs if m.which() == "modelV2")
    out = self.replay(["plannerd"], self.msgs)
    self.assertGreater(sum(1 for m in out if m.which() == "longitudinalPlan"), 0.9 * n_model)

  def test_controlsd_and_card_as_logged(self):
    n_sds = sum(1 for m in self.msgs if m.which() == "selfdriveState")
    out = self.replay(["controlsd", "card"], self.msgs)
    sp = [m for m in out if m.which() == "carControlSP"]
    self.assertGreater(len(sp), 0.9 * n_sds)
    keys = {p.key for p in sp[-1].carControlSP.params}
    self.assertTrue({"MavLeftLaneShift", "MavLeftLaneActive", "MavCurveBraking", "MavTightCurve"} <= keys, msg=str(keys))
    self.assertGreater(sum(1 for m in out if m.which() == "sendcan"), 0.9 * n_sds)  # card ran its controls loop


if __name__ == "__main__":
  unittest.main()
