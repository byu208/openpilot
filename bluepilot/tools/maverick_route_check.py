#!/usr/bin/env python3
"""
Maverick tune (byu208): read a drive's logs and show what happened at each stop and each high-rpm launch.

On the device:
  cd /data/openpilot && python3 bluepilot/tools/maverick_route_check.py /data/media/0/realdata/<route>--<segment>/rlog.zst [more segments]

For every standstill it prints, once a second, what decides whether the truck pulls away:
  ACC hold (cruiseState.standstill, Ford's 3 s hold), whether openpilot asked for Resume
  (carControl.cruiseControl.resume, upstream's rule), the planner's shouldStop, the long control state,
  the requested accel, and the lead's distance and speed. Then every moment the engine passed the rpm
  threshold with openpilot in control, with the gas request and speed at that moment.
"""
import argparse

from openpilot.tools.lib.logreader import LogReader

ENG_VEHICLE_SP_THROTTLE = 0x204  # 516: EngAout_N_Actl, engine rpm


def motorola(data: bytes, start: int, length: int) -> int:
  """A big-endian (DBC @0) unsigned signal."""
  val, bit = 0, start
  for _ in range(length):
    val = (val << 1) | ((data[bit // 8] >> (bit % 8)) & 1)
    bit = bit + 15 if bit % 8 == 0 else bit - 1
  return val


def lead_present(lead) -> bool:
  """openpilot 0.11 renamed LeadData.status to present; read whichever this log has."""
  for name in ("present", "status"):
    try:
      return bool(getattr(lead, name))
    except AttributeError:
      continue
  return False


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("logs", nargs="+")
  ap.add_argument("--rpm", type=float, default=3000.0)
  args = ap.parse_args()

  state = dict(cs=None, cc=None, lp=None, rs=None, rpm=0.0)
  stop_rows, rpm_rows = [], []
  last_stop_sec = last_rpm_sec = -1
  t0 = None
  for path in args.logs:
    for m in LogReader(path):
      w = m.which()
      t0 = m.logMonoTime if t0 is None else t0
      t = (m.logMonoTime - t0) / 1e9
      if w == "carState":
        state["cs"] = m.carState
      elif w == "carControl":
        state["cc"] = m.carControl
      elif w == "longitudinalPlan":
        state["lp"] = m.longitudinalPlan
      elif w == "radarState":
        state["rs"] = m.radarState
      elif w == "can":
        for c in m.can:
          if c.address == ENG_VEHICLE_SP_THROTTLE and c.src in (0, 4) and len(c.dat) == 8:
            state["rpm"] = motorola(c.dat, 28, 13) * 2.0
      if w != "carControl" or state["cs"] is None:
        continue
      cs, cc, lp, rs = state["cs"], state["cc"], state["lp"], state["rs"]
      lead = rs.leadOne if rs is not None else None
      sec = int(t)
      if cs.standstill and sec != last_stop_sec:
        last_stop_sec = sec
        stop_rows.append((t, cs.cruiseState.standstill, cc.enabled, cc.longActive, cc.cruiseControl.resume,
                          lp.shouldStop if lp is not None else None, str(cc.actuators.longControlState), cc.actuators.accel,
                          (lead.dRel, lead.vLead) if lead is not None and lead_present(lead) else None, cs.brakePressed, cs.gasPressed))
      if cc.longActive and state["rpm"] > args.rpm and sec != last_rpm_sec:
        last_rpm_sec = sec
        rpm_rows.append((t, state["rpm"], cs.vEgo * 2.23694, cs.aEgo, cc.actuators.accel))

  print("== standstill, once a second")
  print("t(s)    hold  enabled longActive resumeCmd shouldStop longState  accel  lead(dRel m, vLead m/s)  brake gas")
  for r in stop_rows:
    lead = f"{r[8][0]:5.1f} {r[8][1]:5.2f}" if r[8] else "  none     "
    print(f"{r[0]:7.1f} {r[1]!s:5} {r[2]!s:7} {r[3]!s:10} {r[4]!s:9} {r[5]!s:10} {r[6]:10} {r[7]:6.2f}  {lead:24} {r[9]!s:5} {r[10]!s}")
  print(f"\n== engine over {args.rpm:.0f} rpm with openpilot in control, once a second")
  print("t(s)    rpm    mph    aEgo  accelCmd")
  for r in rpm_rows:
    print(f"{r[0]:7.1f} {r[1]:6.0f} {r[2]:6.1f} {r[3]:6.2f} {r[4]:6.2f}")


if __name__ == "__main__":
  main()
