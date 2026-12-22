"""
Maverick (byu208): stop signs and traffic lights on the road ahead, from a small OpenStreetMap extract on the device.

The extract (PATH) is not part of this repository: it covers one region, and its data is (c) OpenStreetMap
contributors, ODbL. Its build script walks the road graph in advance, so each road segment already carries the road
distance to the next stop sign or signal that applies to your side, for each way along it. All that is left to do
here is to find the segment you are on: the nearest one that runs your way, by bp_map_ahead's rules
(bluepilot/selfdrive/map_ahead/ahead.py match). bp_map_ahead's own graph is not used because it takes about two
seconds and a good deal of memory to load a tile, which the UI process cannot spare.

The file is memory-mapped, so only the pages around the truck are ever read.
"""
import json
import os
from dataclasses import dataclass

import numpy as np

from openpilot.bluepilot.selfdrive.map_ahead.ahead import HEADING_COST, MAX_HEADING_DIFF

PATH = os.environ.get("MAV_STOPS_PATH", "/data/maverick_stops/stops.bin")
MAGIC = b"MAVSTOP1"
MAX_HEADER = 65536
NONE = 0xFFFF
SIGNAL, STOP = 1, 2
MATCH_RADIUS = 16.0  # m from a road's centerline (bp_map_ahead: 25): farther than that the fix is not to be trusted
STAY_BONUS = 3.0     # m: as bp_map_ahead's, but half of it, so that a wrong branch at a fork is left sooner
SEG = np.dtype([("ax", "<i2"), ("ay", "<i2"), ("bx", "<i2"), ("by", "<i2"), ("ctl", "<i4", 2), ("dist", "<u2", 2),
                ("road", "<u2"), ("one_way", "u1"), ("rank", "u1")])
CTL = np.dtype([("kind", "u1"), ("setback_dm", "u1")])


@dataclass(frozen=True)
class RoadMatch:
  road: int
  offset: float                 # m from the road's centerline
  control: int | None = None    # the stop sign or signal ahead: a number that stays the same while it is ahead
  kind: int = 0                 # SIGNAL or STOP
  node: float = 0.0             # m along the road to its map point
  setback: float = 0.0          # m before that point where a truck stops

  @property
  def distance(self) -> float:
    return self.node - self.setback


class StopMap:
  def __init__(self, path: str):
    """Raises when the file is missing or is not a readable extract."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
      if f.read(len(MAGIC)) != MAGIC:
        raise ValueError("not a stop extract")
      n = int.from_bytes(f.read(4), "little")
      if not 0 < n <= MAX_HEADER:
        raise ValueError("bad header length")
      h = json.loads(f.read(n))
    if h["version"] != 1:
      raise ValueError(f"extract version {h['version']}")
    self.header = h
    self.nx, self.ny, self.cell = int(h["nx"]), int(h["ny"]), float(h["cell"])

    def array(name: str, dtype) -> np.ndarray:
      a = h["arrays"][name]
      if a["offset"] + a["count"] * np.dtype(dtype).itemsize > size:
        raise ValueError(f"{name}: file cut short")
      return np.memmap(path, dtype=dtype, mode="r", offset=a["offset"], shape=(a["count"],))

    self.cells, self.segments, self.controls = array("cells", "<u4"), array("segments", SEG), array("controls", CTL)
    if len(self.cells) != self.nx * self.ny + 1 or int(self.cells[-1]) != len(self.segments):
      raise ValueError("grid does not fit the segments")

  def _near(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Segments in the 3x3 cells around a position, with their ends in m from the position."""
    cx, cy = int((x - self.header["x0"]) // self.cell), int((y - self.header["y0"]) // self.cell)
    if not (1 <= cx < self.nx - 1 and 1 <= cy < self.ny - 1):
      return None
    segs, a, b = [], [], []
    for row in range(cy - 1, cy + 2):
      k = row * self.nx + cx - 1
      bounds = np.array(self.cells[k:k + 4])
      s = np.array(self.segments[bounds[0]:bounds[3]])
      col = np.repeat(np.arange(3), np.diff(bounds.astype(np.int64)))
      ox = self.header["x0"] + (cx - 1 + col) * self.cell - x
      oy = self.header["y0"] + row * self.cell - y
      segs.append(s)
      a.append(np.stack([s["ax"] * 0.1 + ox, s["ay"] * 0.1 + oy], 1))
      b.append(np.stack([s["bx"] * 0.1 + ox, s["by"] * 0.1 + oy], 1))
    return np.concatenate(segs), np.concatenate(a), np.concatenate(b)

  def match(self, lat: float, lon: float, bearing: float, ahead: float = 0.0, prev_road: int | None = None) -> RoadMatch | None:
    """The road under a position moved ahead m along a bearing (compass degrees), and the next control on it."""
    h = self.header
    r = np.radians(bearing)
    x = (lon - h["lon0"]) * h["kx"] + ahead * float(np.sin(r))
    y = (lat - h["lat0"]) * h["ky"] + ahead * float(np.cos(r))
    near = self._near(x, y)
    if near is None or len(near[0]) == 0:
      return None
    s, a, b = near
    d = b - a
    n2 = np.maximum((d ** 2).sum(1), 1e-9)
    t = np.clip(-(a * d).sum(1) / n2, 0.0, 1.0)
    dist = np.hypot(*(a + d * t[:, None]).T)
    diff = np.abs((np.degrees(np.arctan2(d[:, 0], d[:, 1])) - bearing + 180.0) % 360.0 - 180.0)
    forward = diff <= 90.0
    dh = np.where(forward, diff, 180.0 - diff)
    cost = dist + HEADING_COST * dh
    if prev_road is not None:
      cost = cost - STAY_BONUS * (s["road"] == prev_road)
    bad = (dist > MATCH_RADIUS) | (dh > MAX_HEADING_DIFF) | ((s["one_way"] != 0) & ~forward)
    cost = np.where(bad, np.inf, cost)
    j = int(np.argmin(cost))
    if not np.isfinite(cost[j]):
      return None
    side = 0 if forward[j] else 1
    road, offset, control = int(s["road"][j]), float(dist[j]), int(s["ctl"][j, side])
    if control < 0 or int(s["dist"][j, side]) == NONE:
      return RoadMatch(road, offset)
    c = self.controls[control]
    rest = (1.0 - t[j] if forward[j] else t[j]) * float(np.sqrt(n2[j]))
    return RoadMatch(road, offset, control, int(c["kind"]), rest + int(s["dist"][j, side]) * 0.1, int(c["setback_dm"]) * 0.1)
