#!/usr/bin/env python3
"""What the server makes of the roads round a point, surface-wise (plan 062: field tracks drawn as rutted dirt where the
aerial shows a pale hard road).

    python tools/roadsurf_probe.py LAT LON [--half 150] [--measure] [--cache DIR]

For each road whose line comes within HALF m of the point: its class, OSM way (src_record), tracktype, the map's
surface value and where it came from (S1 mapped, S3 the tracktype), the aerial's verdict kept (roadsurf store, this
run's rules; BNE_ROADSURF_NOW=1 here, so a verdict made a second ago counts), and the kind the road is drawn with
(roads.surface_kind of the value the specs use: the verdict first, the tracktype after).

--measure: the cells under the point are judged first (roadsurf.measure_area: the verdicts made are kept in the store,
as the game's block process does after a photo), then listed. Needs the z17 tiles of the place on the disk (the game
has been there) and the kernel at fast.MIN_VERSION.
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
os.environ.setdefault("BNE_ROADSURF_NOW", "1")

import numpy as np  # noqa: E402

VERDICT = {1: "PAVED", 2: "UNPAVED", 3: "GRAVEL"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lat", type=float)
    ap.add_argument("lon", type=float)
    ap.add_argument("--half", type=float, default=150.0)
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    import mapcells
    import mapdata
    import roads
    import roadsurf
    md = mapdata.MapData(a.cache or mapdata.DEFAULT_CACHE)
    dlat = a.half / 110540.0
    dlon = a.half / (111320.0 * math.cos(math.radians(a.lat)))
    box = (a.lat - dlat, a.lon - dlon, a.lat + dlat, a.lon + dlon)
    if a.measure:
        for got in roadsurf.measure_area(md, *box):
            got = {k: v for k, v in got.items() if k not in ("feats", "verdict", "rows")}
            print("measured:", got)
    seen = set()
    for key in mapcells.cells_for_bbox(*box):
        f = md.cell(key, layers=("roads",)).layers.get("roads")
        if f is None or not len(f):
            continue
        cls = f.attrs.get("class")
        rec = f.attrs.get("src_record")
        tt = f.attrs.get("osm_tracktype")
        src = f.attrs.get("surface_src")
        raw = roads._map_surface_values(f)
        verd = roadsurf.layer_verdicts(f)
        specs = roads.road_specs(f)     # (what the tiles are drawn from)
        for i in range(len(f)):
            fid = str(f.ids[i])
            if fid in seen:
                continue
            ll = np.concatenate([np.asarray(r, np.float64)[:, :2] for part in f.parts(i) for r in part])
            d = np.hypot((ll[:, 0] - a.lon) * 111320.0 * math.cos(math.radians(a.lat)), (ll[:, 1] - a.lat) * 110540.0)
            if float(d.min()) > a.half:
                continue
            seen.add(fid)
            v = verd.get(i)
            sp = specs[i]
            kind = "-" if sp is None else f"{sp.kind}/{sp.surf}"
            print(f"{str(rec[i]) if rec is not None else fid:16s} {str(cls[i]):12s} "
                  f"tracktype={str(tt[i]) if tt is not None else '-':7s} map={str(raw[i]):10s} "
                  f"src={str(src[i]) if src is not None else '-':14s} photo={VERDICT.get(v, '-'):7s} "
                  f"drawn={kind}  ({d.min():.0f} m)")


if __name__ == "__main__":
    main()
