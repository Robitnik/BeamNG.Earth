"""Winter road-state probe : the snow kernel's road rows at a point, hour by hour, from the real
Open-Meteo forcing the server would use (the same request: weather.hourly_url, 240 h back, 6 h ahead).

    python tools/winter_probe.py 50.41 16.16 [--hours 72] [--json saved.json] [--save saved.json]

Prints per UTC hour: air / surface temperature, rain / snow, then the condition of each plow class P0..P4 and of
their bridge decks (P0..P4), with the pavement temperature of P3. --json reads a saved response instead of the network.
Read-only: no game, no server state.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))

import snow  # noqa: E402
import weather  # noqa: E402

SHORT = {"dry": "dry", "damp": "dmp", "wet": "WET", "salt_wet": "sWt", "frost": "FRS", "black_ice": "BLK",
         "ice": "ICE", "wet_ice": "WIC", "slush": "slu", "dusting": "dus", "loose": "los", "packed": "PAK",
         "packed_icy": "PKI", "icy_spots": "spt"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("lat", type=float)
    ap.add_argument("lon", type=float)
    ap.add_argument("--hours", type=int, default=72, help="hours to print, ending at the current one")
    ap.add_argument("--json", help="a saved Open-Meteo hourly response")
    ap.add_argument("--save", help="save the response here")
    ap.add_argument("--elev", type=int, default=None, help="the site's elevation m (default: the forcing cell's)")
    a = ap.parse_args(argv)
    if a.json:
        with open(a.json, encoding="utf-8") as f:
            om = json.load(f)
    else:
        url = weather.hourly_url(a.lat, a.lon, 240, 6)
        req = urllib.request.Request(url, headers={"User-Agent": "bne-winter-probe"})
        with urllib.request.urlopen(req, timeout=30) as r:
            om = json.loads(r.read().decode("utf-8"))
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump(om, f)
    recs, times, z_cell, _off = snow.records(om)
    now = time.time()
    cur = snow.hour_index(times, now)
    regime = snow.regime_at(a.lat, a.lon)
    z = a.elev if a.elev is not None else z_cell
    print(f"site {a.lat:.3f},{a.lon:.3f} elev {z} m (cell {z_cell}) regime M{regime}; rows {len(times)}, now = row {cur}")
    print("UTC              air   surf  rain snowWE | P0  P1  P2  P3  P4  | deck P0..P4          | P3 pave  ground")
    F = snow.F
    prev_bin = -1
    for i in range(max(0, cur - a.hours + 1), min(len(times), cur + 7)):
        m = snow.message(recs, i, times[i], a.lat, a.lon, z, z_cell, regime, prev_bin)
        prev_bin = m["ground"][1]
        r = recs[i]

        def v(key, s=100.0):
            x = int(r[F[key]])
            return float("nan") if x == snow.MISSING else x / s
        roads = " ".join(SHORT.get(x[0], x[0][:3]) for x in m["roads"])
        decks = " ".join(SHORT.get(x[0], x[0][:3]) for x in m["bridges"])
        mark = " <- now" if i == cur else (" (fc)" if i > cur else "")
        print(f"{time.strftime('%m-%d %H:%M', time.gmtime(times[i]))}  {v('F_T2M'):5.1f} {v('F_TSURF'):5.1f} "
              f"{v('F_PRECIP'):4.1f} {v('F_SNOWWE'):5.1f}  | {roads} | {decks} | {m['roads'][3][2]:6.1f}  "
              f"{m['ground'][0]:5.1f}mm{mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
