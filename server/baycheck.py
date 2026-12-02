"""Bus bays where they really are (docs/new/053_road-bays-2plus1, step B; the user, 2026-11-30: "виїмки типу автобусних
зупинок, з'їзди"; their choice: "rule + photo check").

Neither the map nor the ground photo says where a stop has a bay. OpenStreetMap's bus_bay=* is on 193 ways of Czechia's
59 000 stops (31 of Ukraine's 39 000: Geofabrik taginfo, 2026-11-30); the z17 photo (0.76 m) shows a 3 m bay as a smear
beside the parking and the mouths round it; and the road's class or speed alone guessed about half of 20 stops round
Náchod wrong (plan 053, step 0). So a stop the rule lets have one is looked at in a detailed photo:

  rule      a bus stop (shelters.is_shelter) on a trunk .. tertiary road, -1 .. 8 m beyond its mapped edge, the road
            (its pieces that go straight on joined: Overture cuts it at every junction) running REACH_M either way;
  photo     the national orthophoto (imagery_regional.REGIONAL in the stop's country: ČÚZK, GUGiK, ...) at z19 (~0.2 m)
            along the road, ±40 m round the stop, rectified: the stop's own marking (a white box with a zigzag, ČSN
            V 11a; a yellow zigzag elsewhere) and the lane's edge line before and after it. A bay where the edge line
            runs on between the lane and the box (the box beside the lane); none where the box is on the lane (the line
            beyond it), none without a box. The box's stretch is the bay's; its depth from the line to the box's far
            side. On the 17 candidates of the 20 stops it was built on (plan 053): both bays with a box found, none
            false; on 95 more round Trutnov, Dvůr Králové, Hradec and Náchod: 6 found, 5 real by the 0.06 m photo, the
            sixth's marking worn (unclear). A bay without a visible box is missed (b5): a missed bay is a stop on the
            road, a false one asphalt on a verge.
            (A first try measured the paving's widening instead: 19 / 20 where it was tuned, 1-2 / 11 on fresh stops:
            a paved verge, a parking or a forest's edge reads as a bay. judge keeps it, unused.)
  no photo  where no regional photo covers the stop (Ukraine), the rule alone: outside a town (the land cover),
            trunk .. secondary, no other road's centre line through the pocket.

The verdicts (BAY / NONE) are kept per map cell of the stop on the disk (<cache>/baycheck/v<FORMAT>/z/x/y.json) with
the time each was made, and used from the next server start on, as roadsurf's (roadsurf.t0): a run never grows a bay
while it runs, and whatever is kept across runs and built from the roads carries their digest in its key (roadsurf's
cell_tags / area_tags hold it). A stop whose photo could not be had is asked again later. The looking runs in a
thread of earthd's own after a block's photo (earthd._baycheck_area), nothing waiting on it.

A bay is drawn as the passing places are (roadends.py): a pad of the road's asphalt beside it (roadcorners' fills: the
ground paint, the photo's asphalt, the near tiles' road mask, the trees kept off) held at the road's height (grade).

BNE_BAY_CHECK=off: none of it.
"""
import hashlib
import json
import logging
import math
import os
import threading
import time

import numpy as np
import dmath
import dnp

log = logging.getLogger("earthd.baycheck")

ON = os.environ.get("BNE_BAY_CHECK", "on").strip().lower() not in ("off", "0", "no", "false")
FORMAT = 9                  # 4: built from the drawn edge; 3: a zigzag alone; 2: the zigzag, the kerb (plan 053, 2026-12-01)
NONE, BAY, UNSURE = 0, 1, 2

RULE_CLASSES = {"trunk", "primary", "secondary", "tertiary"}
RULE_ONLY_CLASSES = {"trunk", "primary", "secondary"}      # (no photo to look at: the surer classes alone)
EDGE_NEAR_M = (-1.0, 8.0)   # the stop's distance beyond the carriageway edge
REACH_M = 60.0              # m along the road either side of the stop looked at
MIN_RUN_M = 2 * REACH_M - 20.0      # the road must run this far round the stop (a piece cut short: no verdict)
ZOOM = 20                   # (~0.1 m: a town bay's kerb; z19 missed Na Babí's)
MAX_TILES = 64              # XYZ tiles a look fetches at most
STEP_S, STEP_U = 1.0, 0.25  # m along / across
OUT_M = 9.0                 # m beyond the road's mapped edge looked at
BASE_FROM_M = 38.0          # the window's ends (|s| from this on) give the road's own edge
BAY_MIN_W, BAY_MAX_W = 2.2, 6.0     # m the paving reaches farther at a bay
BAY_MIN_RUN_M = 15.0
BAY_NEAR_M = 30.0           # the bay's stretch reaches to within this of the stop
GAP_M = 1.0                 # a run of this much not-paving ends the paving (markings, kerb stones, a sign's foot less)
UNKNOWN_GAP_M = 2.0         # ... and of this much shade (tuned on plan 053's 20 stops round Náchod: 1.0-2.0 all right,
                            # 3.0 cut b1's bay short, 4.0 ran s1's into the shaded verge)
CAPPED_MAX = 0.3            # of a bay's stretch may reach OUT_M (a side road or a yard behind it: no bay)
MOUTH_M = 6.0               # m round another road's mouth on the stop's side no bay's stretch reaches (it is the mouth)
# the drawn bay: depth (ČSN 73 6425-1 6.2.1.10: 3.5 m on rural roads, 3.0 / 3.25 elsewhere) when the photo gave none,
# its stopping stretch, the entry and exit tapers (table 4, rural: 50 / 50 m; the photo's own where measured)
DEPTH_M = (2.75, 3.5)
RULE_DEPTH_M, RULE_STOP_M, TAPER_IN_M, TAPER_OUT_M = 3.0, 15.0, 25.0, 20.0
INSET_M = 0.3               # the pad starts this far inside the road's edge: no gap to its mesh

# a pixel's kind (0-255 RGB): vegetation by its excess green, bare soil / roofs by red over blue with saturation, dark
# (shade, a car) unknown; the rest paving (asphalt, concrete, paint)
EXG_VEG = 18
SOIL_RB, SOIL_SAT, SOIL_GB = 30, 35, 8
DARK_L = 50.0
PAVING, OTHER, UNKNOWN = 1, 0, 2

_lock = threading.Lock()
_entries = {}
_digests = {}


# ------------------------------------------------------------------------------------------------------- the store

def cache_dir():
    import roadsurf
    return roadsurf.cache_dir()


def _path(cell):
    z, x, y = str(cell).split("/")
    return os.path.join(cache_dir(), "baycheck", f"v{FORMAT}", z, x, f"{y}.json")


def _read(cell):
    try:
        with open(_path(cell), encoding="utf-8") as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def entry(cell):
    """{stop id: record} of the stops whose cell is `cell`, as this run uses them (made before roadsurf.t0())."""
    import roadsurf
    cell = str(cell)
    if not roadsurf.NOW:
        with _lock:
            got = _entries.get(cell)
        if got is not None:
            return got
    lim = roadsurf.t0()
    got = {}
    for sid, rec in (_read(cell).get("v") or {}).items():
        if isinstance(rec, dict) and rec.get("v") in (NONE, BAY, UNSURE) and float(rec.get("t", 1e30)) < lim:
            got[sid] = rec
    with _lock:
        _entries[cell] = got
        _digests.pop(cell, None)
    return got


def digest(cell):
    """A short hash of the bays cell holds this run ("" for none: a cell without one is as before)."""
    if not ON:
        return ""
    cell = str(cell)
    with _lock:
        got = _digests.get(cell)
    import roadsurf
    if got is not None and not roadsurf.NOW:
        return got
    bays = sorted((sid, rec.get("poly")) for sid, rec in entry(cell).items() if rec.get("v") == BAY)
    got = "" if not bays else hashlib.blake2s(json.dumps(bays).encode(), digest_size=6).hexdigest()
    with _lock:
        _digests[cell] = got
    return got


def _merge(cell, new):
    """Add verdicts to cell's store file (another process's kept; a verdict once made is never changed)."""
    import staging
    path = _path(cell)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        got = _read(cell)
        v = got.get("v") or {}
        for sid, rec in new.items():
            v.setdefault(sid, rec)
        tmp = staging.tmp_for(path)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"format": FORMAT, "v": v}, f)
        staging.replace(tmp, path)
    except OSError as e:
        log.debug("bus bays of %s not kept: %s", cell, e)
    import roadsurf
    if roadsurf.NOW:
        with _lock:
            _entries.pop(str(cell), None)
            _digests.pop(str(cell), None)


# ------------------------------------------------------------------------------------------------------- geometry

def _nearest_on(xy, p):
    a, b = xy[:-1], xy[1:]
    d = b - a
    L2 = np.maximum((d * d).sum(1), 1e-9)
    t = np.clip(((p - a) * d).sum(1) / L2, 0.0, 1.0)
    c = a + d * t[:, None]
    dist = dnp.hypot(*(p - c).T)
    j = int(np.argmin(dist))
    seg = dnp.hypot(*d.T)
    s = float(seg[:j].sum() + seg[j] * t[j])
    tan = d[j] / max(float(seg[j]), 1e-9)
    left = np.array([-tan[1], tan[0]])
    return float(dist[j]), s, tan, float(((p - c[j]) * left).sum())


def _at(xy, s):
    seg = dnp.hypot(*np.diff(xy, axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]
    s = min(max(s, 0.0), float(cum[-1]))
    j = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
    f = (s - cum[j]) / max(float(seg[j]), 1e-9)
    tan = (xy[j + 1] - xy[j]) / max(float(seg[j]), 1e-9)
    return xy[j] + (xy[j + 1] - xy[j]) * f, tan


def _resample(xy, step):
    """The polyline xy (k, 2) with a point at least every `step` m (its own vertices kept), repeats dropped."""
    xy = np.asarray(xy, np.float64)
    keep = np.r_[True, dnp.hypot(*np.diff(xy, axis=0).T) > 1e-6] if len(xy) > 1 else np.ones(len(xy), bool)
    xy = xy[keep]
    if len(xy) < 2:
        return xy
    out = [xy[0:1]]
    for a, b in zip(xy[:-1], xy[1:]):
        n = max(1, int(np.ceil(float(dnp.hypot(*(b - a))) / step)))
        t = (np.arange(1, n + 1) / n)[:, None]
        out.append(a + (b - a) * t)
    return np.concatenate(out)


def _inside(ring, pts):
    """Which pts (k, 2) lie inside the ring (m, 2): even-odd crossings."""
    ring = np.asarray(ring, np.float64)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    a, b = ring, np.roll(ring, -1, axis=0)
    px, py = pts[:, 0:1], pts[:, 1:2]
    cond = (a[:, 1][None] > py) != (b[:, 1][None] > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = (b[:, 0] - a[:, 0])[None] * (py - a[:, 1][None]) / (b[:, 1] - a[:, 1])[None] + a[:, 0][None]
    return (cond & (px < xc)).sum(1) % 2 == 1


def _crossed(poly, lines):
    """True when another road's centre line (lines [(xy, ...)]) has a point inside poly."""
    lo, hi = poly.min(0), poly.max(0)
    for row in lines:
        xy = row[0]
        if xy[:, 0].max() < lo[0] or xy[:, 0].min() > hi[0] or xy[:, 1].max() < lo[1] or xy[:, 1].min() > hi[1]:
            continue
        if _inside(poly, _resample(xy, 1.5)).any():
            return True
    return False


def _length(xy):
    return float(dnp.hypot(*np.diff(xy, axis=0).T).sum())


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def pocket(xy, hw, s0, side, travel, core, depth, taper_in, taper_out, step=1.0):
    """The bay's outline (m, 2) beside polyline xy (half width hw) on `side` (+1 left of xy, -1 right): its full depth
    over core (s0 + core[0] .. s0 + core[1], in the travel direction: travel +1 along xy, -1 against), its entry
    taper_in m before that and its exit taper_out m after, smoothstepped; None off the polyline's ends."""
    total = _length(xy)
    a, b = core
    lo_t, hi_t = a - taper_in, b + taper_out       # (travel coordinates round the stop)
    sa, sb = sorted((s0 + travel * lo_t, s0 + travel * hi_t))
    if sa < 0.0 or sb > total:
        return None
    inner, outer = [], []
    for s in np.arange(sa, sb + 1e-6, step):
        t = (s - s0) * travel
        k = _smooth((t - lo_t) / taper_in) if t < a else _smooth((hi_t - t) / taper_out) if t > b else 1.0
        p, tan = _at(xy, float(s))
        n = np.array([-tan[1], tan[0]]) * side
        inner.append(p + n * (hw - INSET_M))
        outer.append(p + n * (hw - INSET_M + (depth + INSET_M) * k))
    return np.array(inner + outer[::-1])


# ------------------------------------------------------------------------------------------------------- the photo

# the country of each national / regional source (their boxes overlap: Poland's reaches over Náchod); the US states'
# and Ontario's by prefix below
SOURCE_COUNTRY = {"swiss": "CH", "france": "FR", "pt_dgt2021": "PT", "pt_dgt2018": "PT", "spain": "ES",
                  "netherlands": "NL", "luxembourg": "LU", "austria": "AT", "it_bolzano": "IT", "it_pcn": "IT",
                  "poland": "PL", "czechia": "CZ", "estonia": "EE", "flanders": "BE", "de_bayern": "DE", "de_nrw": "DE",
                  "de_bw": "DE", "de_nds": "DE", "de_berlin": "DE", "de_hessen": "DE", "japan": "JP", "hongkong": "HK",
                  "au_nsw": "AU", "au_tas": "AU", "ontario": "CA"}


def sources_for(lat, lon):
    """[(name, url, kind)] of the regional orthophotos at a point (imagery_regional.REGIONAL) in the point's country,
    in the chain's order."""
    import countrybounds
    import imagery_regional
    c = str(countrybounds.bundled().at(lat, lon) or "").upper()
    out = []
    for name, (url, _attr, b, kind, _leaf) in imagery_regional.REGIONAL.items():
        if not (b and b[0] <= lat <= b[2] and b[1] <= lon <= b[3]):
            continue
        if not (kind == "xyz" or "{bbox}" in url or "{bbox4326}" in url):
            continue
        if c and SOURCE_COUNTRY.get(name, "US") != c:
            continue                # (no country known: every source over the point, the first with a picture wins)
        out.append((name, url, kind))
    if not c:                       # (the smallest box first: the most local source of the ones over the point)
        box = {n: v[2] for n, v in imagery_regional.REGIONAL.items()}
        out.sort(key=lambda s: (box[s[0]][2] - box[s[0]][0]) * (box[s[0]][3] - box[s[0]][1]))
    return out


def source_for(lat, lon):
    """The first of sources_for, or None."""
    got = sources_for(lat, lon)
    return got[0] if got else None


def _merc(lat, lon, z):
    n = 256.0 * 2 ** z
    lat = np.radians(np.asarray(lat, np.float64))
    x = (np.asarray(lon, np.float64) + 180.0) / 360.0 * n
    y = (1.0 - dnp.arcsinh(dnp.tan(lat)) / math.pi) / 2.0 * n
    return x, y


def _decode(body):
    import io
    from PIL import Image
    with Image.open(io.BytesIO(body)) as im:
        return np.asarray(im.convert("RGB"))


def fetch_patch(fetcher, src, lat0, lon0, lat1, lon1, z=ZOOM):
    """(rgb (H, W, 3) uint8, (px0, py0) its top left in z's Web Mercator pixels, z) of the box from source src
    (source_for's), or None. XYZ: its tiles; an export: one image of the box."""
    name, url, kind = src
    x0, y1 = _merc(lat0, lon0, z)
    x1, y0 = _merc(lat1, lon1, z)
    x0, y0, x1, y1 = float(min(x0, x1)), float(min(y0, y1)), float(max(x0, x1)), float(max(y0, y1))
    if kind == "xyz":
        tx0, tx1, ty0, ty1 = int(x0 // 256), int(x1 // 256), int(y0 // 256), int(y1 // 256)
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > MAX_TILES:
            return None
        img = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
        got = 0
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                u = url.replace("{z}", str(z)).replace("{x}", str(tx)).replace("{y}", str(ty)) \
                    .replace("{ty}", str(2 ** z - 1 - ty))
                try:
                    a = _decode(_fetch_retry(fetcher, u).body)
                except Exception as e:      # (a missing tile: that part unknown)
                    log.debug("bay photo %s: %s", u, e)
                    continue
                if a.shape[:2] != (256, 256):
                    continue
                img[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = a
                got += 1
        return (img, (tx0 * 256.0, ty0 * 256.0), z) if got else None
    size = int(min(1024, max(256, math.ceil(max(x1 - x0, y1 - y0)))))
    x1, y1 = x0 + size, y0 + size
    if "{bbox4326}" in url:
        n = 256.0 * 2 ** z
        la = lambda y: math.degrees(dmath.atan(dmath.sinh(math.pi * (1 - 2 * y / n))))   # noqa: E731
        lo = lambda x: x / n * 360.0 - 180.0                                            # noqa: E731
        u = url.replace("{bbox4326}", f"{la(y1)},{lo(x0)},{la(y0)},{lo(x1)}")
    else:
        m = 2 * math.pi * 6378137.0 / (256.0 * 2 ** z)
        o = math.pi * 6378137.0
        u = url.replace("{bbox}", f"{x0 * m - o},{o - y1 * m},{x1 * m - o},{o - y0 * m}")
    u = u.replace("{size}", str(size))
    try:
        a = _decode(_fetch_retry(fetcher, u).body)
    except Exception as e:
        log.debug("bay photo %s: %s", u, e)
        return None
    if a.shape[0] != a.shape[1]:
        return None
    if a.shape[0] != size:          # (a WMS answering in its own size: Web Mercator pixels of the box all the same)
        from PIL import Image
        a = np.asarray(Image.fromarray(a).resize((size, size)))
    return a, (x0, y0), z


def kinds(rgb):
    """PAVING / OTHER / UNKNOWN per pixel of rgb (k, 3) floats."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    sat = rgb.max(-1) - rgb.min(-1)
    veg = (2 * g - r - b) > EXG_VEG
    # (bare soil is brown or yellowish: green over blue; a red surface, g ~ b, is a cycle or bus lane's paint)
    soil = ((r - b) > SOIL_RB) & (sat > SOIL_SAT) & (g < r) & ((g - b) > SOIL_GB)
    out = np.full(r.shape, PAVING, np.uint8)
    out[veg | soil] = OTHER
    out[luma < DARK_L] = UNKNOWN        # (shade: a tree's over a bay is as dark green as the grass under it)
    return out


def _sample(patch, lat, lon):
    """Bilinear RGB (k, 3) floats of the patch at points, NaN off it or where it has no data (black)."""
    img, (px0, py0), z = patch
    x, y = _merc(lat, lon, z)
    x, y = x - px0 - 0.5, y - py0 - 0.5
    h, w = img.shape[:2]
    ok = (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
    xi, yi = np.clip(np.floor(x).astype(int), 0, w - 2), np.clip(np.floor(y).astype(int), 0, h - 2)
    fx, fy = (x - xi)[:, None], (y - yi)[:, None]
    a = img.astype(np.float64)
    v = (a[yi, xi] * (1 - fx) * (1 - fy) + a[yi, xi + 1] * fx * (1 - fy) + a[yi + 1, xi] * (1 - fx) * fy
         + a[yi + 1, xi + 1] * fx * fy)
    v[~ok] = np.nan
    v[np.nanmax(np.where(np.isnan(v), 0, v), axis=1) < 3] = np.nan      # (no data: black)
    return v


def reach(kind_row, u0_i):
    """Index along a row of pixel kinds (outward from the centre line) where the paving that holds index u0_i ends: the
    start of the first run of GAP_M of not-paving past it, or of UNKNOWN_GAP_M of unknown (shade, a car: a tree's
    shade over a bay is crossed, a shaded verge's is not), or len (capped)."""
    gap = int(round(GAP_M / STEP_U))
    ugap = int(round(UNKNOWN_GAP_M / STEP_U))
    run = urun = 0
    last_paved = u0_i
    for i in range(u0_i, len(kind_row)):
        k = kind_row[i]
        if k == PAVING:
            run = urun = 0
            last_paved = i
        elif k == OTHER:
            run += 1
            urun = 0
            if run >= gap:
                return last_paved + 1
        else:
            urun += 1
            if urun >= ugap:
                return last_paved + 1
    return len(kind_row) if kind_row[-1] == PAVING else last_paved + 1     # (shade to the end: as far as seen)


def judge(frame, xy, hw, s0, side, travel, patch, mouths=()):
    """The verdict of one candidate from its photo: {"v": BAY / NONE / UNSURE, "core": (a, b) travel metres round the
    stop, "depth": m, "taper": (in, out)}. xy: the road's centre line (frame metres), hw its half width, s0 the stop's
    station on it, side its side (+1 left), travel +1 / -1 (the bay's traffic along xy or against). mouths: travel
    metres where another road meets it on the stop's side (a widening there is that road's mouth: no bay over it)."""
    ss = np.arange(-REACH_M, REACH_M + 1e-6, STEP_S)
    us = np.arange(0.0, hw + OUT_M + 1e-6, STEP_U)
    pts = []
    for t in ss:
        p, tan = _at(xy, float(s0 + travel * t))
        n = np.array([-tan[1], tan[0]]) * side
        pts.append(p[None, :] + us[:, None] * n[None, :])
    pts = np.concatenate(pts)
    la, lo, _ = frame.enu_to_geodetic(pts[:, 0], pts[:, 1], np.zeros(len(pts)))
    rgb = _sample(patch, np.asarray(la), np.asarray(lo))
    if np.isnan(rgb[:, 0]).mean() > 0.2:
        return {"v": UNSURE, "why": "photo"}
    k = kinds(np.nan_to_num(rgb, nan=0.0)).reshape(len(ss), len(us))
    k[np.isnan(rgb[:, 0]).reshape(len(ss), len(us))] = UNKNOWN
    u0 = int(max(1.0, hw - 1.5) / STEP_U)
    e = np.array([us[min(reach(row, u0), len(us) - 1)] for row in k])
    capped = e >= us[-1] - 1e-6
    ends = (np.abs(ss) >= BASE_FROM_M) & ~capped
    if ends.sum() < 10:
        return {"v": UNSURE, "why": "ends"}
    base = float(np.median(e[ends]))
    w = e - base
    wide = (w >= BAY_MIN_W) & (w <= BAY_MAX_W + 2.0)
    wide |= capped & (np.abs(ss) < BASE_FROM_M)
    # runs of wide samples, gaps of up to 2 m closed
    runs = []
    for i in np.flatnonzero(wide):
        if runs and i - runs[-1][1] <= 1 + int(round(2.0 / STEP_S)):
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    best = None
    for i, j in runs:
        a, b = ss[i], ss[j]
        if b - a + STEP_S < BAY_MIN_RUN_M or min(abs(a), abs(b)) > BAY_NEAR_M and not (a <= 0 <= b):
            continue
        sel = slice(i, j + 1)
        if capped[sel].mean() > CAPPED_MAX:
            continue
        if any(a - MOUTH_M <= m <= b + MOUTH_M for m in mouths):
            continue
        d = float(np.median(w[sel][~capped[sel]])) if (~capped[sel]).any() else 0.0
        if not (BAY_MIN_W <= d <= BAY_MAX_W):
            continue
        if best is None or b - a > best[1] - best[0]:
            best = (float(a), float(b), d)
    if best is None:
        return {"v": NONE, "base": round(base, 2)}
    a, b, d = best
    # the tapers: from the full stretch out to where the widening falls under 0.5 m
    i0, i1 = int(round((a + REACH_M) / STEP_S)), int(round((b + REACH_M) / STEP_S))
    lo_i = i0
    while lo_i > 0 and w[lo_i - 1] > 0.5 and not capped[lo_i - 1]:
        lo_i -= 1
    hi_i = i1
    while hi_i + 1 < len(ss) and w[hi_i + 1] > 0.5 and not capped[hi_i + 1]:
        hi_i += 1
    t_in = float(np.clip(a - ss[lo_i], 10.0, 50.0))
    t_out = float(np.clip(ss[hi_i] - b, 10.0, 50.0))
    return {"v": BAY, "core": (round(a, 1), round(b, 1)), "depth": round(float(np.clip(d, *DEPTH_M)), 2),
            "taper": (round(t_in, 1), round(t_out, 1)), "base": round(base, 2), "w": round(d, 2)}


# ------------------------------------------------------------------------------------------------------- candidates

JOIN_M = 1.5
CHAIN_COS = 0.75            # (within ~40 degrees)


def _chain(lines, j, need):
    """Road j's centre line (lines [(fid, xy, spec)]) carried on through the roads that go straight on from its ends
    (an end within JOIN_M, turning under CHAIN_COS; the straightest), until `need` m past each end or none: Overture cuts
    a road at every junction, and a stop is often at one. Returns the line (k, 2)."""
    xy = np.asarray(lines[j][1], np.float64)
    used = {j}
    for front in (False, True):
        got = 0.0
        while got < need:
            end, prev = (xy[0], xy[1]) if front else (xy[-1], xy[-2])
            d0 = end - prev
            d0 = d0 / max(float(dnp.hypot(*d0)), 1e-9)
            best = None
            for k, row in enumerate(lines):
                q = row[1]
                if k in used:
                    continue
                for rev in (False, True):
                    qq = q[::-1] if rev else q
                    if float(dnp.hypot(*(qq[0] - end))) > JOIN_M:
                        continue
                    d1 = qq[1] - qq[0]
                    c = float((d0 * d1).sum()) / max(float(dnp.hypot(*d1)), 1e-9)
                    if c >= CHAIN_COS and (best is None or c > best[0]):
                        best = (c, k, qq)
            if best is None:
                break
            _c, k, qq = best
            used.add(k)
            got += _length(qq)
            xy = np.vstack([qq[::-1], xy[1:]]) if front else np.vstack([xy, qq[1:]])
    return xy


def _mouths(xy, hw, s0, side, travel, others):
    """Travel metres round the stop (s0 on xy) where another road (others: centre lines) meets xy's edge on `side`."""
    out = []
    for q in others:
        if len(q) < 2:
            continue
        best = None
        for pt in _resample(np.asarray(q, np.float64)[:, :2], 1.0):
            d, s, _t, off = _nearest_on(xy, pt)
            if (off > 0) == (side > 0) or abs(off) < 0.5:
                t = (s - s0) * travel
                if abs(t) <= REACH_M + MOUTH_M and d <= hw + 2.0 and (best is None or d < best[0]):
                    best = (d, t)
        if best is not None:
            out.append(round(float(best[1]), 1))
    return out


def is_stop(feats, i):
    """A bus stop where a bus halts beside the kerb: highway=bus_stop or a bus platform (public_transport=platform),
    with or without a shelter (shelters.is_shelter leaves shelter=no out: a stop without a roof has its bay all the
    same: Na Babí, Police nad Metují, the user's screenshot 2026-12-01); never a stop_position (a point on the lane)."""
    import shelters
    tags = shelters._tags(feats, i)
    if tags.get("public_transport", "") == "stop_position":
        return False
    if shelters._cls(feats, i) == "bus_stop" or tags.get("highway", "") == "bus_stop":
        return True
    return tags.get("public_transport", "") == "platform" and tags.get("bus", "") == "yes" and         tags.get("train", "") != "yes" and tags.get("tram", "") != "yes"


def _on_chain(q, xy):
    """Is road q part of the chain xy (its middle on it)?"""
    mid = q[len(q) // 2] if len(q) > 2 else (q[0] + q[-1]) / 2
    return _nearest_on(xy, np.asarray(mid, np.float64))[0] < 0.5


def candidates(md, frame, box, urban_fn=None, left_hand=False, why=None):
    """[{sid, xy (stop), fid, line (k, 2), hw, spec, s0, side, travel, beyond, junction}] of the stops inside box
    (frame metres) the rule lets have a bay (see the module's notes). junction: another road's centre line crosses the
    rule's pocket (the photo tells a mouth from a bay; the rule alone builds none there). why: a dict given gets each
    left-out stop's reason (stop id -> text)."""
    def no(sid, text):
        if why is not None:
            why[sid] = text
    import mapcells
    import mapgeom
    import roads
    import shelters
    x0, y0, x1, y1 = (float(v) for v in box)
    m = 2 * REACH_M + 20.0
    la, lo, _ = frame.enu_to_geodetic(np.array([x0 - m, x1 + m]), np.array([y0 - m, y1 + m]), np.zeros(2))
    keys = mapcells.cells_for_points(la, lo, max_cells=16)
    lines = []
    for k in keys:
        f = md.cell(k, layers=("roads",), kind="demand").layers.get("roads")
        if f is None or not len(f):
            continue
        specs = roads.road_specs(f, urban_fn, None, left_hand)
        # (the photo is read against the road's mapped width: a town street's drawn one takes assumed parking strips
        # (Na Babí: 10.8 m drawn, 6.2 m mapped, the bay in what is drawn as road); the bay is built from the drawn edge)
        bare = roads.road_specs(f, None, None, left_hand) if urban_fn is not None else specs
        for i, sp in enumerate(specs):
            if sp is None or f.kind[i] != mapgeom.LINE:
                continue
            for part in f.parts(i):
                if not part or len(part[0]) < 2:
                    continue
                e, n = mapgeom.enu_xy(f, frame, np.asarray(part[0], np.float64))
                xy = np.column_stack((e, n))
                if xy[:, 0].max() < x0 - m or xy[:, 0].min() > x1 + m or xy[:, 1].max() < y0 - m or \
                        xy[:, 1].min() > y1 + m:
                    continue
                lines.append((str(f.ids[i]), xy, sp, bare[i] if bare[i] is not None else sp))
    out, seen = [], set()
    for k in keys:
        f = md.cell(k, layers=("infrastructure",), kind="demand").layers.get("infrastructure")
        if f is None or not len(f):
            continue
        for i in range(len(f)):
            sid = str(f.ids[i])
            if sid in seen or int(f.kind[i]) != mapgeom.POINT or not is_stop(f, i):
                continue
            seen.add(sid)
            spot = shelters._spot(f, frame, i)
            if spot is None or not (x0 <= spot[0] < x1 and y0 <= spot[1] < y1):
                continue
            p = np.asarray(spot, np.float64)
            best = None
            for j, (fid, xy, _sp, sp) in enumerate(lines):
                if xy[:, 0].max() + 30 < p[0] or xy[:, 0].min() - 30 > p[0] or xy[:, 1].max() + 30 < p[1] or \
                        xy[:, 1].min() - 30 > p[1]:
                    continue
                _d, s, _t, off = _nearest_on(xy, p)
                beyond = abs(off) - sp.width / 2
                if best is None or abs(beyond) < abs(best[0]):
                    best = (beyond, j)
            if best is None:
                no(sid, "no road")
                continue
            beyond, j = best
            fid, own, drawn, sp = lines[j]
            if sp.kind != "paved" or sp.cls not in RULE_CLASSES or getattr(sp, "link", False):
                no(sid, f"road {sp.kind} {sp.cls} urban={sp.urban}")
                continue
            if not (EDGE_NEAR_M[0] <= beyond <= EDGE_NEAR_M[1]):
                no(sid, f"beyond {beyond:.1f}")
                continue
            xy = _chain(lines, j, REACH_M + TAPER_IN_M)
            _d, s0, t_chain, off = _nearest_on(xy, p)
            side = 1 if off > 0 else -1
            if s0 < REACH_M + 5 or _length(xy) - s0 < REACH_M + 5:
                no(sid, f"short {s0:.0f} / {_length(xy):.0f}")
                continue
            # traffic keeps right (left in left-hand traffic): the right side's travels along the line; a one-way's
            # its own (the chain may run against the road's drawn direction)
            travel = -side if not left_hand else side
            if sp.oneway:
                t_road = _nearest_on(own, p)[2]
                travel = (sp.dir or 1) * (1 if float((t_road * t_chain).sum()) > 0 else -1)
            hw = sp.width / 2
            hw_draw = max(hw, drawn.width / 2)
            probe = pocket(xy, hw, s0, side, travel, (-RULE_STOP_M, 2.0), RULE_DEPTH_M, TAPER_IN_M, TAPER_OUT_M)
            if probe is None:
                no(sid, "ends")
                continue
            others = [(q, 0, 0) for k2, (_f, q, _s, _b) in enumerate(lines) if k2 != j and not _on_chain(q, xy)]
            out.append({"sid": sid, "xy": (float(p[0]), float(p[1])), "fid": fid, "line": xy, "hw": hw, "spec": sp,
                        "hw_draw": hw_draw,
                        "s0": float(s0), "side": side, "travel": travel, "beyond": float(beyond),
                        "junction": bool(_crossed(probe, others)),
                        "mouths": _mouths(xy, hw, s0, side, travel, [o[0] for o in others])})
    return out


def _fetch_retry(fetcher, url, tries=6, wait=2.0):
    """fetcher.get for a background look: a request the host's budget turns away now (Deferred, RateLimited) waits and
    goes again, a few times."""
    import netfetch
    for k in range(tries):
        try:
            return fetcher.get(url, kind="background")
        except (netfetch.Deferred, netfetch.RateLimited) as e:
            if k == tries - 1:
                raise
            time.sleep(max(wait, float(getattr(e, "retry_after", 0) or 0)))


def verdict(frame, cand, fetcher):
    """The record of one candidate (candidates'): the photo's verdict where a regional photo covers it, else the rule's;
    None when the photo could not be had now (asked again later). Its "poly": the bay's outline [[lat, lon], ...]."""
    xy, hw, sp, s0, side, travel = (cand[k] for k in ("line", "hw", "spec", "s0", "side", "travel"))
    la, lo, _ = frame.enu_to_geodetic(np.array([cand["xy"][0]]), np.array([cand["xy"][1]]), np.zeros(1))
    lat, lon = float(la[0]), float(lo[0])
    srcs = sources_for(lat, lon)
    rec = {"t": time.time(), "fid": cand["fid"], "stop": [round(lat, 7), round(lon, 7)], "side": side}
    if not srcs:
        import countrybounds
        if not countrybounds.bundled().at(lat, lon):
            return None             # (the borders unread: no rule's guess, asked again later)
        if sp.cls not in RULE_ONLY_CLASSES or cand["junction"] or sp.urban:
            rec.update(v=NONE, why="rule")
            return rec
        got = {"v": BAY, "core": (-RULE_STOP_M, 2.0), "depth": RULE_DEPTH_M, "taper": (TAPER_IN_M, TAPER_OUT_M)}
        rec["src"] = "rule"
    else:
        r = REACH_M + 5.0
        at = [_at(xy, float(s0 + d)) for d in np.linspace(-r, r, 9)]
        pts = np.array([a[0] for a in at])
        n = np.array([[-a[1][1], a[1][0]] for a in at]) * side
        box = np.vstack([pts - n * 2.0, pts + n * (hw + OUT_M + 2.0)])
        bla, blo, _ = frame.enu_to_geodetic(box[:, 0], box[:, 1], np.zeros(len(box)))
        got = None
        for src in srcs:            # (the first with a picture there: a state's service answers its whole box blank)
            patch = fetch_patch(fetcher, src, float(np.min(bla)), float(np.min(blo)), float(np.max(bla)),
                                float(np.max(blo)))
            if patch is None:
                continue
            got = judge_marks(frame, xy, hw, s0, side, travel, patch)
            if got.get("v") == NONE and got.get("why") != "on lane":
                kerb = judge_kerb(frame, xy, hw, s0, side, travel, patch)       # (no box seen: a town's kerb)
                if kerb.get("v") == BAY:
                    got = kerb
                elif kerb.get("dark"):
                    got = {**got, "dark": True}
            rec["src"] = src[0]
            if got.get("why") != "photo":
                break
        if got is None or got.get("why") == "photo":
            return None
    rec.update({k: v for k, v in got.items() if k in ("v", "why", "core", "depth", "taper", "base", "w", "box", "line", "edge",
                                                          "light", "dark")})
    rec["travel"] = int(travel)
    if got["v"] == BAY:
        hd = float(cand.get("hw_draw", hw))
        rec["hw_draw"] = round(hd, 2)
        poly = pocket(xy, hd, s0, side, travel, tuple(got["core"]), got["depth"], *got["taper"])
        if poly is None:
            rec.update(v=NONE, why="ends")
            return rec
        pla, plo, _ = frame.enu_to_geodetic(poly[:, 0], poly[:, 1], np.zeros(len(poly)))
        rec["poly"] = [[round(float(a), 7), round(float(b), 7)] for a, b in zip(pla, plo)]
    return rec


_area_done = set()


def measure_area(md, fetcher, lat0, lon0, lat1, lon1, urban_fn=None, left_hand=False):
    """The verdicts of the stops in the cells under the box not judged yet (each cell once a process run). Returns
    the number of new verdicts."""
    if not ON or md is None or fetcher is None:
        return 0
    import geodesy
    import mapcells
    try:
        a = mapcells.cell_of(min(lat0, lat1), min(lon0, lon1))
        b = mapcells.cell_of(max(lat0, lat1), max(lon0, lon1))
    except ValueError:
        return 0
    made = 0
    for x in range(min(a.x, b.x), max(a.x, b.x) + 1):
        for y in range(min(a.y, b.y), max(a.y, b.y) + 1):
            key = mapcells.CellKey(a.z, x, y)
            with _lock:
                if str(key) in _area_done:
                    continue
                _area_done.add(str(key))
            try:
                lo0, la0, lo1, la1 = key.bounds()
                frame = geodesy.EnuFrame((la0 + la1) / 2, (lo0 + lo1) / 2, 0.0)
                e, n, _ = frame.geodetic_to_enu(np.array([la0, la1]), np.array([lo0, lo1]), np.zeros(2))
                box = (float(min(e)), float(min(n)), float(max(e)), float(max(n)))
                have = (_read(key).get("v") or {})
                new = {}
                missed = 0
                cands = {}
                for cand in candidates(md, frame, box, urban_fn, left_hand):
                    cands[cand["sid"]] = cand
                    if cand["sid"] in have:
                        continue
                    rec = verdict(frame, cand, fetcher)
                    if rec is None:
                        missed += 1         # (no photo now: asked again with the cell's next look)
                    else:
                        new[cand["sid"]] = rec
                pair_shaded(frame, cands, new, have)
                add_manual(frame, cands, new, have)
                if missed:
                    with _lock:
                        _area_done.discard(str(key))
                if new:
                    _merge(key, new)
                    made += len(new)
                    log.info("bus bays of %s: %d of %d stops looked at have one; used from the next start", key,
                             sum(r.get("v") == BAY for r in new.values()), len(new))
            except Exception as e:      # (a refinement for the next start: never the build's failure)
                log.info("bus bays of %s: %s: %s", key, type(e).__name__, e)
                with _lock:
                    _area_done.discard(str(key))
    return made


# ------------------------------------------------------------------------------------------------------- the pads

def _cells_over(lat0, lon0, lat1, lon1):
    import mapcells
    try:
        a = mapcells.cell_of(min(lat0, lat1), min(lon0, lon1))
        b = mapcells.cell_of(max(lat0, lat1), max(lon0, lon1))
    except ValueError:
        return []
    if (abs(b.x - a.x) + 1) * (abs(b.y - a.y) + 1) > 64:
        return []
    n = 1 << a.z
    return [mapcells.CellKey(a.z, x % n, y) for x in range(min(a.x, b.x) - 1, max(a.x, b.x) + 2)
            for y in range(min(a.y, b.y) - 1, max(a.y, b.y) + 2) if 0 <= y < n]


def bays_in(lat0, lon0, lat1, lon1):
    """[(stop id, record)] of the bays (this run's) whose cells are over the box or round it."""
    if not ON:
        return []
    out = []
    for c in _cells_over(lat0, lon0, lat1, lon1):
        for sid, rec in sorted(entry(c).items()):
            if rec.get("v") == BAY and rec.get("poly"):
                ll = np.asarray(rec["poly"], np.float64)
                if ll[:, 0].max() >= min(lat0, lat1) and ll[:, 0].min() <= max(lat0, lat1) and \
                        ll[:, 1].max() >= min(lon0, lon1) and ll[:, 1].min() <= max(lon0, lon1):
                    out.append((sid, rec))
    return out


def corner_pads(rows, frame):
    """roadcorners' pseudo-corners [{"fills": [outline (k, 3)], "drive_pad": 3, "fid", "centre"}] of this run's bays
    by rows [(fid, spec, pts (k, 3), lon)] (roadcorners._rows, in frame): a bay whose road is among the rows."""
    if not ON or not rows or frame is None:
        return []
    fids = {str(r[0]) for r in rows}
    xy = np.vstack([np.asarray(r[2], np.float64)[:, :2] for r in rows])
    (x0, y0), (x1, y1) = xy.min(axis=0) - 20.0, xy.max(axis=0) + 20.0
    la, lo, _ = frame.enu_to_geodetic(np.array([x0, x1]), np.array([y0, y1]), np.zeros(2))
    out = []
    for _sid, rec in bays_in(float(min(la)), float(min(lo)), float(max(la)), float(max(lo))):
        if str(rec.get("fid")) not in fids:
            continue
        ll = np.asarray(rec["poly"], np.float64)
        e, n, _ = frame.geodetic_to_enu(ll[:, 0], ll[:, 1], np.zeros(len(ll)))
        p = np.column_stack((np.asarray(e), np.asarray(n)))
        out.append({"fills": [np.c_[p, np.zeros(len(p))]], "drive_pad": 3, "fid": str(rec["fid"]),
                    "centre": p.mean(axis=0), "bay": True})
    return out


def grade(pads, plans):
    """[(fid, Plan)] holding the ground under each bay at its road's planned height: a Plan along the bay's middle,
    its heights the nearest planned point of its road's at each end (plans [(fid, Plan)] of the cell)."""
    import grading
    by = {}
    for fid, p in plans:
        by.setdefault(str(fid), []).append(p)
    out = []
    for pd in pads:
        if not pd.get("bay"):
            continue
        ps = by.get(pd["fid"])
        if not ps:
            continue
        poly = np.asarray(pd["fills"][0], np.float64)[:, :2]
        m = len(poly) // 2
        mid = (poly[:m] + poly[::-1][:m]) / 2.0
        if len(mid) < 2:
            continue
        mid = mid[::max(1, len(mid) // 24)]
        z = []
        for q in mid:
            best = None
            for p in ps:
                pxy = np.asarray(p.xy, np.float64)[:, :2]
                d = dnp.hypot(*(pxy - q).T)
                i = int(np.argmin(d))
                if best is None or d[i] < best[0]:
                    best = (float(d[i]), float(np.asarray(p.z)[i]))
            z.append(best[1])
        half = float(np.max(dnp.hypot(*(poly[:m] - poly[::-1][:m]).T))) / 2.0
        q = grading.Plan(mid, np.asarray(z, np.float64), half + 0.3, road_half=0.0)
        fid = "baypad:" + repr((pd["fid"], tuple(np.round(pd["centre"], 1).tolist())))
        q.rid = grading.road_id(fid)
        out.append((fid, q))
    return out

# ------------------------------------------------------------------------------------------------------- the markings
# A stop's own marking: a white box with a zigzag in it, ~3 m across and 9-25 m long (ČSN / TP 133 V 11a; Poland's
# P-17 and Ukraine's 1.17 are a yellow zigzag: either colour). Where the stop is a bay, the lane's edge line (a
# dashed V 2b) runs straight on between the lane and the box; where the bus halts on the lane, the box is on the
# lane and the edge line beyond it (or none). Seen at z19 (~0.2 m): plan 053, the strips of s1, b1, b5 (bays) and b3
# (on the lane).
MARK_SS, MARK_SU = 0.25, 0.1        # m along / across the rectified strip
MARK_REACH_M = 40.0                 # m along either side of the stop
MARK_OUT_M = 7.0                    # m past the road's mapped edge
BOX_W = (2.3, 3.8)                  # m across a box
BOX_L = (7.0, 26.0)                 # m along it
CROSS_FILL = 0.6                    # of a cross edge's run that is paint
EDGE_FILL = 0.45                    # of a long edge's length that is paint
INSIDE_FILL = (0.04, 0.45)          # of the inside that is paint (the zigzag)
LINE_FILL = 0.22                    # of the box's length the edge line between it and the lane is paint (dashed)
LINE_GAP_M = (0.1, 1.6)             # m from that line to the box's inner edge
LINE_ROWS_M = (2.0, 25.0)           # m before and after the box the line is looked for
# m a bay's box reaches past the road's edge at least: past its edge line; past the mapped edge (OpenStreetMap's line
# lies within ~1.5 m of the photo's: a box on the lane reaches the kerb, a bay's ~3 m past it)
BAY_BEYOND_M = {"line": 2.0, "mapped": 1.8}
MAPPED_SLACK_M = 1.2                # m inside the mapped edge a bay's box may start (the map's line off the photo's)
PAINT_RISE = 25.0                   # luma over the surface round it that is paint
PAINT_MIN_L = 140.0
PAINT_BRIGHT_L = 205.0              # ... or this bright whatever is round it (a box of paint lifts its own surroundings)
PAINT_BG_M = (2.0, 1.5)             # m along / across the surface round a pixel is averaged over


def _box_mean(a, hs, hu):
    """Mean of a (n_s, n_u) over a (2 hs + 1) x (2 hu + 1) window (edges clamped)."""
    p = np.pad(a, ((hs + 1, hs), (hu + 1, hu)), mode="edge")
    c = p.cumsum(0).cumsum(1)
    k = (2 * hs + 1) * (2 * hu + 1)
    return (c[2 * hs + 1:, 2 * hu + 1:] - c[:-2 * hs - 1, 2 * hu + 1:] - c[2 * hs + 1:, :-2 * hu - 1]
            + c[:-2 * hs - 1, :-2 * hu - 1]) / k


def paint(rgb, rise=PAINT_RISE):
    """Road paint per pixel of a rectified strip (n_s, n_u, 3) floats: white (bright, grey) or yellow, brighter than
    the surface round it (PAINT_BG_M: a bay's light concrete, the shade of a tree)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    sat = rgb.max(-1) - rgb.min(-1)
    bg = _box_mean(luma, int(PAINT_BG_M[0] / MARK_SS / 2), int(PAINT_BG_M[1] / MARK_SU / 2))
    white = ((luma > PAINT_MIN_L) & (luma > bg + rise) | (luma > PAINT_BRIGHT_L)) & (sat < 45)
    yellow = (r > 120) & (g > 100) & (b < g - 35) & (np.abs(r - g) < 60) & (luma > bg + 15)
    return white | yellow


def _runs(row, gap=3):
    """[(start, end)] of the True runs of a boolean row (end exclusive), gaps of up to `gap` pixels closed."""
    out = []
    for i in np.flatnonzero(row):
        if out and i - out[-1][1] <= gap:
            out[-1][1] = int(i) + 1
        else:
            out.append([int(i), int(i) + 1])
    return out


def find_box(m, ss, us):
    """The stop box in a paint mask m (n_s, n_u) over stations ss, offsets us: (s_a, s_b, u_in, u_out) or None."""
    su = us[1] - us[0]
    crosses = []            # (row, u0, u1) of runs across BOX_W wide
    for i in range(len(ss)):
        for a, b in _runs(m[i]):
            w = (b - a) * su
            if BOX_W[0] <= w <= BOX_W[1]:
                crosses.append((i, a, b))
    best = None
    for k, (i, a, b) in enumerate(crosses):
        for i2, a2, b2 in crosses[k + 1:]:
            L = (i2 - i) * (ss[1] - ss[0])
            if L < BOX_L[0]:
                continue
            if L > BOX_L[1]:
                break
            if abs(a2 - a) * su > 0.5 or abs(b2 - b) * su > 0.5:
                continue
            u0, u1 = min(a, a2), max(b, b2)
            rows = slice(i, i2 + 1)
            e_in = m[rows, max(u0 - 1, 0):u0 + 3].any(axis=1).mean()
            e_out = m[rows, max(u1 - 3, 0):u1 + 1].any(axis=1).mean()
            inner = m[i + 3:i2 - 2, u0 + 4:u1 - 4]
            fill = float(inner.mean()) if inner.size else 0.0
            # (one long edge may lie in a shelter's shade or under a parked car)
            if e_in + e_out < 2 * EDGE_FILL or min(e_in, e_out) < 0.15 or                     not (INSIDE_FILL[0] <= fill <= INSIDE_FILL[1]):
                continue
            score = (e_in + e_out) * L
            if best is None or score > best[0]:
                best = (score, float(ss[i]), float(ss[i2]), float(us[u0]), float(us[min(u1, len(us) - 1)]))
    return None if best is None else best[1:]


def judge_marks(frame, xy, hw, s0, side, travel, patch):
    """The verdict from the stop's marking: {"v": BAY / NONE / UNSURE, "core", "depth", "taper", "box"} (see above)."""
    ss = np.arange(-MARK_REACH_M, MARK_REACH_M + 1e-6, MARK_SS)
    us = np.arange(0.0, hw + MARK_OUT_M + 1e-6, MARK_SU)
    pts = []
    for t in ss:
        p, tan = _at(xy, float(s0 + travel * t))
        n = np.array([-tan[1], tan[0]]) * side
        pts.append(p[None, :] + us[:, None] * n[None, :])
    pts = np.concatenate(pts)
    la, lo, _ = frame.enu_to_geodetic(pts[:, 0], pts[:, 1], np.zeros(len(pts)))
    rgb = _sample(patch, np.asarray(la), np.asarray(lo))
    if np.isnan(rgb[:, 0]).mean() > 0.2:
        return {"v": UNSURE, "why": "photo"}
    rgb = np.nan_to_num(rgb).reshape(len(ss), len(us), 3)
    got = marks_verdict(paint(rgb), ss, us, hw)
    if got.get("v") == BAY:
        got["light"] = _floor_light(rgb, ss, us, hw, got["core"], got["depth"])
    return got


def marks_verdict(m, ss, us, hw=None):
    """judge_marks' verdict from the paint mask m (n_s, n_u) of the rectified strip over stations ss, offsets us; hw:
    the road's mapped half width (its edge where the photo shows no edge line: a town street's kerb)."""
    box = find_box(m, ss, us)
    if box is None:
        return {"v": NONE, "why": "no box"}
    a, b, u_in, u_out = box
    # the road's edge before and after the box: its edge line (over the box, a bay's dashed line all but touches its
    # inner edge), the longitudinal line nearest the box from the lane's side up to its far edge; none (a town street:
    # a kerb, no paint), the mapped edge
    near = m | np.roll(m, 1, axis=1) | np.roll(m, -1, axis=1)      # (a thin dash between two pixels)
    t = np.abs(ss[:, None] - np.array([[a, b]])).min(axis=1)
    rows = ((ss < a) | (ss > b)) & (t >= LINE_ROWS_M[0]) & (t <= LINE_ROWS_M[1])
    cols = np.flatnonzero((us >= u_in - LINE_GAP_M[1]) & (us <= u_out + 1.0))
    boxd = [round(a, 1), round(b, 1), round(u_in, 2), round(u_out, 2)]
    if rows.sum() < 20 or not len(cols):
        return {"v": UNSURE, "why": "line rows", "box": boxd}
    fill = near[rows][:, cols].mean(axis=0)
    ok = np.flatnonzero(fill >= LINE_FILL)
    if len(ok):
        u_e, edge = float(us[cols[ok[0]]]), "line"     # (the first from the lane's side)
    elif hw is not None:
        u_e, edge = float(hw), "mapped"
    else:
        return {"v": NONE, "why": "no edge line", "box": boxd}
    # a stop on the lane: the road's edge line runs on past its box's far side, before and after it
    far = np.flatnonzero((us >= u_out - 0.3) & (us <= u_out + 1.0))
    if len(far) and float(near[rows][:, far].mean(axis=0).max()) >= LINE_FILL:
        return {"v": NONE, "why": "on lane", "box": boxd, "edge": "far line"}
    # a bay's box lies beyond the road's edge (the lane | its edge | the box); a stop on the lane has its box inside it
    if u_out - u_e < BAY_BEYOND_M[edge] or u_in < u_e - (LINE_GAP_M[0] if edge == "line" else MAPPED_SLACK_M):
        return {"v": NONE, "why": "on lane", "box": boxd, "line": round(u_e, 2), "edge": edge}
    depth = float(np.clip(u_out + 0.3 - max(u_e, u_in - 0.3), *DEPTH_M))
    return {"v": BAY, "core": (round(a, 1), round(b, 1)), "depth": round(depth, 2),
            "taper": (TAPER_IN_M, TAPER_OUT_M), "box": boxd, "edge": edge,
            "line": round(u_e, 2), "w": round(u_out - u_e, 2)}


# ------------------------------------------------------------------------------------------------------- the kerb
# A town street's bay has no edge line, and its box is all but invisible on light concrete (Na Babí, Police nad Metují:
# 5-10 luma over the bay's surface at z20). Its kerb is seen instead: the strongest change of colour across the strip near
# the road's edge (asphalt to the kerb, the kerb to the pavement), smoothed along, steps out 2.2-5 m beside the stop for
# KERB_RUN_M or more. On the 19 stops of plan 053 with photos: the two bays with a kerb 15 and 21 m, no other over 7 m.
KERB_SS, KERB_SU = 0.25, 0.1
KERB_SMOOTH_M = 2.0
KERB_W = (2.2, 5.0)
KERB_RUN_M = 12.0
KERB_NEAR = (-25.0, 15.0)           # m round the stop (travel) the step may lie in
KERB_BASE_FROM_M = 25.0
# The step is taken for a bay (on the 14 bays and 25 other stops of plan 053 with photos, none of these 25 kept): its
# floor the colour of the lane (a pavement's concrete or a tree's shade beside dark asphalt is not), and the step
# KERB_LONG_M long or the stop's zigzag (V 11a, faint: the paint over its surface by FAINT_RISE) on it.
KERB_LANE_RGB = 75.0                # the most the bay's floor (median rgb) is off the lane's
KERB_LONG_M = 20.0
FAINT_RISE = 10.0
ZZ_W = (2.0, 3.6)                   # m the zigzag's width; ...
ZZ_P = (2.5, 3.5)                   # ... one diagonal's length along it (the marking's 3 m, give or take)
ZZ_N = (4, 5, 6)                    # diagonals
ZZ_SCORE = 0.35                     # on each diagonal: the share of its rows with paint on it less on its mirror image
ZZ_ON_STEP_M = 4.0                  # m of the zigzag beside the step
ZZ_INSIDE_M = 1.5                   # m the zigzag may reach inside the road's mapped edge
# A zigzag alone is a bay (a town's bay of light concrete: its kerb barely shows, its box and zigzag faintly, Na Babí):
# found on the faintest paint (ZZ_ALONE_RISE over its surface), near the stop, its inner edge just past the road's edge.
# On the 47 stops with photos: 7 bays, none on the lane or beside the road taken.
ZZ_ALONE_RISE = 4.0
ZZ_ALONE_W = (1.6, 3.6)
ZZ_ALONE_SCORE = 0.4
ZZ_ALONE_NEAR = (-18.0, 12.0)       # m round the stop (travel)
ZZ_ALONE_EDGE = (-0.5, 2.5)         # m its inner edge from the road's mapped edge
ZZ_TAPER_M = (14.0, 8.0)            # m its entry and exit tapers (Na Babi's measured on the photo: the kerb's diagonal 14 m,
                                    # the grass wedge's 8 m)


SHADE_LUMA = 95.0                   # the bay's strip darker than this (median luma beside the road): the photo shows nothing there
PAIR_ON = os.environ.get("BNE_BAY_PAIR", "off").strip().lower() in ("on", "1", "yes", "true")   # (a guess: off)
PAIR_M = 120.0                      # m between a shaded stop and its pair on the other side of the road


def _in_shade(rgb, us, hw):
    """Is the strip beside the road, hw .. hw + 4 m over the stop's 24 m, in shade (the photo cannot tell a bay there)?"""
    n = len(rgb) // 2
    rows = slice(max(n - 48, 0), n + 48)
    cols = (us > hw + 0.3) & (us < hw + 4.0)
    if not cols.any():
        return False
    luma = _luma(rgb[rows][:, cols].reshape(-1, 3))
    return float(np.median(luma)) < SHADE_LUMA


def _luma(rgb):
    """Luma (k,) of rgb (k, 3), summed term by term (no BLAS: the same bits on every machine)."""
    return 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]


FLOOR_LIGHT_M = 40.0                # the floor this much lighter than the lane (luma): concrete, not asphalt


def _floor_light(rgb, ss, us, hw, core, depth):
    """How much lighter (luma) the bay's floor is than the lane in a rectified strip: the median of the pixels between the
    road's edge and its depth in the core's rows, less the lane's. 0.0 where there are none."""
    rows = (ss >= core[0]) & (ss <= core[1])
    cols = (us > hw + 0.4) & (us < hw + depth - 0.2)
    lane = (us > 0.5) & (us < hw - 0.5)
    if not rows.any() or not cols.any() or not lane.any():
        return 0.0
    a = float(np.median(_luma(rgb[rows][:, cols].reshape(-1, 3))))
    b = float(np.median(_luma(rgb[:, lane].reshape(-1, 3))))
    return round(a - b, 1)


def judge_kerb(frame, xy, hw, s0, side, travel, patch):
    """The verdict from the kerb's step (see above): {"v": BAY / NONE / UNSURE, "core", "depth", "taper"}."""
    ss = np.arange(-MARK_REACH_M, MARK_REACH_M + 1e-6, KERB_SS)
    us = np.arange(0.0, hw + MARK_OUT_M + 1e-6, KERB_SU)
    pts = []
    for t in ss:
        p, tan = _at(xy, float(s0 + travel * t))
        n = np.array([-tan[1], tan[0]]) * side
        pts.append(p[None, :] + us[:, None] * n[None, :])
    pts = np.concatenate(pts)
    la, lo, _ = frame.enu_to_geodetic(pts[:, 0], pts[:, 1], np.zeros(len(pts)))
    rgb = _sample(patch, np.asarray(la), np.asarray(lo))
    if np.isnan(rgb[:, 0]).mean() > 0.2:
        return {"v": UNSURE, "why": "photo"}
    rgb = np.nan_to_num(rgb).reshape(len(ss), len(us), 3)
    got = kerb_verdict(rgb, ss, us, hw)
    if got.get("v") == BAY:
        got["light"] = _floor_light(rgb, ss, us, hw, got["core"], got["depth"])
    elif got.get("v") == NONE and _in_shade(rgb, us, hw):
        got["dark"] = True
    return got


def kerb_verdict(rgb, ss, us, hw):
    """judge_kerb's verdict from the rectified strip rgb (n_s, n_u, 3) over stations ss, offsets us: the kerb's step,
    else the stop's zigzag alone (ZZ_ALONE_*)."""
    got = _kerb_step(rgb, ss, us, hw)
    if got["v"] == BAY:
        return got
    m = paint(rgb, ZZ_ALONE_RISE)
    z = find_zigzag(m, ss, us, near=ZZ_ALONE_NEAR, widths=ZZ_ALONE_W)
    if z is None or z[0] < ZZ_ALONE_SCORE or not (hw + ZZ_ALONE_EDGE[0] <= z[3] <= hw + ZZ_ALONE_EDGE[1]):
        return got
    z = (z[0],) + place_box(z[1], z[2]) + z[3:]
    depth = float(np.clip(z[4] + 0.3 - hw, *DEPTH_M))
    return {"v": BAY, "core": (round(z[1], 1), round(z[2], 1)), "depth": round(depth, 2),
            "taper": ZZ_TAPER_M, "box": [round(z[1], 1), round(z[2], 1), round(z[3], 2), round(z[4], 2)],
            "w": round(z[4] - hw, 2), "edge": "zigzag"}


BOX_SLIDE_M = 3.0                   # m the zigzag's window may differ from BOX_LEN_M and be taken as it is


def place_box(a, b):
    """The stop box (s_a, s_b) from the zigzag template's window (a, b): the template slides along the diagonals and may sit
    metres off (Na Babi: window -2..8, the box -10..2), while the boxes of the 12 stops measured all lie from 11-13 m before
    the stop to 0-2 m after it (its pole at the box's front end): BOX_LEN_M, unless the window is within BOX_SLIDE_M of it."""
    if abs(a - BOX_LEN_M[0]) <= BOX_SLIDE_M and abs(b - BOX_LEN_M[1]) <= BOX_SLIDE_M:
        return a, b
    return BOX_LEN_M


def _kerb_step(rgb, ss, us, hw):
    k = max(1, int(round(KERB_SMOOTH_M / 2 / KERB_SS)))
    cs = np.cumsum(np.pad(rgb, ((k + 1, k), (0, 0), (0, 0)), mode="edge"), axis=0)
    sm = (cs[2 * k + 1:] - cs[:-2 * k - 1]) / (2 * k + 1)
    g = np.abs(np.diff(sm, axis=1)).sum(-1)
    lo_u = int(max(0.5, hw - 2.0) / KERB_SU)
    hi_u = min(int((hw + 6.0) / KERB_SU), g.shape[1])
    if hi_u - lo_u < 10:
        return {"v": UNSURE, "why": "strip"}
    e = us[lo_u + np.argmax(g[:, lo_u:hi_u], axis=1)]
    ends = np.abs(ss) >= KERB_BASE_FROM_M
    base = float(np.median(e[ends]))
    w = e - base
    wide = (w > KERB_W[0]) & (w < KERB_W[1]) & (ss > KERB_NEAR[0]) & (ss < KERB_NEAR[1])
    runs = []
    gap = int(round(1.0 / KERB_SS))
    for i in np.flatnonzero(wide):
        if runs and i - runs[-1][1] <= gap:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    if not runs:
        return {"v": NONE, "why": "no kerb step", "base": round(base, 2)}
    i, j = max(runs, key=lambda r: r[1] - r[0])
    a, b = float(ss[i]), float(ss[j])
    if b - a + KERB_SS < KERB_RUN_M:
        return {"v": NONE, "why": "short kerb step", "base": round(base, 2), "core": (round(a, 1), round(b, 1))}
    d = float(np.median(w[i:j + 1][wide[i:j + 1]]))
    lane = rgb[:, (us > 0.5) & (us < hw - 0.5)].reshape(-1, 3)
    u0 = min(base, hw)          # (the base may be a pavement's far edge: the floor beyond the road's)
    floor = rgb[i:j + 1][:, (us > u0 + 0.3) & (us < u0 + d - 0.3)].reshape(-1, 3)
    if len(lane) and len(floor):
        dc = np.median(floor, 0) - np.median(lane, 0)
        off = float(np.sqrt((dc * dc).sum()))
        if off > KERB_LANE_RGB:
            return {"v": NONE, "why": "kerb step not road", "base": round(base, 2), "core": (round(a, 1), round(b, 1))}
    if b - a + KERB_SS < KERB_LONG_M:
        z = find_zigzag(paint(rgb, FAINT_RISE), ss, us)
        if z is None or z[0] < ZZ_SCORE or min(z[2], b) - max(z[1], a) < ZZ_ON_STEP_M or z[3] < hw - ZZ_INSIDE_M:
            return {"v": NONE, "why": "short kerb step", "base": round(base, 2), "core": (round(a, 1), round(b, 1))}
    return {"v": BAY, "core": (round(a, 1), round(b, 1)), "depth": round(float(np.clip(d, *DEPTH_M)), 2),
            "taper": (TAPER_IN_M, TAPER_OUT_M), "base": round(base, 2), "w": round(d, 2), "edge": "kerb"}


def find_zigzag(m, ss, us, near=(-35.0, 25.0), widths=None):
    """The best zigzag (V 11a) in a paint mask m (n_s, n_u) over stations ss, offsets us, its stations within `near`:
    (score, s_a, s_b, u_in, u_out) or None. A triangle wave across the strip, ZZ_W wide, its diagonals ZZ_P long, is laid
    on it; its score: on the worst of ZZ_N consecutive diagonals, the share of rows with paint on the wave less that on
    its mirror image (a pale surface, a line along the road score both alike)."""
    sd, su = float(ss[1] - ss[0]), float(us[1] - us[0])
    rows = np.flatnonzero((ss >= near[0]) & (ss <= near[1]))
    nm = m[rows]
    lit = nm.copy()
    lit[:, 1:] |= nm[:, :-1]
    lit[:, :-1] |= nm[:, 1:]
    n, nu = lit.shape
    pad = np.zeros((n, nu + int(max(ZZ_W[1], ZZ_ALONE_W[1]) / su) + 4), bool)
    pad[:, :nu] = lit
    s = ss[rows]
    at = np.arange(n)[:, None]
    best = None
    widths = ZZ_W if widths is None else widths
    for W in np.arange(widths[0], widths[1] + 1e-6, 0.2):
        wj = int(round(W / su))
        u0s = np.arange(0, nu - wj - 1)
        if not len(u0s):
            continue
        for P in np.arange(ZZ_P[0], ZZ_P[1] + 1e-6, 0.25):
            pr = int(round(P / sd))
            for p0 in range(pr):
                x = (np.arange(n) - p0) / pr
                off = np.round(np.abs((x % 2.0) - 1.0) * wj).astype(int)
                d = pad[at, u0s[None, :] + off[:, None]].astype(np.int32) - pad[at, u0s[None, :] + (wj - off)[:, None]]
                c = np.vstack([np.zeros((1, len(u0s)), np.int32), np.cumsum(d, 0, dtype=np.int32)])
                vs = np.arange(p0, n + 1, pr)
                D = (c[vs[1:]] - c[vs[:-1]]) / pr
                for k in ZZ_N:
                    for a in range(len(D) - k + 1):
                        sc = D[a:a + k].min(0)
                        j = int(np.argmax(sc))
                        if best is None or sc[j] > best[0]:
                            best = (float(sc[j]), float(s[vs[a]]), float(s[min(vs[a + k], n - 1)]), float(us[u0s[j]]),
                                    float(us[u0s[j]]) + float(W))
    return best


# ------------------------------------------------------------------------------------------------------- the pavement
BEND_NEAR_M = 1.6           # m from a bay's inner edge a sidewalk's kerb line is taken for the one it bends


def frame_bays(frame, box, margin=60.0):
    """[(inner (k, 2), outer (k, 2))] in frame of this run's bays near box (frame metres): a bay's inner edge (along
    the road, INSET_M inside its edge) and its outer edge, point for point."""
    if not ON or frame is None:
        return []
    x0, y0, x1, y1 = (float(v) for v in box)
    la, lo, _ = frame.enu_to_geodetic(np.array([x0 - margin, x1 + margin]), np.array([y0 - margin, y1 + margin]),
                                      np.zeros(2))
    out = []
    for _sid, rec in bays_in(float(min(la)), float(min(lo)), float(max(la)), float(max(lo))):
        ll = np.asarray(rec["poly"], np.float64)
        e, n, _ = frame.geodetic_to_enu(ll[:, 0], ll[:, 1], np.zeros(len(ll)))
        p = np.column_stack((np.asarray(e), np.asarray(n)))
        m = len(p) // 2
        out.append((p[:m], p[m:][::-1]))
    return out


HATCH_PITCH_M = 2.1                 # m between a hatched bay's stripes (Na Babi's)
HATCH_RUN = 1.2                     # m along per m across of a stripe
BOX_LINE_W = 0.2                    # m the stop box's lines (V 11a: 12 cm; 20 for them to read from a car's height)
BOX_STEP_M = 3.0                    # m along: one diagonal of the stop box's zigzag (V 11a)
BOX_LEN_M = (-11.0, 1.0)            # m round the stop (travel): the box where the photo gave none


MANUAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baycheck_manual.json")
_manual_cache = []


def manual():
    """The hand-made bays (baycheck_manual.json "bays"): places the photo cannot read (a cobbled, hatched bay)."""
    if not _manual_cache:
        try:
            with open(MANUAL_PATH, encoding="utf-8") as f:
                _manual_cache.append(list(json.load(f).get("bays") or []))
        except (OSError, ValueError):
            _manual_cache.append([])
    return _manual_cache[0]


def add_manual(frame, cands, new, have):
    """The hand-made bays of the stops among cands, as records "manual:<id>" in `new` (src "manual")."""
    for m in manual():
        c = cands.get(str(m.get("stop")))
        key = "manual:" + str(m.get("id"))
        if c is None or key in have or key in new:
            continue
        hd = float(c.get("hw_draw", c["hw"]))
        poly = pocket(c["line"], hd, c["s0"], c["side"], c["travel"], tuple(m["core"]), float(m["depth"]), *m["taper"])
        if poly is None:
            continue
        la, lo, _ = frame.enu_to_geodetic(np.array([c["xy"][0]]), np.array([c["xy"][1]]), np.zeros(1))
        pla, plo, _ = frame.enu_to_geodetic(poly[:, 0], poly[:, 1], np.zeros(len(poly)))
        new[key] = {"t": time.time(), "fid": c["fid"], "stop": [round(float(la[0]), 7), round(float(lo[0]), 7)],
                    "side": c["side"], "v": BAY, "src": "manual", "edge": "manual", "core": list(m["core"]),
                    "depth": float(m["depth"]), "taper": list(m["taper"]), "travel": int(c["travel"]),
                    "hw_draw": round(hd, 2), "surface": m.get("surface"), "marks": m.get("marks", "box"),
                    "poly": [[round(float(a), 7), round(float(b), 7)] for a, b in zip(pla, plo)]}


def pair_shaded(frame, cands, new, have):
    """The stops the photo could not read (their strip in shade: rec "dark") take the bay of the stop on the other side of
    the same road within PAIR_M, if that one has one: the pair of stops of a town street are made alike (Na Babi: one
    bay's box, the other's in shade). A guess: its record says src "pair". Changes `new` in place."""
    if not PAIR_ON:
        return
    parts = {**{k: v for k, v in have.items()}, **new}
    for sid, rec in list(new.items()):
        c = cands.get(sid)
        if rec.get("v") != NONE or not rec.get("dark") or c is None:
            continue
        best = None
        for oid, o in parts.items():
            oc = cands.get(oid)
            if oid == sid or oc is None or o.get("v") != BAY or oc["side"] == c["side"] or o.get("src") == "pair":
                continue
            if oc["fid"] != c["fid"] and not _on_chain(oc["line"], c["line"]):
                continue
            d = float(dnp.hypot(*(np.asarray(oc["xy"]) - np.asarray(c["xy"]))))
            if d <= PAIR_M and (best is None or d < best[0]):
                best = (d, o)
        if best is None:
            continue
        o = best[1]
        hd = float(c.get("hw_draw", c["hw"]))
        poly = pocket(c["line"], hd, c["s0"], c["side"], c["travel"], tuple(o["core"]), o["depth"], *o["taper"])
        if poly is None:
            continue
        pla, plo, _ = frame.enu_to_geodetic(poly[:, 0], poly[:, 1], np.zeros(len(poly)))
        rec.update({"v": BAY, "why": "pair", "src": "pair", "core": list(o["core"]), "depth": o["depth"],
                    "taper": list(o["taper"]), "box": o.get("box"), "edge": "pair", "light": o.get("light", 0.0),
                    "hw_draw": round(hd, 2), "travel": int(c["travel"]),
                    "poly": [[round(float(a), 7), round(float(b), 7)] for a, b in zip(pla, plo)]})


def bay_items(frame, box, margin=0.0):
    """[{"inner", "outer" (k, 2) in frame, "rec", "marks": [polyline (k, 2)]}] of this run's bays near box (frame metres)."""
    if not ON or frame is None:
        return []
    x0, y0, x1, y1 = (float(v) for v in box)
    la, lo, _ = frame.enu_to_geodetic(np.array([x0 - margin, x1 + margin]), np.array([y0 - margin, y1 + margin]),
                                      np.zeros(2))
    out = []
    for _sid, rec in bays_in(float(min(la)), float(min(lo)), float(max(la)), float(max(lo))):
        ll = np.asarray(rec["poly"], np.float64)
        e, n, _ = frame.geodetic_to_enu(ll[:, 0], ll[:, 1], np.zeros(len(ll)))
        p = np.column_stack((np.asarray(e), np.asarray(n)))
        m = len(p) // 2
        inner, outer = p[:m], p[m:][::-1]
        out.append({"inner": inner, "outer": outer, "rec": rec, "marks": bay_marks(inner, outer, rec)})
    return out


def bay_marks(inner, outer, rec):
    """The stop box's lines [(k, 2) polylines] inside a bay's outline (inner / outer, point for point every STEP m from
    the entry taper's start): the box's outer side, its two ends and its zigzag (V 11a; its inner side is the road's edge
    line). The box is the one the photo gave (rec["box"]) else BOX_LEN_M round the stop; [] for a record without its
    travel or core (an older one). Pure."""
    core, taper, travel = rec.get("core"), rec.get("taper"), rec.get("travel")
    if not core or not taper or travel not in (1, -1) or len(inner) < 4 or rec.get("marks") == "none":
        return []
    lo_t, hi_t = core[0] - taper[0], core[1] + taper[1]
    n = len(inner)

    def idx(t):             # the point of the outline at travel coordinate t
        i = (t - lo_t) if travel > 0 else (hi_t - t)
        return min(max(i, 0.0), n - 1.0)

    def at(t, u):           # the point t along, u m from the inner edge (u capped by the depth there)
        i = idx(t)
        i0 = int(np.floor(i))
        i1 = min(i0 + 1, n - 1)
        f = i - i0
        a = inner[i0] * (1 - f) + inner[i1] * f
        b = outer[i0] * (1 - f) + outer[i1] * f
        d = float(dnp.hypot(*(b - a)))
        return a + (b - a) * (min(u, d) / max(d, 1e-9))
    if rec.get("marks") == "hatch":         # (parallel diagonals across the bay, HATCH_PITCH_M apart)
        depth = float(rec.get("depth") or 2.8)
        u0, u1 = 0.35, max(depth + INSET_M - 0.2, 1.5)
        run = (u1 - u0) * HATCH_RUN
        return [np.array([at(t, u1), at(t + run, u0)])
                for t in np.arange(core[0], core[1] - run + 1e-6, HATCH_PITCH_M)]
    box = rec.get("box")
    a, b = (float(box[0]), float(box[1])) if box and 6.0 <= float(box[1]) - float(box[0]) <= 26.0 else BOX_LEN_M
    a, b = max(a, core[0]), min(b, core[1])
    if b - a < 6.0:
        return []
    depth = float(rec.get("depth") or 2.8)
    u0, u1 = 0.35, max(depth + INSET_M - 0.2, 1.5)
    ts = np.arange(a, b + 1e-6, 1.0)
    out = [np.array([at(t, u1) for t in ts]),
           np.array([at(a, u) for u in (u0, u1)]), np.array([at(b, u) for u in (u0, u1)])]
    k = max(2, int(round((b - a) / BOX_STEP_M)))
    pts = [at(a + (b - a) * j / k, u0 if j % 2 == 0 else u1) for j in range(k + 1)]
    out.append(np.array(pts))
    return out


def bend_runs(runs, bays):
    """The sidewalk runs (roads.build_tile's runs_near: {"pts": the kerb line, ...}) with their kerb lines carried out
    round the bays (frame_bays'): a point within BEND_NEAR_M of a bay's inner edge moves out by the bay's depth there
    (its tapers too), so the kerb, the sidewalk and its furniture go round the bay and the bay's asphalt pad lies
    between it and the road (Na Babí, Police nad Metují: the user's screenshot, 2026-12-01). Pure; the runs not
    touched are the same dicts."""
    if not bays or not runs:
        return runs
    out = []
    for rn in runs:
        if rn.get("median") or rn.get("mapped"):
            out.append(rn)
            continue
        pts = np.asarray(rn["pts"], np.float64)
        near = BEND_NEAR_M + 0.5 * float(rn.get("w") or 0.0)     # (a run's pts: its walk's middle line)
        moved = None
        for inner, outer in bays:
            lo_, hi_ = inner.min(axis=0) - near, inner.max(axis=0) + near
            if pts[:, 0].max() < lo_[0] or pts[:, 0].min() > hi_[0] or pts[:, 1].max() < lo_[1] or \
                    pts[:, 1].min() > hi_[1]:
                continue
            if moved is None:
                pts = _densify_near(pts, inner, 1.0)
                moved = pts.copy()
            push = outer - inner
            depth = dnp.hypot(*push.T)
            full = float(depth.max())
            if full < 0.5:
                continue
            for k in range(len(pts)):
                d = dnp.hypot(*(inner - pts[k, :2]).T)
                i = int(np.argmin(d))
                if d[i] > near or i == 0 or i == len(inner) - 1:
                    continue
                # (the pad starts INSET_M inside the road's edge: the kerb moves by the pad's depth less that)
                f = max(0.0, (depth[i] - INSET_M) / max(depth[i], 1e-9))
                moved[k, :2] = pts[k, :2] + push[i] * f
        out.append(rn if moved is None else {**rn, "pts": moved})
    return out


def _densify_near(pts, inner, step):
    """pts (k, 2+) with points added every `step` m on its segments that pass near the polyline inner."""
    lo_, hi_ = inner.min(axis=0) - 5.0, inner.max(axis=0) + 5.0
    rows = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        L = float(dnp.hypot(*(b[:2] - a[:2])))
        mid = (a[:2] + b[:2]) / 2
        if L > step and lo_[0] - L <= mid[0] <= hi_[0] + L and lo_[1] - L <= mid[1] <= hi_[1] + L:
            n = int(np.ceil(L / step))
            for t in np.arange(1, n) / n:
                rows.append(a + (b - a) * t)
        rows.append(b)
    return np.asarray(rows, np.float64)
