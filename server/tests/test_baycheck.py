"""Bus bays from the stop's marking in the detailed photo (baycheck.py, plan 053 step B)."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

import baycheck as bc


def strip(box=None, line=None, line_every=None):
    """A rectified paint mask: stations -40..40 (0.25 m), offsets 0..12 (0.1 m); box (s_a, s_b, u_in, u_out) a stop box
    with a zigzag; line: u of a dashed edge line (1.5 m dashes, 1.5 m gaps) all along."""
    ss = np.arange(-bc.MARK_REACH_M, bc.MARK_REACH_M + 1e-6, bc.MARK_SS)
    us = np.arange(0.0, 12.0 + 1e-6, bc.MARK_SU)
    m = np.zeros((len(ss), len(us)), bool)
    if line is not None:
        j = int(round(line / bc.MARK_SU))
        on = (np.floor((ss + 100.0) / 1.5) % 2) == 0 if line_every is None else line_every(ss)
        m[on, j:j + 2] = True
    if box is not None:
        a, b, u0, u1 = box
        i0, i1 = int(round((a + 40) / bc.MARK_SS)), int(round((b + 40) / bc.MARK_SS))
        j0, j1 = int(round(u0 / bc.MARK_SU)), int(round(u1 / bc.MARK_SU))
        m[i0:i0 + 2, j0:j1 + 1] = True
        m[i1 - 1:i1 + 1, j0:j1 + 1] = True
        m[i0:i1 + 1, j0:j0 + 2] = True
        m[i0:i1 + 1, j1 - 1:j1 + 1] = True
        for i in range(i0, i1 + 1):         # the zigzag: two diagonals across, back and forth
            t = (i - i0) / max(i1 - i0, 1) * 4.0
            f = t % 2.0
            f = f if f <= 1.0 else 2.0 - f
            j = int(round(j0 + f * (j1 - j0)))
            m[i, max(j0, j - 1):min(j1, j + 1) + 1] = True
    return m, ss, us


class MarksTest(unittest.TestCase):
    def test_a_box_beyond_the_edge_line_is_a_bay(self):
        m, ss, us = strip(box=(-14.0, 2.0, 5.1, 8.0), line=4.6)
        got = bc.marks_verdict(m, ss, us)
        self.assertEqual(got["v"], bc.BAY, got)
        self.assertAlmostEqual(got["core"][0], -14.0, delta=0.3)
        self.assertAlmostEqual(got["core"][1], 2.0, delta=0.3)
        self.assertTrue(bc.DEPTH_M[0] <= got["depth"] <= bc.DEPTH_M[1])

    def test_a_box_on_the_lane_is_none(self):
        m, ss, us = strip(box=(-14.0, 2.0, 3.0, 6.0), line=6.6)
        got = bc.marks_verdict(m, ss, us)
        self.assertEqual(got["v"], bc.NONE, got)
        self.assertEqual(got["why"], "on lane")

    def test_no_box_no_bay(self):
        m, ss, us = strip(line=4.6)
        self.assertEqual(bc.marks_verdict(m, ss, us)["v"], bc.NONE)

    def test_a_box_without_an_edge_line_is_none(self):
        m, ss, us = strip(box=(-14.0, 2.0, 5.1, 8.0))
        self.assertEqual(bc.marks_verdict(m, ss, us)["v"], bc.NONE)

    def test_paint_is_brighter_than_its_surroundings(self):
        rgb = np.full((40, 60, 3), 110.0)
        rgb[:, 30:32] = 230.0                   # a white line on asphalt
        rgb[10:12, :] = (200.0, 170.0, 40.0)    # a yellow one
        p = bc.paint(rgb)
        self.assertTrue(p[:, 30].all())
        self.assertTrue(p[10, 5])
        self.assertFalse(p[30, 10])


def kerb_strip(core=(-20.0, 5.0), depth=3.0, floor=120.0, zigzag=False, hw=3.5):
    """A rectified photo strip of a town street: asphalt to hw, then a 2.5 m pavement and grass; beside the stop
    (core) the asphalt reaches depth farther, its floor `floor` grey; zigzag: the stop's marking painted on it."""
    ss = np.arange(-bc.MARK_REACH_M, bc.MARK_REACH_M + 1e-6, bc.KERB_SS)
    us = np.arange(0.0, hw + bc.MARK_OUT_M + 1e-6, bc.KERB_SU)
    rgb = np.empty((len(ss), len(us), 3))
    rgb[:] = (60.0, 120.0, 50.0)
    for i, s in enumerate(ss):
        e = hw + (depth if core[0] <= s <= core[1] else 0.0)
        rgb[i, us < e + 2.5] = 190.0
        rgb[i, us < e] = floor
        rgb[i, us < hw] = 120.0
    if zigzag:
        a, b = core[0] + 2.0, core[0] + 14.0          # four 3 m diagonals across 2.6 m
        for i, s in enumerate(ss):
            if a <= s <= b:
                x = ((s - a) / 3.0) % 2.0
                u = hw + 0.2 + 2.6 * (x if x <= 1.0 else 2.0 - x)
                rgb[i, np.abs(us - u) < 0.08] = 235.0
    return rgb, ss, us, hw


class KerbTest(unittest.TestCase):
    def test_a_long_step_of_asphalt_is_a_bay(self):
        got = bc.kerb_verdict(*kerb_strip())
        self.assertEqual(got["v"], bc.BAY, got)
        self.assertAlmostEqual(got["w"], 3.0, delta=0.3)
        self.assertAlmostEqual(got["core"][0], -20.0, delta=1.5)

    def test_a_wider_pavement_is_not(self):
        got = bc.kerb_verdict(*kerb_strip(floor=200.0))
        self.assertEqual(got["v"], bc.NONE, got)
        self.assertEqual(got["why"], "kerb step not road")

    def test_a_short_step_needs_the_zigzag(self):
        self.assertEqual(bc.kerb_verdict(*kerb_strip(core=(-10.0, 5.0)))["v"], bc.NONE)
        got = bc.kerb_verdict(*kerb_strip(core=(-10.0, 5.0), zigzag=True))
        self.assertEqual(got["v"], bc.BAY, got)

    def test_the_zigzag_is_found_and_a_line_is_not(self):
        rgb, ss, us, hw = kerb_strip(core=(-10.0, 5.0), zigzag=True)
        z = bc.find_zigzag(bc.paint(rgb, bc.FAINT_RISE), ss, us)
        self.assertGreater(z[0], 0.6)
        self.assertAlmostEqual(z[1], -8.0, delta=1.0)
        self.assertAlmostEqual(z[3], hw + 0.2, delta=0.4)
        m, ss, us = strip(line=4.6, line_every=lambda s: np.ones(len(s), bool))
        z = bc.find_zigzag(m, ss, us)
        self.assertTrue(z is None or z[0] < bc.ZZ_SCORE, z)


class PairTest(unittest.TestCase):
    def _cand(self, sid, x, side, fid="r"):
        xy = np.array([[-200.0, 0.0], [200.0, 0.0]])
        return {"sid": sid, "xy": (x, 0.0), "fid": fid, "line": xy, "hw": 3.0, "spec": None, "s0": 200.0 + x,
                "side": side, "travel": -side}

    def _frame(self):
        import geodesy
        return geodesy.EnuFrame(50.5, 16.2, 0.0)

    def test_a_stop_in_shade_takes_the_bay_across_the_road(self):
        cands = {"a": self._cand("a", 0.0, 1), "b": self._cand("b", 40.0, -1)}
        new = {"a": {"v": bc.BAY, "core": [-11.0, 1.0], "depth": 2.8, "taper": [14.0, 8.0], "light": 3.0},
               "b": {"v": bc.NONE, "why": "no box", "dark": True}}
        with mock.patch("baycheck.PAIR_ON", True):
            bc.pair_shaded(self._frame(), cands, new, {})
        self.assertEqual(new["b"]["v"], bc.BAY)
        self.assertEqual(new["b"]["src"], "pair")
        self.assertGreater(len(new["b"]["poly"]), 10)

    def test_not_in_shade_far_away_or_beside_it_nothing(self):
        for dark, x, side in ((False, 40.0, -1), (True, 400.0, -1), (True, 40.0, 1)):
            cands = {"a": self._cand("a", 0.0, 1), "b": self._cand("b", x, side)}
            new = {"a": {"v": bc.BAY, "core": [-11.0, 1.0], "depth": 2.8, "taper": [14.0, 8.0]},
                   "b": {"v": bc.NONE, "dark": dark}}
            with mock.patch("baycheck.PAIR_ON", True):
                bc.pair_shaded(self._frame(), cands, new, {})
            self.assertEqual(new["b"]["v"], bc.NONE, (dark, x, side))


class StopTest(unittest.TestCase):
    def test_a_stop_without_a_roof_counts_a_stop_position_does_not(self):
        rows = {0: {"highway": "bus_stop", "shelter": "no"}, 1: {"public_transport": "stop_position", "bus": "yes"},
                2: {"public_transport": "platform", "bus": "yes"}, 3: {"public_transport": "platform", "train": "yes"}}
        with mock.patch("shelters._tags", lambda f, i: rows[i]), mock.patch("shelters._cls", lambda f, i: ""):
            self.assertEqual([bc.is_stop(None, i) for i in range(4)], [True, False, True, False])


class PocketTest(unittest.TestCase):
    def test_the_bay_lies_on_its_side_with_its_tapers(self):
        xy = np.array([[0.0, 0.0], [300.0, 0.0]])
        poly = bc.pocket(xy, 4.0, 150.0, -1, 1, (-15.0, 2.0), 3.0, 25.0, 20.0)
        self.assertLess(poly[:, 1].min(), -4.0 - 2.9, "3 m beyond the right edge")
        self.assertGreater(poly[:, 1].max(), -4.0, "it overlaps the road's edge (INSET_M)")
        full = poly[poly[:, 1] < -6.999]
        self.assertAlmostEqual(full[:, 0].min(), 135.0, delta=1.0)
        self.assertAlmostEqual(full[:, 0].max(), 152.0, delta=1.0)
        self.assertAlmostEqual(poly[:, 0].min(), 110.0, delta=1.0)
        self.assertAlmostEqual(poly[:, 0].max(), 172.0, delta=1.0)
        back = bc.pocket(xy, 4.0, 150.0, 1, -1, (-15.0, 2.0), 3.0, 25.0, 20.0)
        self.assertAlmostEqual(back[back[:, 1] > 6.999][:, 0].max(), 165.0, delta=1.0, msg="travel against the line")
        self.assertIsNone(bc.pocket(xy, 4.0, 10.0, -1, 1, (-15.0, 2.0), 3.0, 25.0, 20.0), "off the line's end")

    def test_chain_joins_the_road_on_through_a_junction(self):
        lines = [("a", np.array([[0.0, 0.0], [50.0, 0.0]]), None),
                 ("b", np.array([[120.0, 0.5], [50.0, 0.0]]), None),       # drawn the other way
                 ("c", np.array([[50.0, 0.0], [50.0, 80.0]]), None)]       # the side road
        xy = bc._chain(lines, 0, 100.0)
        self.assertAlmostEqual(float(xy[-1, 0]), 120.0)
        self.assertEqual(len(xy), 3)


class BendTest(unittest.TestCase):
    def test_the_kerb_goes_round_the_bay_and_nothing_else_moves(self):
        xy = np.array([[0.0, 0.0], [300.0, 0.0]])
        poly = bc.pocket(xy, 4.0, 150.0, -1, 1, (-15.0, 2.0), 3.0, 25.0, 20.0)
        m = len(poly) // 2
        bays = [(poly[:m], poly[m:][::-1])]
        kerb = {"pts": np.array([[0.0, -4.0, 0.0], [300.0, -4.0, 0.0]]), "side": -1, "w": 2.5, "fid": "r"}
        other = {"pts": np.array([[0.0, 4.0, 0.0], [300.0, 4.0, 0.0]]), "side": 1, "w": 2.5, "fid": "r"}
        median = {**kerb, "median": True}
        got = bc.bend_runs([kerb, other, median], bays)
        self.assertIs(got[1], other)
        self.assertIs(got[2], median)
        p = got[0]["pts"]
        at = lambda x: float(np.interp(x, p[:, 0], p[:, 1]))      # noqa: E731
        self.assertAlmostEqual(at(143.0), -7.0, delta=0.15, msg="the full depth beside the stop")
        self.assertAlmostEqual(at(50.0), -4.0, delta=1e-9, msg="far off: as it was")
        self.assertTrue(-7.0 < at(120.0) < -4.0, "on the entry taper")
        self.assertEqual(p.shape[1], 3)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.p = [mock.patch("roadsurf.cache_dir", lambda: self.dir), mock.patch("roadsurf.NOW", True)]
        for p in self.p:
            p.start()
        bc._entries.clear()
        bc._digests.clear()

    def tearDown(self):
        for p in self.p:
            p.stop()
        bc._entries.clear()
        bc._digests.clear()
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_bays_change_the_cache_tags_and_come_back_as_pads(self):
        import geodesy
        import mapcells
        import roadsurf
        cell = mapcells.cell_of(50.4013, 16.12)
        before = roadsurf.cell_tags(str(cell))
        frame = geodesy.EnuFrame(50.4013, 16.12, 0.0)
        poly = bc.pocket(np.array([[-150.0, 0.0], [150.0, 0.0]]), 4.0, 150.0, -1, 1, (-15.0, 2.0), 3.0, 25.0, 20.0)
        la, lo, _ = frame.enu_to_geodetic(poly[:, 0], poly[:, 1], np.zeros(len(poly)))
        bc._merge(cell, {"stop1": {"v": bc.BAY, "t": 0.0, "fid": "road1",
                                   "poly": [[float(a), float(b)] for a, b in zip(la, lo)]},
                         "stop2": {"v": bc.NONE, "t": 0.0, "fid": "road1"}})
        with open(bc._path(cell), encoding="utf-8") as f:
            self.assertEqual(set(json.load(f)["v"]), {"stop1", "stop2"})
        self.assertNotEqual(roadsurf.cell_tags(str(cell)), before)
        rows = [("road1", None, np.array([[-150.0, 0.0, 0.0], [150.0, 0.0, 0.0]]), 16.12)]
        pads = bc.corner_pads(rows, frame)
        self.assertEqual(len(pads), 1)
        self.assertTrue(pads[0]["bay"])
        self.assertLess(pads[0]["fills"][0][:, 1].min(), -6.5)
        self.assertEqual(bc.corner_pads([("other", None, rows[0][2], 16.12)], frame), [], "another road's: none")

    def test_off_switch(self):
        with mock.patch("baycheck.ON", False):
            self.assertEqual(bc.digest("12/1/1"), "")
            self.assertEqual(bc.corner_pads([("r", None, np.zeros((2, 3)), 0.0)], None), [])


if __name__ == "__main__":
    unittest.main()
