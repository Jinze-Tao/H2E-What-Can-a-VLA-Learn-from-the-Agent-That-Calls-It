"""Geodesic waypoint labels, execution checks and Habitat path queries."""

from __future__ import annotations

import math
import os

import numpy as np

from .geometry import compose_relative, suggests_arrival

NORM = (1.0, 0.433, math.pi / 6 * 4)  # runtime/embodiments.py habitat_nav
SUCCESS_M = 3.0
DEFAULTS = dict(
    step_m=0.125,
    turn_max=math.pi / 12,
    inplace_err=math.pi / 6,
    lookahead=0.25,
    arrive_r=1.0,
    route_snap=1.0,
    route_window=16,
    exec_aware=True,
)


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _rotm(q_wxyz):
    w, x, y, z = q_wxyz
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def to_agent(p0, q0_wxyz, pts):
    """World points -> agent frame 2D (x forward, y left)."""
    d = (np.asarray(pts, dtype=np.float64) - np.asarray(p0, dtype=np.float64)) @ _rotm(q0_wxyz)
    return np.stack([-d[:, 2], -d[:, 0]], 1)


def normalise(metric):
    m = np.asarray(metric, dtype=np.float64)
    return (m / np.asarray(NORM)).tolist()


class NavScene:
    """PathFinder for one scene (CPU)."""

    def __init__(self, scene_root, scene_id):
        import habitat_sim

        self.hs = habitat_sim
        nm = os.path.splitext(os.path.join(scene_root, scene_id))[0] + ".navmesh"
        self.pf = habitat_sim.PathFinder()
        self.pf.load_nav_mesh(nm)
        if not self.pf.is_loaded:
            raise RuntimeError("navmesh not loaded: " + nm)
        self.scene_id = scene_id

    def path(self, a, b):
        sp = self.hs.ShortestPath()
        sp.requested_start = np.asarray(a, dtype=np.float32)
        sp.requested_end = np.asarray(b, dtype=np.float32)
        if not self.pf.find_path(sp):
            return math.inf, []
        return float(sp.geodesic_distance), [np.asarray(p, dtype=np.float64) for p in sp.points]

    def geodesic(self, a, b):
        return self.path(a, b)[0]


def _densify(poly2, step=0.05):
    """Polyline (agent frame, starting at the agent) -> points every `step` m, plus cumulative arclength."""
    pts, s = [poly2[0]], [0.0]
    for a, b in zip(poly2[:-1], poly2[1:]):
        L = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(L / step)))
        for j in range(1, n + 1):
            pts.append(a + (b - a) * (j / n))
            s.append(s[-1] + L / n)
    return np.asarray(pts), np.asarray(s)


def _at(pts, s, q):
    """Point on the densified polyline at arclength q (linear interpolation)."""
    q = min(max(q, 0.0), float(s[-1]))
    k = int(np.searchsorted(s, q))
    if k <= 0:
        return pts[0]
    a, b = pts[k - 1], pts[k]
    L = s[k] - s[k - 1]
    return a if L <= 1e-12 else a + (b - a) * ((q - s[k - 1]) / L)


def walk(poly2, total_len, p=DEFAULTS, turn_first=0):
    """Budgeted walk ALONG an agent-frame polyline starting at (0, 0) -> 8 x (x, y, theta) metric.

    State = (arclength s, heading th). Per slot: desired heading = direction from the point at s to the point
    at s + lookahead; e = wrap(desired - th); turn = clip(e, +-turn_max); if |e| > inplace_err the slot is a
    pure turn, else the remaining budget (1 - |turn| / turn_max) * step_m advances s. Waypoint xy is exactly
    the polyline point at s (so it lies on the navmesh path), theta the accumulated heading. Never passes
    total_len (the horizon stops arrive_r before the polyline end).
    """
    pts, s = _densify(poly2)
    end = min(float(s[-1]), max(0.0, total_len))
    q, th, out = 0.0, 0.0, []
    for slot in range(8):
        here = _at(pts, s, q)
        if end - q <= 1e-4:
            out.append([float(here[0]), float(here[1]), th])
            continue
        ahead = _at(pts, s, min(float(s[-1]), q + p["lookahead"]))
        dv = ahead - here
        if (
            float(np.linalg.norm(dv)) < 0.5 * p["lookahead"]
        ):  # hairpin: aim at the next polyline point
            ahead = _at(pts, s, min(float(s[-1]), q + 2 * p["lookahead"]))
            dv = ahead - here
        if float(np.linalg.norm(dv)) < 1e-6:
            out.append([float(here[0]), float(here[1]), th])
            continue
        e = _wrap(math.atan2(dv[1], dv[0]) - th)
        if abs(e) > math.pi - 0.35:  # target (nearly) behind: always turn CCW, no +-pi flip-flop
            e = abs(e)
        turn = math.copysign(min(abs(e), p["turn_max"]), e)
        adv = (
            0.0
            if (abs(e) > p["inplace_err"] or slot < turn_first)
            else (1.0 - abs(turn) / p["turn_max"]) * p["step_m"]
        )
        th += turn
        q = min(end, q + adv)
        here = _at(pts, s, q)
        out.append([float(here[0]), float(here[1]), th])
    return out


class Labeler:
    def __init__(self, nav: NavScene, params=None):
        self.nav = nav
        self.p = dict(DEFAULTS)
        if params:
            self.p.update(params)

    def _snap(self, pos):
        pos = np.asarray(pos, dtype=np.float32)
        if self.nav.pf.is_navigable(pos):
            return np.asarray(pos, dtype=np.float64), False
        return np.asarray(self.nav.pf.snap_point(pos), dtype=np.float64), True

    def wp1_navigable(self, position, rotation_wxyz, wp):
        tpos, _ = compose_relative(position, rotation_wxyz, wp[0], wp[1], wp[2])
        return bool(self.nav.pf.is_navigable(np.asarray(tpos, dtype=np.float32)))

    def label(self, position, rotation_wxyz, goal, route=None, progress=0):
        """-> dict(label (8x3 normalised), metric (8x3), arrived, d_goal, kind, progress, snapped).

        goal mode : route None.  path mode : route = list of world points (GT dense locations), progress =
        index of the last route vertex already reached (monotone; caller keeps it, start 0).
        """
        p = self.p
        pos, snapped = self._snap(position)
        d_goal, gpath = self.nav.path(pos, goal)
        if not math.isfinite(d_goal):
            return {
                "label": None,
                "metric": None,
                "arrived": False,
                "d_goal": None,
                "kind": "unreachable",
                "progress": progress,
                "snapped": snapped,
            }
        if route is None:
            poly, plen = gpath, d_goal
        else:
            route = [np.asarray(r, dtype=np.float64) for r in route]
            last = len(route) - 1
            win = range(progress, min(len(route), progress + p["route_window"] + 1))
            # geodesic from the navmesh-snapped body (the body height lags on stairs: teleport keeps y)
            body = np.asarray(self.nav.pf.snap_point(pos.astype(np.float32)), dtype=np.float64)
            dg = {i: self.nav.geodesic(body, route[i]) for i in win}
            j = min(dg, key=lambda i: (dg[i], -i))  # geodesic-nearest route vertex ahead
            if dg[j] <= p["route_snap"]:
                progress = max(progress, j)  # on the route: advance, join further ahead
                join = progress
                while join < last and self.nav.geodesic(body, route[join]) < p["step_m"] * 2:
                    join += 1  # skip vertices already under the body
            else:
                join = j  # off the route: go back to it first
            g_to, gp = self.nav.path(pos, route[join])
            if not math.isfinite(g_to):
                g_to, gp, join = d_goal, gpath, last
            poly = gp + route[join + 1 :]
            plen = g_to + sum(
                float(np.linalg.norm(b - a)) for a, b in zip(route[join:-1], route[join + 1 :])
            )
        # the label horizon stops arrive_r short of the end: waypoints collapse smoothly near the goal
        stop_len = plen - p["arrive_r"]
        arrived = stop_len <= 0.05  # 5 cm tolerance (float / snap jitter)
        adjusted = False
        if arrived:
            metric = [[0.0, 0.0, 0.0] for _ in range(8)]
        else:
            poly2 = to_agent(pos, rotation_wxyz, [pos] + list(poly))
            poly2[0] = 0.0
            metric = walk(poly2, stop_len, p)
            # Execution-aware (exec_aware=True): if waypoint[1] is not navigable from the ACTUAL pose the env takes
            # one primitive instead (turn 15 deg if |theta_srv| > 0.1, else sliding move_forward). Unadjusted, that
            # loops at stairs / corners (left-right limit cycle). See the two branches below.
            if p["exec_aware"] and not self.wp1_navigable(position, rotation_wxyz, metric[1]):
                if abs(metric[0][2]) > 0.1 or (metric[0][0] ** 2 + metric[0][1] ** 2) < 1e-8:
                    # heading is off the path tangent: turn in place first (a pure turn executes exactly)
                    metric, adjusted = walk(poly2, stop_len, p, turn_first=2), "turn_first"
                else:
                    # heading ~ aligned: keep |theta1| <= 0.09 so the fallback is a sliding move_forward
                    # (that is how the online loop gets over stairs / tight spots), not a 15 deg turn
                    for k in (0, 1):
                        metric[k][2] = max(-0.09, min(0.09, metric[k][2]))
                    adjusted = "straight"
        if not arrived and stop_len > 0.5 and suggests_arrival(metric):
            # A non-arrival label must never satisfy the caller's stop test (|wp8 xy| < 0.25 and |theta8| < pi/6),
            # or two of them in a row stop the episode. Happens when a corner turn curls the 8 slots back.
            # Fix: keep turning through the last slots instead (|theta8| >= pi/6 breaks the stop test).
            # Not applied within 0.5 m of the label horizon end (there a collapsed label IS ~arrival, < 1.5 m
            # geodesic from the goal, well inside the 3 m success radius).
            th = metric[-1][2]
            sign = 1.0 if th >= 0 else -1.0
            for k in range(8):
                if abs(metric[k][2]) < p["turn_max"] * (k + 1) * 0.999 and k >= 4:
                    metric[k][2] = metric[k - 1][2] + sign * p["turn_max"]
            if suggests_arrival(metric):
                metric[-1][2] = sign * (math.pi / 6 + 1e-3)
            guarded = True
        else:
            guarded = False
        return {
            "label": normalise(metric),
            "metric": metric,
            "arrived": bool(arrived),
            "d_goal": d_goal,
            "kind": "geodesic",
            "progress": progress,
            "snapped": snapped,
            "remain": plen,
            "turn_first": adjusted,
            "stop_guard": guarded,
        }


def step_teleport(
    nav: NavScene, position, rotation_wxyz, metric, stuck, turn_deg=15.0, step_m=0.25
):
    """Execute waypoint[1] like the online loop: compose (vla_client) -> env.teleport semantics."""
    import quaternion  # noqa: F401

    tpos, trot_xyzw = compose_relative(
        position, rotation_wxyz, metric[1][0], metric[1][1], metric[1][2]
    )
    target = np.asarray(tpos, dtype=np.float32)
    theta_srv = -float(metric[1][2])
    if nav.pf.is_navigable(target):
        x, y, z, w = trot_xyzw
        q = np.quaternion(w, x, y, z)
        newp = target
        fallback = None
    else:
        q0 = np.quaternion(*[float(v) for v in rotation_wxyz])
        turn = abs(theta_srv) > 0.1 or bool(stuck)
        if turn:
            fallback = (
                "turn_left"
                if theta_srv < 0
                else ("turn_right" if theta_srv > 0 else "move_forward")
            )
        else:
            fallback = "move_forward"
        if fallback == "move_forward":
            fwd = quaternion.as_rotation_matrix(q0) @ np.array([0.0, 0.0, -1.0])
            p0 = np.asarray(position, dtype=np.float32)
            newp = np.asarray(
                nav.pf.try_step(p0, p0 + step_m * fwd.astype(np.float32)), dtype=np.float32
            )
            q = q0
        else:
            sign = 1.0 if fallback == "turn_left" else -1.0
            half = math.radians(turn_deg) / 2.0
            q = q0 * np.quaternion(math.cos(half), 0.0, sign * math.sin(half), 0.0)
            # habitat's turn action also runs the navmesh step filter: the body is re-snapped in place
            # (verified: 101 / 101 recorded turn fallbacks that moved the body = snap of the old position)
            p0 = np.asarray(position, dtype=np.float32)
            newp = np.asarray(nav.pf.try_step(p0, p0), dtype=np.float32)
    pos = list(map(float, newp))
    rot = [float(q.w), float(q.x), float(q.y), float(q.z)]
    return pos, rot, fallback
