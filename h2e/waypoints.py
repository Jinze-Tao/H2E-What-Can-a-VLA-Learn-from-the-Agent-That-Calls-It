"""Trace corrections and in-place turns as eight normalized waypoints. Each slot
advances by at most 0.125 m or turns by 15 degrees in the robot frame.
"""

from __future__ import annotations

import math

import numpy as np

from . import geometry as G

P = dict(
    step_m=0.125,
    turn_max=math.pi / 12,
    inplace_err=math.pi / 6,
    lookahead=0.25,
    arrive_r=1.0,
    exec_aware=True,
    inplace_eps=0.05,
)  # first six = geodesic.DEFAULTS


# --- copies of geodesic helpers (identical code, so outputs are bitwise comparable) ---------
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
    d = (np.asarray(pts, dtype=np.float64) - np.asarray(p0, dtype=np.float64)) @ _rotm(q0_wxyz)
    return np.stack([-d[:, 2], -d[:, 0]], 1)


def _densify(poly2, step=0.05):
    pts, s = [poly2[0]], [0.0]
    for a, b in zip(poly2[:-1], poly2[1:]):
        L = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(L / step)))
        for j in range(1, n + 1):
            pts.append(a + (b - a) * (j / n))
            s.append(s[-1] + L / n)
    return np.asarray(pts), np.asarray(s)


def _at(pts, s, q):
    q = min(max(q, 0.0), float(s[-1]))
    k = int(np.searchsorted(s, q))
    if k <= 0:
        return pts[0]
    a, b = pts[k - 1], pts[k]
    L = s[k] - s[k - 1]
    return a if L <= 1e-12 else a + (b - a) * ((q - s[k - 1]) / L)


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------------------
# Program: future poses -> [("move", polyline2d) | ("turn", [target headings])], agent frame
# ---------------------------------------------------------------------------


def _turning_points(base, targets, tmax):
    """In-place heading sequence -> the headings the label must turn to: monotone interior
    targets dropped (the turn passes them anyway: same slots), turning points kept only if the
    excursion exceeds one turn slot (a <= 15 deg wiggle and back would make waypoint[1] cancel
    out = a no-op command); the final heading is always kept."""
    keep, prev = [], base
    for i, h in enumerate(targets):
        nxt = targets[i + 1] if i + 1 < len(targets) else None
        if nxt is not None:
            if abs(nxt - h) < 1e-9 or (h - prev) * (nxt - h) > 0:
                continue
            if abs(h - prev) <= tmax + 1e-6:
                continue
        keep.append(h)
        prev = h
    return keep


def build_program(pos0, q0, future, p=P, anchor_pos=None):
    """``future`` = [(position, rotation_wxyz | None), ...] after the current state.
    A pose < inplace_eps from the last move point whose recorded heading differs by >= 1 mrad
    -> an in-place heading (relative to the current one, unwrapped step by step); consecutive
    ones form a TURN segment of turning points (_turning_points): look-arounds, turns in place,
    the new heading at a junction are kept. Every other pose -> a MOVE point if it is > 1e-4 m
    from the last one (= label_along's dedupe; its heading is not used, the walk follows the
    tangent as walk() does). Position-only futures give exactly the polyline label_along /
    Labeler walk (bitwise, T10). anchor_pos: the recorded pose the in-place test of the first
    future pose is made against (default pos0; the replay passes the reference node it is
    attached to, so standing a few cm short of the next node is not an in-place turn)."""
    # rows = to_agent([pos0] + future)[1:]: the same call shape as label_along / Labeler
    pts = to_agent(pos0, q0, [pos0] + [f[0] for f in future])[1:] if future else np.zeros((0, 2))
    anchor = np.zeros(2) if anchor_pos is None else to_agent(pos0, q0, [pos0, anchor_pos])[1]
    items, last_h, y0 = [], 0.0, G.yaw_of(q0)
    for (pos, q), xy in zip(future, pts):
        h = None if q is None else last_h + _wrap((G.yaw_of(q) - y0) - last_h)
        d = float(np.linalg.norm(xy - anchor))
        if h is None or d >= p["inplace_eps"] or abs(h - last_h) < 1e-3:
            if d > 1e-4:
                items.append(("pt", np.asarray(xy, dtype=np.float64), None))
                anchor = items[-1][1]
            if h is not None:
                last_h = h
            continue
        items.append(("h", h, last_h))
        last_h = h
    prog, poly, k = [], [np.zeros(2)], 0
    while k < len(items):
        kind, v, base = items[k]
        if kind == "pt":
            poly.append(v)
            k += 1
            continue
        block, b0 = [], base
        while k < len(items) and items[k][0] == "h":
            block.append(items[k][1])
            k += 1
        tp = _turning_points(b0, block, p["turn_max"])
        if (
            not tp
            or max(abs(t - b0) for t in block) <= p["turn_max"] + 1e-6
            and abs(tp[-1] - b0) < 1e-3
        ):
            continue  # <= one-slot wiggle and back: the walk goes on unchanged
        if len(poly) > 1:
            prog.append(("move", np.asarray(poly)))
            poly = [poly[-1].copy()]
        prog.append(("turn", tp))
    if len(poly) > 1:
        prog.append(("move", np.asarray(poly)))
    return prog


def program_length(prog) -> float:
    return sum(
        float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)))
        for kind, seg in prog
        if kind == "move"
    )


def _move_slot(pts, s, end, q, th, p, slot, turn_first):
    """One slot of geodesic.walk (identical arithmetic). Returns (q, th, xy)."""
    here = _at(pts, s, q)
    if end - q <= 1e-4:
        return q, th, here
    ahead = _at(pts, s, min(float(s[-1]), q + p["lookahead"]))
    dv = ahead - here
    if float(np.linalg.norm(dv)) < 0.5 * p["lookahead"]:
        ahead = _at(pts, s, min(float(s[-1]), q + 2 * p["lookahead"]))
        dv = ahead - here
    if float(np.linalg.norm(dv)) < 1e-6:
        return q, th, here
    e = _wrap(math.atan2(dv[1], dv[0]) - th)
    if abs(e) > math.pi - 0.35:
        e = abs(e)
    turn = math.copysign(min(abs(e), p["turn_max"]), e)
    adv = (
        0.0
        if (abs(e) > p["inplace_err"] or slot < turn_first)
        else (1.0 - abs(turn) / p["turn_max"]) * p["step_m"]
    )
    th += turn
    q = min(end, q + adv)
    return q, th, _at(pts, s, q)


def run_program(prog, end_len=None, p=P, turn_first=0):
    """8 slots along the program. end_len caps the total move length (None = whole program).
    -> (metric 8x3, exhausted: some slot found nothing left to do = the look-ahead, moves AND
    turns, is shorter than 8 slots)."""
    out, th, xy = [], 0.0, np.zeros(2)
    segs = list(prog)
    k, budget_left = 0, (math.inf if end_len is None else max(0.0, end_len))
    state, idle = None, False
    for slot in range(8):
        while k < len(segs):
            kind, seg = segs[k]
            if state is None:
                if kind == "move":
                    poly = np.vstack([xy, seg[1:]]) if len(seg) > 1 else seg
                    pts, s = _densify(poly)
                    state = {"pts": pts, "s": s, "end": min(float(s[-1]), budget_left), "q": 0.0}
                else:
                    state = {"targets": list(seg)}
            if kind == "move" and state["end"] - state["q"] > 1e-4:
                break
            if kind == "turn":
                # unwrapped on purpose: a 360 deg look-around is a full turn, not "already there"
                while state["targets"] and abs(state["targets"][0] - th) <= 1e-9:
                    state["targets"].pop(0)
                if state["targets"]:
                    break
            if kind == "move":
                budget_left -= state["end"]
            k, state = k + 1, None
            if budget_left <= 1e-9:
                k = len(segs)
        if k >= len(segs):
            idle = True
            out.append([float(xy[0]), float(xy[1]), th])
            continue
        kind, _ = segs[k]
        if kind == "move":
            q, th, xy = _move_slot(
                state["pts"], state["s"], state["end"], state["q"], th, p, slot, turn_first
            )
            state["q"] = q
        else:
            e = state["targets"][0] - th
            th += math.copysign(min(abs(e), p["turn_max"]), e)
        out.append([float(xy[0]), float(xy[1]), th])
    return out, idle


def _wp1_navigable(nav, pos0, q0, wp):
    tpos, _ = G.compose_relative(pos0, q0, wp[0], wp[1], wp[2])
    return bool(nav.pf.is_navigable(np.asarray(tpos, dtype=np.float32)))


def _stop_guard(metric, p=P):
    """geodesic.Labeler's guard: a non-terminal label must not satisfy the caller's stop test."""
    th = metric[-1][2]
    sign = 1.0 if th >= 0 else -1.0
    for k in range(8):
        if abs(metric[k][2]) < p["turn_max"] * (k + 1) * 0.999 and k >= 4:
            metric[k][2] = metric[k - 1][2] + sign * p["turn_max"]
    if G.suggests_arrival(metric):
        metric[-1][2] = sign * (math.pi / 6 + 1e-3)
    return metric


def label_program(pos0, q0, prog, end_len=None, nav=None, p=P, guard="labeler"):
    """8 waypoints along a program, with geodesic.Labeler.label's execution-aware fix and stop
    guard (same branches, same constants). end_len = move budget (Labeler: plen - arrive_r;
    None = the whole program). guard "labeler": as Labeler (only when > 0.5 m of moves are
    left); "always": a NON-terminal label never satisfies the stop test (a look-left-and-back
    in place would otherwise read as "arrived"). -> (metric, exhausted, adjusted, guarded)."""
    metric, exhausted = run_program(prog, end_len, p)
    adjusted = False
    if (
        prog
        and prog[0][0] == "turn"
        and len(prog) > 1
        and not exhausted
        and abs(metric[1][0]) + abs(metric[1][1]) < 1e-9
        and abs(metric[1][2]) < p["turn_max"] / 2
    ):
        # the leading in-place turn is undone by the walk's first decision (e.g. a 15 deg turn
        # toward a heading the path then reverses from): waypoint[1] ~ "stay". Drop that turn.
        prog = prog[1:]
        metric, exhausted = run_program(prog, end_len, p)
        adjusted = "turn_cancelled"
    if nav is not None and p["exec_aware"] and not _wp1_navigable(nav, pos0, q0, metric[1]):
        if abs(metric[0][2]) > 0.1 or (metric[0][0] ** 2 + metric[0][1] ** 2) < 1e-8:
            metric, exhausted = run_program(prog, end_len, p, turn_first=2)
            adjusted = "turn_first"
        else:
            for k in (0, 1):
                metric[k][2] = max(-0.09, min(0.09, metric[k][2]))
            adjusted = "straight"
    plen = program_length(prog) if end_len is None else min(end_len, program_length(prog))
    guarded = False
    if (plen > 0.5 or guard == "always") and G.suggests_arrival(metric):
        if plen > 0.5 and not any(kd == "turn" for kd, _ in prog):
            metric, guarded = _stop_guard(metric, p), "labeler"
        else:
            # in-place turn segments (look-around) or < 0.5 m left: change waypoint 8's heading
            # only (Labeler's guard would overwrite slots 5-8, i.e. the look-back)
            metric, guarded = _min_guard(metric), "last_slot"
    return metric, exhausted, adjusted, guarded


def _min_guard(metric):
    """|theta_8| -> pi/6 + 1e-3 (breaks the stop test), sign = the side slot 7 is on."""
    ref = (
        metric[6][2]
        if abs(metric[6][2]) > 1e-9
        else (metric[7][2] if abs(metric[7][2]) > 1e-9 else 1.0)
    )
    metric[7][2] = math.copysign(math.pi / 6 + 1e-3, ref)
    return metric


def _truncate(pos0, future, horizon_m=3.0):
    """Poses up to the first one >= horizon_m of horizontal path from pos0 (8 slots use <= 1 m
    + 0.5 m look-ahead: the result is unchanged, only faster)."""
    out, acc, last = [], 0.0, pos0
    for f in future:
        acc += math.hypot(float(f[0][0]) - float(last[0]), float(f[0][2]) - float(last[2]))
        last = f[0]
        out.append(f)
        if acc >= horizon_m:
            return out, True
    return out, False


def follow_label(pos0, q0, future, nav=None, need_full=True, p=P, anchor_pos=None):
    """Label for the state (pos0, q0) given the poses that follow it.

    need_full=True (non-terminal, unverified end, end margin 0): the 8 slots
    must not run out of program (look-ahead incl. turn budget) -> else valid=False (mask).
    need_full=False: the program ends at a VERIFIED terminal boundary (GT goal, shared rule),
    so the waypoints may collapse onto it, as the data agent's geodesic labels do."""
    future, cut = _truncate(pos0, future)
    prog = build_program(pos0, q0, future, p, anchor_pos)
    remain = program_length(prog)
    if not prog:
        return {"metric": None, "valid": False, "reason": "empty_program", "remain": 0.0}
    metric, exhausted, adjusted, guarded = label_program(
        pos0, q0, prog, None, nav, p, guard="always" if need_full else "labeler"
    )
    out = {
        "metric": metric,
        "remain": remain,
        "remain_capped": cut,
        "adjusted": adjusted,
        "stop_guard": guarded,
        "n_turn_segments": sum(1 for kd, _ in prog if kd == "turn"),
    }
    if need_full and exhausted:
        return {**out, "valid": False, "reason": "short_lookahead"}
    if not exhausted and abs(metric[1][0]) + abs(metric[1][1]) < 1e-6 and abs(metric[1][2]) < 0.01:
        # waypoint[1] = identity while path is left: executes as "stay" (turn then turn back
        # inside the first two slots); never a training label
        return {**out, "valid": False, "reason": "noop_wp1"}
    return {**out, "label": G.normalise(metric), "valid": True, "reason": "ok"}


class TerminalRule:
    """Use the same snapped geodesic and 5 cm tolerance for all training sources."""

    def __init__(self, nav, goal, terminal_r=1.0, labeler_cls=None):
        if labeler_cls is None:
            from .geodesic import Labeler as labeler_cls
        self.lab = labeler_cls(nav, {"arrive_r": terminal_r})
        self.goal = np.asarray(goal, dtype=np.float64)

    def __call__(self, position, rotation_wxyz):
        r = self.lab.label(position, rotation_wxyz, self.goal)
        return bool(r["arrived"]), r.get("d_goal")


def extend_to_goal(nav, end_pos, goal, terminal_r=1.0):
    """Geodesic polyline from the session's last pose to the terminal boundary (terminal_r
    before the GT goal): lets 1-3 m success end points keep a label toward the goal."""
    d, pts = nav.path(end_pos, goal)
    if not math.isfinite(d) or d - terminal_r <= 0.05:
        return [], d
    keep, acc = [np.asarray(pts[0], dtype=np.float64)], 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        L = float(np.linalg.norm(b - a))
        if acc + L >= d - terminal_r:
            f = (d - terminal_r - acc) / max(L, 1e-9)
            keep.append(a + (b - a) * f)
            break
        keep.append(b)
        acc += L
    return [k.tolist() for k in keep[1:]], d
