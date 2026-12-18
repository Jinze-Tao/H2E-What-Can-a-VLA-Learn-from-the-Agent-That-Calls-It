"""Convert an agent session into a path, then assign task-level waypoint targets."""

from __future__ import annotations

import math

from . import geometry as G

VIEWS = ("front", "right", "back", "left")
DEFAULTS = {
    "terminal_r": 1.0,  # Geodesic training radius in metres
    "stop_requests": 2,  # requests at a terminal end pose (deployed stop = 2 collapsed outputs in a row)
    "interp_step": 0.25,  # m, poses inserted along a correction (env forward step)
    "interp_turn": math.pi / 12,  # rad, in-place turn increments (env turn 15 deg)
    "tail_m": 3.0,  # m, 1-3 m success ends: closest approach searched in this final path length
}


def _pose(p):
    if isinstance(p, str):  # tool_log stores repr(dict)
        import ast

        p = ast.literal_eval(p)
    return [float(v) for v in p["position"]], [float(v) for v in p["rotation_wxyz"]]


def _yaw_quat(yaw):
    return [math.cos(yaw / 2), 0.0, math.sin(yaw / 2), 0.0]


def _interp(a_pos, a_rot, b_pos, b_rot, path, p):
    """Poses between a and b for a Planner correction (rotations not logged): one pose per
    recorded agent_path point (gaps filled every interp_step m), in-place turns of
    interp_turn where the travel direction changes by more than interp_turn, final turn to
    b's recorded heading. path missing: straight line a -> b with the same rule.
    -> [(position, rotation, fill)]: fill = True for gap-filled points (not recorded positions;
    stage B re-routes a fill run along the navmesh when a point of it is not navigable)."""
    recorded = bool(path)
    if path:
        pts = [list(map(float, x)) for x in path]
    else:
        L = G.dist_xz(a_pos, b_pos)
        n = max(1, int(math.ceil(L / p["interp_step"]))) if L > 1e-6 else 0
        pts = [list(a_pos)] + [
            [a_pos[i] + (b_pos[i] - a_pos[i]) * k / n for i in range(3)] for k in range(1, n + 1)
        ]
    if G.dist(pts[0], a_pos) > 1e-4:
        pts = [list(a_pos)] + pts
    out, yaw = [], G.yaw_of(a_rot)

    def turn_to(target, at):
        nonlocal yaw
        while abs(G.wrap(target - yaw)) > p["interp_turn"] + 1e-9:
            yaw += math.copysign(p["interp_turn"], G.wrap(target - yaw))
            out.append((list(at), _yaw_quat(yaw), False))

    for u, v in zip(pts[:-1], pts[1:]):
        L = G.dist_xz(u, v)
        if L < 1e-4:
            continue
        travel = math.atan2(-(v[0] - u[0]), -(v[2] - u[2]))
        turn_to(travel, u)
        yaw = travel
        n = max(
            1, int(math.ceil(L / p["interp_step"] - 1e-9))
        )  # navigate_to_node logs skip up to ~2.5 m
        for k in range(1, n + 1):
            out.append(
                (
                    [u[i] + (v[i] - u[i]) * k / n for i in range(3)],
                    _yaw_quat(yaw),
                    k < n or not recorded,
                )
            )
    turn_to(G.yaw_of(b_rot), b_pos)
    if out and G.dist(out[-1][0], b_pos) < 1e-4:
        out[-1] = (list(b_pos), list(b_rot), False)
    else:
        out.append((list(b_pos), list(b_rot), False))
    return out


def _same_pose(a, b):
    return (
        G.dist(a["position"], b["position"]) < 1e-4
        and abs(G.wrap(G.yaw_of(a["rotation_wxyz"]) - G.yaw_of(b["rotation_wxyz"]))) < 1e-4
    )


def timeline(session, p=DEFAULTS):
    """All nodes of the session in time order. NOTHING is merged:
      request nodes (src prefix / observe / act) = one VLA /observe or /act each, repeated
        requests at the same pose included; ``epoch`` counts /reset (history is per epoch);
      motion nodes (src corr_before / corr_interp / vla_exec / pose) = agent poses without a
        VLA request; a motion node equal to the previous node's pose is not a new pose and is
        dropped (it adds no motion and no observation: no request was made there).
    Each node: {position, rotation_wxyz, frames|None, src, request, epoch, seg, corr, look,
                navigation, text, seq}."""
    nodes, epoch = [], 0
    corr_by_id = {c["corr"]: c for c in session.get("corrections", [])}

    def add(
        pos,
        rot,
        src,
        request,
        frames=None,
        seg=None,
        corr=None,
        nav=None,
        text=None,
        seq=None,
        fill=False,
    ):
        nd = {
            "position": [float(v) for v in pos],
            "rotation_wxyz": [float(v) for v in rot],
            "frames": frames,
            "src": src,
            "request": request,
            "epoch": epoch,
            "seg": seg,
            "corr": corr,
            "look": False,
            "navigation": nav,
            "text": text,
            "seq": seq,
            "tool": corr_by_id[corr].get("tool")
            if corr is not None and corr in corr_by_id
            else None,
            "fill": bool(fill),
        }
        if not request and nodes and _same_pose(nodes[-1], nd):
            return
        nodes.append(nd)

    events = list(session["events"])
    if session.get("prefix") and not any(e["kind"] == "vla_observe" for e in events):
        # legacy SESSION: "prefix" list = reset + one /observe per frame, before the session events
        rest = events[1:] if events and events[0]["kind"] == "reset" else events
        events = (
            [{"kind": "reset"}]
            + [{"kind": "vla_observe", "phase": "prefix", **pre} for pre in session["prefix"]]
            + rest
        )
    for ev in events:
        kind = ev["kind"]
        if kind == "reset":
            epoch += 1
        elif kind == "vla_observe":
            add(
                ev["position"],
                ev["rotation_wxyz"],
                "prefix" if ev.get("phase", "prefix") == "prefix" else "observe",
                True,
                ev.get("frames"),
                seq=ev.get("seq"),
            )
        elif kind == "act":
            add(
                ev["position"],
                ev["rotation_wxyz"],
                "act",
                True,
                ev.get("frames"),
                seg=ev.get("seg"),
                nav=ev.get("navigation"),
                text=ev.get("text"),
                seq=ev.get("seq"),
            )
        elif kind == "pose":
            add(
                ev["position"],
                ev["rotation_wxyz"],
                ev.get("source", "pose"),
                False,
                ev.get("frames"),
                seg=ev.get("seg"),
                corr=ev.get("corr"),
            )
        elif kind == "correction":
            c = corr_by_id[ev["corr"]]
            bpos, brot = _pose(c["pose_before"])
            apos, arot = _pose(c["pose_after"])
            add(bpos, brot, "corr_before", False, corr=c["corr"])
            for pos, rot, fill in _interp(bpos, brot, apos, arot, c.get("path"), p):
                add(pos, rot, "corr_interp", False, corr=c["corr"], fill=fill)
        elif kind in ("planner_look", "observe") and nodes:
            nodes[-1]["look"] = True  # the Planner looked here (observe_* tool), no VLA request
    return nodes


def path_len(nodes, i, j):
    return sum(G.dist(nodes[k]["position"], nodes[k + 1]["position"]) for k in range(i, j))


def _frames_or_render(nd):
    fr = nd.get("frames")
    ok = bool(fr) and all(fr.get(v) for v in VIEWS)
    return (dict(fr) if ok else None), (not ok)


PATH_KEYS = (
    "position",
    "rotation_wxyz",
    "src",
    "request",
    "epoch",
    "seg",
    "corr",
    "tool",
    "look",
    "seq",
    "fill",
)


def _episode_head(session, source, path, extra=None):
    hs = session.get("hard_state") or {}
    return {
        "scene": session["scene"],
        "episode_id": str(session["episode_id"]),
        "session_id": session["session_id"],
        "instruction": session["instruction"],
        "source": source,
        "hs_id": hs.get("hs_id"),
        "hard_state": hs or None,
        "goal": session.get("goal"),
        "success": session.get("success"),
        "cost": session.get("cost", {}),
        "look_log": bool(session.get("look_log")),
        "path": [{k: nd.get(k) for k in PATH_KEYS} for nd in path],
        **(extra or {}),
    }


def _step(t, k, nd, instruction=None, request=None):
    frames, render = _frames_or_render(nd)
    st = {
        "t": t,
        "node": k,
        "position": nd["position"],
        "rotation_wxyz": nd["rotation_wxyz"],
        "frames": frames,
        "render": render,
        "src": nd["src"],
        "label_request": request,
    }
    if instruction:
        st["instruction"] = instruction
    return st


def _per_epoch(nodes, keep):
    """Group node indices (filtered by keep) by VLA epoch (history is cleared at /reset)."""
    out = {}
    for k, nd in enumerate(nodes):
        if keep(nd):
            out.setdefault(nd["epoch"], []).append(k)
    return [out[e] for e in sorted(out)]


def build_full(session, p=DEFAULTS):
    """Keep each reset as a distinct history. Only post-prefix samples receive labels."""
    nodes = timeline(session, p)
    n_pre = sum(1 for nd in nodes if nd["src"] == "prefix")
    source = "harness_recovery" if n_pre else "harness_full"
    eps = []
    for group in _per_epoch(nodes, lambda nd: True):
        steps = [
            _step(
                t,
                k,
                nodes[k],
                request=None
                if nodes[k]["src"] == "prefix"
                else {"mode": "follow", "scope": "session"},
            )
            for t, k in enumerate(group)
        ]
        if not any(st["label_request"] for st in steps):
            continue
        eps.append(
            _episode_head(
                session,
                source,
                nodes,
                {
                    "prefix_steps": sum(1 for st in steps if st["src"] == "prefix"),
                    "epoch": nodes[group[0]]["epoch"],
                    "walk_m": round(path_len(nodes, 0, len(nodes) - 1), 3),
                    "steps": steps,
                },
            )
        )
    return eps


def session_success(ep) -> bool:
    s = ep.get("success") or {}
    return bool(s.get("gt"))


class Episode:
    """One episode's navmesh, THE terminal rule (cached per node) and its path."""

    def __init__(self, ep, nav, p=DEFAULTS, labeler_cls=None):
        from . import waypoints as F

        self.F, self.nav, self.p, self.ep, self.path = F, nav, p, ep, ep["path"]
        if "fill_repairs" not in ep:
            ep["fill_repairs"] = repair_fill_runs(self.path, nav) if hasattr(nav, "pf") else []
            for st in ep.get("steps", []):  # steps carry a copy of their node's pose
                nd = self.path[st["node"]]
                if nd.get("repaired"):
                    st["position"], st["rotation_wxyz"], st["repaired"] = (
                        nd["position"],
                        nd["rotation_wxyz"],
                        True,
                    )
        self.goal = ep.get("goal")
        self.term = (
            None
            if self.goal is None
            else F.TerminalRule(nav, self.goal, p["terminal_r"], labeler_cls)
        )
        self._t, self._ext = {}, None

    def _rule(self, k):
        if k not in self._t:
            nd = self.path[k]
            self._t[k] = (
                self.term(nd["position"], nd["rotation_wxyz"]) if self.term else (False, None)
            )
        return self._t[k]

    def terminal(self, k) -> bool:
        return self._rule(k)[0]

    def d_goal(self, k):
        return self._rule(k)[1]

    def pose(self, k):
        nd = self.path[k]
        return nd["position"], nd["rotation_wxyz"]

    def future(self, ks):
        """Poses of nodes ks (in order) up to and incl. the first terminal one -> (poses, verified)."""
        fut = []
        for k in ks:
            fut.append(self.pose(k))
            if self.terminal(k):
                return fut, True
        return fut, False

    def extension(self, k_end):
        """Geodesic continuation from node k_end to the terminal boundary (1-3 m success ends)."""
        if self._ext is None:
            self._ext = {}
        if k_end not in self._ext:
            pts, d = (
                self.F.extend_to_goal(
                    self.nav, self.path[k_end]["position"], self.goal, self.p["terminal_r"]
                )
                if self.goal is not None
                else ([], math.inf)
            )
            self._ext[k_end] = ([(q, None) for q in pts], math.isfinite(d) and bool(pts))
        return self._ext[k_end]

    def end_plan(self, seq, success):
        """How labels end for a step sequence. -> {m, ext, ext_ok, kind}:
        terminal : the last node is terminal (labels run into it)
        extended : success, last node 1-3 m: m = the closest approach (min d_goal; ties ->
                   later) within the final tail_m of path; labels of states before m follow
                   the path to m, then the geodesic extension; states from m on get the data
                   agent's geodesic label (the tail after the closest approach moved away from
                   the goal: hindsight carries no information there, and path + extension
                   would contain a hairpin)
        left_terminal: success, the path entered the terminal zone and left it (< tail_m before
                   the end): m = its last terminal node; states after m: geodesic label
        open     : neither (labels need a full look-ahead; the tail is masked)"""
        if self.terminal(seq[-1]):
            return {"m": len(seq) - 1, "ext": [], "ext_ok": False, "kind": "terminal"}
        if not success or self.goal is None:
            return {"m": len(seq) - 1, "ext": [], "ext_ok": False, "kind": "open"}
        acc, tail = 0.0, [len(seq) - 1]
        for i in range(len(seq) - 2, -1, -1):
            acc += G.dist_xz(self.path[seq[i]]["position"], self.path[seq[i + 1]]["position"])
            if acc > self.p["tail_m"]:
                break
            tail.append(i)
        dg = {i: self.d_goal(seq[i]) for i in tail}
        dg = {i: d for i, d in dg.items() if d is not None and math.isfinite(d)}
        if not dg:
            return {"m": len(seq) - 1, "ext": [], "ext_ok": False, "kind": "open"}
        m = min(dg, key=lambda i: (round(dg[i], 4), -i))
        if self.terminal(seq[m]):
            # the session went through the terminal zone and left it again: states before the
            # zone run into it (B.future stops there); states after leaving it get geodesic labels
            last_t = max(i for i in range(len(seq)) if self.terminal(seq[i]))
            return {"m": last_t, "ext": [], "ext_ok": False, "kind": "left_terminal"}
        ext, ok = self.extension(seq[m])
        return {"m": m, "ext": ext, "ext_ok": ok, "kind": "extended" if ok else "open"}


def repair_fill_runs(path, nav):
    """Gap-filled correction points (stage A: straight lines between recorded agent_path points,
    which skip up to ~2.5 m) can cut through walls. Stage B: a run of fill points between two
    recorded points u, v with any point off the navmesh is moved onto the navmesh geodesic
    u -> v (same number of points, equal arclength spacing, heading = travel direction).
    Only motion nodes are touched (requests keep their recorded poses). -> repaired runs."""
    import numpy as np

    n, k, fixed = len(path), 0, []
    while k < n:
        if not path[k].get("fill") or path[k]["request"]:
            k += 1
            continue
        a = k
        while k < n and path[k].get("fill") and not path[k]["request"]:
            k += 1
        u, v = a - 1, k  # recorded neighbours
        if u < 0 or v >= n:
            continue
        run = range(a, k)
        if all(nav.pf.is_navigable(np.asarray(path[i]["position"], dtype=np.float32)) for i in run):
            continue
        d, pts = nav.path(path[u]["position"], path[v]["position"])
        if not math.isfinite(d) or len(pts) < 2:
            fixed.append({"from": u, "to": v, "ok": False})
            continue
        pts = [np.asarray(q, dtype=np.float64) for q in pts]
        cum = [0.0]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cum.append(cum[-1] + float(np.linalg.norm((p1 - p0)[[0, 2]])))
        m = len(run) + 1
        for r, i in enumerate(run, start=1):
            t = cum[-1] * r / m
            s_i = max(1, min(len(cum) - 1, int(np.searchsorted(cum, t))))
            L0, L1 = cum[s_i - 1], cum[s_i]
            q = pts[s_i - 1] + (pts[s_i] - pts[s_i - 1]) * (
                0.0 if L1 - L0 < 1e-9 else (t - L0) / (L1 - L0)
            )
            dv = pts[s_i] - pts[s_i - 1]
            yaw = math.atan2(-dv[0], -dv[2])
            path[i]["position"] = [float(x) for x in q]
            path[i]["rotation_wxyz"] = _yaw_quat(yaw)
            path[i]["repaired"] = True
        fixed.append(
            {
                "from": u,
                "to": v,
                "ok": True,
                "geodesic_m": round(d, 3),
                "straight_m": round(G.dist_xz(path[u]["position"], path[v]["position"]), 3),
            }
        )
    return fixed


ZERO = [[0.0, 0.0, 0.0] for _ in range(8)]


def _set_label(st, r, kind):
    if r is None:  # terminal
        st.update(
            label=[list(w) for w in ZERO], label_kind="terminal_zero", arrived=True, train=True
        )
        return None
    if not r["valid"]:
        return r["reason"]
    st.update(
        label=r["label"],
        label_kind=kind,
        arrived=False,
        train=True,
        remain_m=round(r["remain"], 3),
        exec_adjusted=r.get("adjusted") or None,
        stop_guard=bool(r.get("stop_guard")),
        turn_segments=r.get("n_turn_segments"),
    )
    return None


def _append_stop_repeats(ep, B, p):
    """Deployed stop = stop_requests collapsed outputs in a row; the collapsed waypoint[1] keeps
    the pose, so each extra request is a copy of the end state (history gets the same frame)."""
    steps = ep["steps"]
    n = 0
    for st in reversed(steps):
        if st.get("label_kind") != "terminal_zero":
            break
        n += 1
    added = 0
    while 0 < n < p["stop_requests"]:
        last = steps[-1]
        steps.append(
            {
                **{
                    k: last[k]
                    for k in ("node", "position", "rotation_wxyz", "frames", "render", "src")
                },
                "t": len(steps),
                "stop_repeat": added + 1,
                "label": [list(w) for w in ZERO],
                "label_kind": "terminal_zero",
                "arrived": True,
                "train": True,
            }
        )
        n += 1
        added += 1
    return added


def fill_full(ep, B, p=DEFAULTS):
    seq = [st["node"] for st in ep["steps"]]
    plan = B.end_plan(seq, session_success(ep))
    dropped = {}
    for i, st in enumerate(ep["steps"]):
        req = st.pop("label_request", None)
        st["train"] = False
        if req is None:
            continue
        k = st["node"]
        if B.terminal(k):
            _set_label(st, None, "")
            continue
        pos, rot = B.pose(k)
        if (plan["kind"] == "extended" and i >= plan["m"]) or (
            plan["kind"] == "left_terminal" and i > plan["m"]
        ):
            r = B.term.lab.label(pos, rot, B.goal)  # after the closest approach: geodesic
            if r["label"] is None:
                dropped["unreachable"] = dropped.get("unreachable", 0) + 1
                continue
            st.update(
                label=r["label"],
                label_kind="geodesic_tail",
                arrived=bool(r["arrived"]),
                train=True,
                d_goal=r.get("d_goal"),
            )
            continue
        fut, verified = B.future(
            seq[i + 1 : plan["m"] + 1] if plan["kind"] == "extended" else seq[i + 1 :]
        )
        uses_ext = False
        if not verified and plan["kind"] == "extended":
            # does this label's 8-slot walk reach the GT extension? (path left before it < 1.5 m)
            left = G.dist_xz(pos, B.path[seq[i + 1]]["position"]) if i + 1 < len(seq) else 0.0
            left += sum(
                G.dist_xz(B.path[u]["position"], B.path[v]["position"])
                for u, v in zip(seq[i + 1 : plan["m"]], seq[i + 2 : plan["m"] + 1])
            )
            uses_ext = left < 1.5
            fut, verified = fut + plan["ext"], True
        why = _set_label(
            st,
            B.F.follow_label(pos, rot, fut, B.nav, need_full=not verified, p=B.F.P),
            "follow_session",
        )
        if why:
            dropped[why] = dropped.get(why, 0) + 1
        elif uses_ext:
            st["label_uses_gt_extension"] = True
    ep["stop_repeats_added"] = _append_stop_repeats(ep, B, p)
    tr = [st for st in ep["steps"] if st.get("train")]
    ep["end"] = {
        "terminal": B.terminal(seq[-1]),
        "d_goal": B.d_goal(seq[-1]),
        "plan": plan["kind"],
        "closest_approach_step": plan["m"],
        "extended": plan["kind"] == "extended",
        # how much of this session's supervision is NOT the harness path itself
        "gt_extension_m": round(
            sum(
                G.dist_xz(a[0], b[0])
                for a, b in zip(
                    [(B.path[seq[plan["m"]]]["position"], None)] + plan["ext"], plan["ext"]
                )
            ),
            3,
        )
        if plan["kind"] == "extended"
        else 0.0,
        "gt_extension_points": len(plan["ext"]) if plan["kind"] == "extended" else 0,
        "labels_using_gt_extension": sum(bool(st.get("label_uses_gt_extension")) for st in tr),
        "labels_geodesic_tail": sum(st.get("label_kind") == "geodesic_tail" for st in tr),
        "steps_after_closest_approach": max(0, len(seq) - 1 - plan["m"])
        if plan["kind"] in ("extended", "left_terminal")
        else 0,
    }
    return dropped


def progress_mask(distances, terminal, node, horizon=8, slack=0.25):
    """Eq. (progress masking), indexed by the path, including both endpoints."""
    if not 0 <= node < len(distances) or len(distances) != len(terminal):
        raise ValueError("Inconsistent path indices")
    end = min(node + horizon, len(distances) - 1)
    if any(terminal[node : end + 1]):
        return True
    a, b = distances[node], distances[end]
    return all(x is not None and math.isfinite(x) for x in (a, b)) and b <= a + slack


def convert(session, nav):
    """Convert a successful session with a known goal to one training episode per reset."""
    if not session_success(session):
        return []
    if session.get("goal") is None or not session.get("instruction"):
        raise ValueError("Provide the goal position and original instruction")
    episodes = build_full(session)
    for ep in episodes:
        state = Episode(ep, nav)
        fill_full(ep, state)
        indices = range(len(state.path))
        distances = [state.d_goal(k) for k in indices]
        terminal = [state.terminal(k) for k in indices]
        for step in ep["steps"]:
            # A repeated end observation has a new sample index, but keeps the same node.
            if step["train"]:
                step["train"] = progress_mask(distances, terminal, step["node"])
    return episodes


def main():
    import argparse
    import json

    from .geodesic import NavScene

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="One successful session per JSONL row")
    parser.add_argument("output", help="New training JSONL file")
    parser.add_argument(
        "--scenes", required=True, help="Directory containing the mp3d subdirectory"
    )
    args = parser.parse_args()
    nav, last = None, None
    with open(args.input, encoding="utf8") as src, open(args.output, "x", encoding="utf8") as dst:
        for line in src:
            if not line.strip():
                continue
            session = json.loads(line)
            if not session_success(session):
                continue
            scene = session["scene"]
            if last != scene:
                if not scene.isalnum():
                    raise ValueError("Use an MP3D scene identifier")
                nav = NavScene(args.scenes, f"mp3d/{scene}/{scene}.glb")
                last = scene
            for ep in convert(session, nav):
                dst.write(json.dumps(ep, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
