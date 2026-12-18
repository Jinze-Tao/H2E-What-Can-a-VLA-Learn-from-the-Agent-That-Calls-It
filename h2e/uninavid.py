"""Uni-NaVid transfer. Follow a session in Habitat and label four actions per frame."""

from __future__ import annotations

import math
import os

import numpy as np

PROMPT_TEMPLATE = (
    "Imagine you are a robot programmed for navigation tasks. You have been given "
    "a video of historical observations and an image of the current observation "
    "<image>. Your assigned task is: '{}'. Analyze this series of images to "
    "determine your next four actions. The predicted action should be one of the "
    "following: forward, left, right, or stop."
)

FORWARD = "forward"
LEFT = "left"
RIGHT = "right"
STOP = "stop"
KIND_WEIGHT_TAG = {
    "harness": 0.30,
    "harness_recovery": 0.30,
    "dart": 0.25,
    "r2r": 0.15,
}


def yaw_from_wxyz(wxyz):
    w, x, y, z = wxyz
    siny = 2.0 * (w * y + x * z)
    cosy = 1.0 - 2.0 * (y * y + x * x)
    return math.atan2(siny, cosy)


def wrap_pi(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


STEP = 0.25
TURN = 30.0
L_AHEAD = 1.0
DEADBAND = 22.5
TERM_R = 1.0
TERM_TOL = 0.05
PM_DELTA = 0.25
SIM_SIZE, IMG = 512, 224


def quat_yaw(rot):
    return yaw_from_wxyz((rot.w, rot.x, rot.y, rot.z))


def make_sim(glb, gpu):
    import habitat_sim

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = glb
    sim_cfg.gpu_device_id = gpu
    sim_cfg.allow_sliding = True
    rgb = (
        habitat_sim.CameraSensorSpec()
        if hasattr(habitat_sim, "CameraSensorSpec")
        else habitat_sim.SensorSpec()
    )
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [SIM_SIZE, SIM_SIZE]
    if hasattr(rgb, "hfov"):
        rgb.hfov = 90.0
    else:
        rgb.parameters["hfov"] = "90"
    rgb.position = [0.0, 1.25, 0.0]
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb]
    agent_cfg.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec(
            "move_forward", habitat_sim.agent.ActuationSpec(amount=STEP)
        ),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left", habitat_sim.agent.ActuationSpec(amount=TURN)
        ),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right", habitat_sim.agent.ActuationSpec(amount=TURN)
        ),
    }
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
    nm = os.path.splitext(glb)[0] + ".navmesh"
    if not os.path.isfile(nm):
        raise FileNotFoundError(nm)
    sim.pathfinder.load_nav_mesh(nm)
    return sim


class Geo:
    """Main-pipeline goal distance: geodesic from the (snapped if needed) position to the goal."""

    def __init__(self, pf, goal):
        import habitat_sim

        self.hs, self.pf = habitat_sim, pf
        self.goal = np.asarray(goal, dtype=np.float32)

    def d(self, pos):
        p = np.asarray(pos, dtype=np.float32)
        if not self.pf.is_navigable(p):
            p = np.asarray(self.pf.snap_point(p), dtype=np.float32)
        sp = self.hs.ShortestPath()
        sp.requested_start = p
        sp.requested_end = self.goal
        if not self.pf.find_path(sp):
            return math.inf, []
        return float(sp.geodesic_distance), [np.asarray(q, dtype=np.float64) for q in sp.points]


def terminal(d):
    return math.isfinite(d) and d - TERM_R <= TERM_TOL


class Path2:
    def __init__(self, steps):
        self.P = np.array([s["position"] for s in steps], dtype=np.float64)
        dd = np.hypot(np.diff(self.P[:, 0]), np.diff(self.P[:, 2]))
        self.cum = np.concatenate([[0.0], np.cumsum(dd)])
        self.total = float(self.cum[-1])
        self.n = len(steps)

    def at(self, s):
        s = min(max(s, 0.0), self.total)
        q = int(np.searchsorted(self.cum, s, side="right") - 1)
        if q >= self.n - 1:
            return self.P[-1].copy(), self.n - 1
        seg = self.cum[q + 1] - self.cum[q]
        t = 0.0 if seg < 1e-9 else (s - self.cum[q]) / seg
        return self.P[q] + t * (self.P[q + 1] - self.P[q]), q

    def project(self, pos, s0, window=1.5):
        best, bs = 1e18, s0
        for s in np.arange(s0, min(self.total, s0 + window) + 1e-9, 0.05):
            p, _ = self.at(s)
            d = (p[0] - pos[0]) ** 2 + (p[2] - pos[2]) ** 2 + 4.0 * (p[1] - pos[1]) ** 2
            if d < best:
                best, bs = d, s
        return bs


def aim_point(pf, pos, tgt):
    """First corner of the navmesh shortest path pos -> tgt (None if no path)."""
    import habitat_sim as hs

    sp = hs.ShortestPath()
    sp.requested_start = np.asarray(pos, dtype=np.float32)
    sp.requested_end = np.asarray(
        pf.snap_point(np.asarray(tgt, dtype=np.float32)), dtype=np.float32
    )
    if not pf.find_path(sp) or len(sp.points) < 2:
        return None
    for q in sp.points[1:]:
        q = np.asarray(q, dtype=np.float64)
        if math.hypot(q[0] - pos[0], q[2] - pos[2]) >= 0.05:
            return q
    return np.asarray(sp.points[-1], dtype=np.float64)


def rollout(sim, steps, goal, L=L_AHEAD, deadband=DEADBAND):
    import habitat_sim

    path = Path2(steps)
    agent = sim.get_agent(0)
    pf = sim.pathfinder
    geo = Geo(pf, goal)
    st = habitat_sim.AgentState()
    st.position = np.array(steps[0]["position"], dtype=np.float32)
    w, x, y, z = steps[0]["rotation_wxyz"]
    st.rotation = np.array([x, y, z, w], dtype=np.float32)
    agent.set_state(st, reset_sensors=True)
    acts, states, assoc, dists = [], [], [], []
    s_prog, best_prog, stall = 0.0, 0.0, 0
    mode, ext_iters, pf_fail = "path", 0, 0
    best_d = math.inf
    cap = int(4 * path.total / STEP) + 2 * path.n + 200
    end_reason = None
    j = 0
    n_prefix = sum(1 for st_ in steps if st_.get("src") == "prefix")
    while True:
        cur = agent.get_state()
        pos = np.array(cur.position, dtype=np.float64)
        d, gpts = geo.d(pos)
        if mode == "path":
            s_prog = path.project(pos, s_prog)
            _, j = path.at(s_prog)
            if path.total - s_prog < STEP and float(np.linalg.norm(path.P[-1] - pos)) < 0.5:
                mode = "ext"
        # A recovery session starts with a contiguous
        # prefix (src == "prefix", train False) whose last poses can already be within the terminal
        # radius; stopping there would drop the recovery segment that this session exists for.
        # The terminal rule only applies once the progress index has left the prefix.
        if terminal(d) and (mode == "ext" or j >= n_prefix):
            end_reason = "end_label"
            break
        if len(acts) >= cap:
            end_reason = "cap"
            break
        if mode == "path":
            if s_prog > best_prog + 0.05:
                best_prog, stall = s_prog, 0
            else:
                stall += 1
            tgt, _ = path.at(s_prog + L)
            aim = aim_point(pf, pos, tgt)
            if aim is None:
                pf_fail += 1
                aim = tgt
        else:  # geodesic extension to the terminal boundary
            ext_iters += 1
            if not math.isfinite(d) or len(gpts) < 2 or ext_iters > 200:
                end_reason = "ext_fail"
                break
            if d < best_d - 0.05:
                best_d, stall = d, 0
            else:
                stall += 1
            aim = None
            for q in gpts[1:]:
                if math.hypot(q[0] - pos[0], q[2] - pos[2]) >= 0.05:
                    aim = q
                    break
            if aim is None:
                aim = gpts[-1]
        if stall > 40:
            end_reason = "stall"
            break
        dx, dz = aim[0] - pos[0], aim[2] - pos[2]
        yaw = quat_yaw(cur.rotation)
        err = math.degrees(wrap_pi(math.atan2(-dx, -dz) - yaw))
        db = deadband if stall < 4 else TURN / 2  # stuck against a wall: track exactly
        if abs(err) >= db:
            k = int(round(err / TURN)) or (1 if err > 0 else -1)
            name = "turn_left" if k > 0 else "turn_right"
            lab = LEFT if k > 0 else RIGHT
            for _ in range(abs(k)):
                states.append(agent.get_state())
                assoc.append(j)
                acts.append(lab)
                dists.append(d)
                sim.step(name)
        else:
            states.append(agent.get_state())
            assoc.append(j)
            acts.append(FORWARD)
            dists.append(d)
            sim.step("move_forward")
    final = agent.get_state()
    fp = np.array(final.position, dtype=np.float64)
    d_final, _ = geo.d(fp)
    states.append(final)
    assoc.append(j)
    acts.append(STOP)
    dists.append(d_final)
    vis = np.array([s.position for s in states], dtype=np.float64)
    devs = [float(np.min(np.linalg.norm(path.P - v, axis=1))) for v in vis]
    return {
        "acts": acts,
        "states": states,
        "assoc": assoc,
        "dists": dists,
        "end_reason": end_reason,
        "d_final": d_final,
        "ext_iters": ext_iters,
        "pf_fail": pf_fail,
        "max_dev3": max(devs),
        "mean_dev3": float(np.mean(devs)),
        "s_prog_frac": float(s_prog / path.total) if path.total > 0 else 1.0,
    }


def build(steps, ro, kind, instr, video_rel, id_tag):
    """One sample per decision m whose chunk passes the recomputed progress mask; none at all for
    rollouts that did not end with the end label."""
    acts, assoc, dists = ro["acts"], ro["assoc"], ro["dists"]
    k_stop = len(acts) - 1
    n_dec = k_stop // 4 + 1
    if ro["end_reason"] != "end_label":
        return [], n_dec, 0
    samples, masked = [], 0
    for m in range(n_dec):
        a0 = 4 * m
        chunk = acts[a0 : a0 + 4]
        chunk = chunk + [STOP] * (4 - len(chunk))
        idx_after = min(a0 + 4, k_stop)
        span = range(a0, idx_after + 1)
        near = any(terminal(dists[i]) for i in span)
        d0, d1 = dists[a0], dists[idx_after]
        prog = math.isfinite(d0) and math.isfinite(d1) and d1 <= d0 + PM_DELTA
        prefix = any(steps[assoc[i]].get("src") == "prefix" for i in span if i < len(acts))
        if (near or prog) and not prefix:
            samples.append(
                {
                    "id": id_tag.format(k=m),
                    "video": video_rel,
                    "video_end_frame": m + 1,
                    "source_kind": kind,
                    "source_weight": KIND_WEIGHT_TAG[kind],
                    "conversations": [
                        {"from": "human", "value": PROMPT_TEMPLATE.format(instr)},
                        {"from": "gpt", "value": " ".join(chunk)},
                    ],
                }
            )
        else:
            masked += 1
        if chunk[0] == STOP:
            break
    return samples, n_dec, masked


def render(sim, state):
    sim.get_agent(0).set_state(state, reset_sensors=True)
    rgb = np.asarray(sim.get_sensor_observations()["rgb"], dtype=np.uint8)[..., :3]
    from PIL import Image

    return np.asarray(Image.fromarray(rgb).resize((IMG, IMG), Image.BICUBIC), dtype=np.uint8)


def write_mp4(frames, out_path):
    import imageio

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.mp4")
    with imageio.get_writer(str(tmp), fps=1, codec="libx264", quality=7, macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)
    os.replace(tmp, out_path)


def main():
    """Render converted videos and action labels from successful sessions."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", help="JSONL episodes containing steps, goal, scene and instruction"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", required=True, type=Path, help="Directory containing mp3d")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    kind_map = {
        "harness_full": "harness",
        "harness_recovery": "harness_recovery",
        "dart": "dart",
        "r2r": "r2r",
    }
    with (
        open(args.input, encoding="utf8") as src,
        (args.output / "samples.jsonl").open("x", encoding="utf8") as dst,
    ):
        sim = None
        prev = None
        try:
            for i, line in enumerate(src):
                if not line.strip():
                    continue
                ep = json.loads(line)
                scene, steps = ep["scene"], ep["steps"]
                if not scene.isalnum():
                    raise ValueError("Use a scene identifier, not a file path")
                if len(steps) < 2:
                    continue
                if prev != scene:
                    if sim is not None:
                        sim.close()
                    sim = make_sim(str(args.scenes / "mp3d" / scene / (scene + ".glb")), args.gpu)
                    prev = scene
                ro = rollout(sim, steps, ep["goal"])
                video = f"videos/{i:07}.mp4"
                samples, n, _ = build(
                    steps, ro, kind_map[ep["source"]], ep["instruction"], video, str(i) + "_{k}"
                )
                if samples:
                    write_mp4(
                        [render(sim, ro["states"][4 * j]) for j in range(n)], args.output / video
                    )
                    for sample in samples:
                        dst.write(json.dumps(sample) + "\n")
        finally:
            if sim is not None:
                sim.close()


if __name__ == "__main__":
    main()
