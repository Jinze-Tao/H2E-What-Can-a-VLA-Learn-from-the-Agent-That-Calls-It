"""Habitat cameras for training frames and independent closed-loop evaluation."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

CONFIG = dict(
    max_steps=500,
    success_distance=3.0,
    camera_height=1.25,
    step_size_m=0.25,
    turn_angle_deg=15.0,
    allow_sliding=True,
    rgb_size=512,
    pano_size=512,
    pano_hfov=120.0,
)


def camera(hs, name, yaw, size, fov, height, depth=False):
    spec = hs.CameraSensorSpec() if hasattr(hs, "CameraSensorSpec") else hs.SensorSpec()
    spec.uuid = name
    spec.sensor_type = hs.SensorType.DEPTH if depth else hs.SensorType.COLOR
    spec.resolution = [size, size]
    spec.position = [0.0, height, 0.0]
    spec.orientation = [0.0, yaw, 0.0]
    if hasattr(spec, "hfov"):
        spec.hfov = float(fov)
    else:
        spec.parameters["hfov"] = str(fov)
    return spec


def open_scene(scene, cfg, evaluation=False):
    import habitat_sim as hs

    mesh = Path(scene).with_suffix(".navmesh")
    if not mesh.is_file():
        raise FileNotFoundError(mesh)
    simulator = hs.SimulatorConfiguration()
    simulator.scene_id = str(scene)
    simulator.gpu_device_id = int(os.environ.get("NAVGPT_GPU_DEVICE_ID", "0"))
    simulator.allow_sliding = cfg["allow_sliding"]
    agent = hs.agent.AgentConfiguration()
    sensors = []
    if evaluation:
        sensors.append(camera(hs, "rgb", 0.0, cfg["rgb_size"], cfg["hfov"], cfg["camera_height"]))
    for i in range(4):
        for name in ("rgb", "depth") if evaluation else ("rgb",):
            sensors.append(
                camera(
                    hs,
                    f"pano_{name}_{i}",
                    i * math.pi / 2,
                    cfg["pano_size"],
                    cfg["pano_hfov"],
                    cfg["camera_height"],
                    name == "depth",
                )
            )
    agent.sensor_specifications = sensors
    agent.action_space = {
        name: hs.agent.ActionSpec(
            name,
            hs.agent.ActuationSpec(
                amount=cfg["step_size_m"] if name == "move_forward" else cfg["turn_angle_deg"]
            ),
        )
        for name in ("move_forward", "turn_left", "turn_right")
    }
    sim = hs.Simulator(hs.Configuration(simulator, [agent]))
    sim.pathfinder.load_nav_mesh(str(mesh))
    if not sim.pathfinder.is_loaded:
        sim.close()
        raise RuntimeError(f"Cannot load {mesh}")
    sim.seed(cfg.get("seed", 42))
    return sim


def evaluation_env(scenes, episodes, gt):
    from navgpt.environment.r2r import R2RCEEnv

    class EvaluationEnv(R2RCEEnv):
        # Keep the upstream metrics, pose convention and fallback actions.
        # Only the sensor factory changes for the newer Habitat camera API.
        def _open_scene(self, scene_path):
            if self._scene_path == scene_path and self._sim is not None:
                return
            self._close_scene()
            self._sim = open_scene(scene_path, self.config, evaluation=True)
            self._pathfinder = self._sim.pathfinder
            self._scene_path = scene_path

    return EvaluationEnv(
        scene_root=str(scenes), episodes_file=str(episodes), gt_file=str(gt), config=CONFIG
    )


def frames(sim, step):
    import habitat_sim as hs
    import quaternion  # noqa: F401

    pose = hs.AgentState()
    pose.position = np.asarray(step["position"], dtype=np.float32)
    pose.rotation = np.quaternion(*step["rotation_wxyz"])
    sim.get_agent(0).set_state(pose, reset_sensors=True)
    sens = sim.get_sensor_observations()
    return {
        name: sens[f"pano_rgb_{i}"][..., :3].copy()
        for i, name in enumerate(("front", "left", "back", "right"))
    }


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description="Render four lossless RGB views per history step")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sim, scene = None, None
    try:
        with args.input.open() as src, (args.output / "episodes.jsonl").open("x") as dst:
            for i, line in enumerate(src):
                if not line.strip():
                    continue
                ep = json.loads(line)
                if not ep["scene"].isalnum():
                    raise ValueError("Use an MP3D scene identifier")
                if ep["scene"] != scene:
                    if sim is not None:
                        sim.close()
                    scene = ep["scene"]
                    sim = open_scene(args.scenes / "mp3d" / scene / (scene + ".glb"), CONFIG)
                folder = args.output / f"{i:06}"
                folder.mkdir()
                for j, st in enumerate(ep["steps"]):
                    st["frames"] = {}
                    for key, image in frames(sim, st).items():
                        f = folder / f"{j:05}-{key}.webp"
                        Image.fromarray(image).save(f, lossless=True, method=2)
                        st["frames"][key] = f.relative_to(args.output).as_posix()
                    st["render"] = False
                dst.write(json.dumps(ep) + "\n")
    finally:
        if sim is not None:
            sim.close()


if __name__ == "__main__":
    main()
