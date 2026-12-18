# Train H2E on your own data

The training pipeline starts with **successful agent sessions**. You supply the agent runs, geodesic demonstrations, route-following examples and licensed scenes. The paper’s collection infrastructure and data are outside this release.

## Session format

Provide one JSON object per line. The simplest way to inspect the schema is to run the following example, which generates a synthetic corridor.

```bash
python -c 'import json; from h2e.demo import synthetic; print(json.dumps(synthetic(), indent=2))'
```

| Field | Meaning |
|---|---|
| `scene` | MP3D scene identifier without a path |
| `episode_id`, `session_id` | Episode and individual rollout identifiers |
| `instruction` | The original task instruction |
| `goal` | World-space navigation goal in metres |
| `success.gt` | True only for a successful stop |
| `events` | Time-ordered list of observations, movements and resets |
| `hard_state.hs_id` | Identifier shared by successful attempts from the same recovery start |

For each `act` or `pose` event provide `position` as world XYZ and `rotation_wxyz` as a unit quaternion. Use `act` at VLA decisions and intermediate `pose` events for executed planner motions. Habitat is Y-up with local forward along negative Z. To include earlier student history for round two, prepend the observed poses as `vla_observe` events with `phase` set to `prefix`. A `reset` event starts a new visual history. Recovery prefixes never receive a training loss.

The converter preserves turns in place, follows the agent path, and uses a geodesic tail when a successful stop falls outside the smaller training region. End labels use a 1 m radius with 5 cm tolerance. A final isolated zero target repeats at the same node. Over the next eight path nodes a sample is retained if the window contains an end node or its final distance is at most 0.25 m greater than the starting distance. Masked observations remain available as history.

## Build training examples

In an environment with Habitat-Sim and navigation meshes, set `SCENES` to the parent of `mp3d/`. Use `python -m pip install -e '.[frames]'` for the image and video helpers. Keep your data outside the checkout.

```bash
python -m h2e.sessions "$DATA/successes.jsonl" "$DATA/labels.jsonl" --scenes "$SCENES"
python -m h2e.simulator "$DATA/labels.jsonl" "$DATA/original" --scenes "$SCENES"
```

The second command writes `episodes.jsonl` and lossless four-view frames. Repeat for recovery sessions with separate paths. For DART and R2R-CE, provide prepared episodes in the same training schema. Each row needs `episode_id`, `instruction`, and `steps`. Every step carries `frames` with front, right, back and left file paths relative to the episode file. Set `train` to false for history-only frames. A supervised step needs an 8 × 3 normalized `label` or an 8 × 3 `label_metric` in metres and radians.

Copy [round1.json](../training/round1.json) and [round2.json](../training/round2.json) to a working directory. Edit each source’s `files` list to point to your prepared episode files. Paths resolve from the configuration file. The names in the examples are placeholders.

## Two rounds

Use the model environment described in [inference.md](inference.md). Launch from the repository root with CUDA and NCCL. The effective batch of 16 must be divisible by the number of processes.

```bash
export BASE=/path/to/NavGPT3-8B
export CONFIG_DIR=/path/to/your/configs
export RUNS=/path/to/new/output
export GPUS=4
bash training/run.sh 1
```

Round one mixes original sessions, DART and R2R examples with sampling probabilities 0.60, 0.25 and 0.15. The paper used 2,395 successful sessions from 57 training scenes. It ran 9,000 updates with 540 warm-up steps on four NVIDIA L40 GPUs in about 28 hours. The vision encoder stays frozen. LoRA parameters and the action head use learning rates of 0.0001 and 0.00002.

Run the first student in training scenes and collect successful agent recoveries from its failures. Keep the recovery-start identifiers consistent across attempts. Render them and set the recovery source in your round-two configuration.

```bash
bash training/run.sh 2
```

Round two loads the first round’s LoRA tensors and full-precision action head, resets the optimizer and runs 3,000 updates with 180 warm-up steps. The mixture is 0.30 recovery, 0.30 original, 0.25 DART and 0.15 R2R. The recovery sampler picks a state, a successful attempt, then a labelled step. The example configuration uses one recovery pool. To preserve separate shard weights, add one state source per shard and split the recovery weight proportionally. The paper used 435 successful recovery sessions. Evaluate the final checkpoint of each round.

## Uni-NaVid conversion

```bash
python -m h2e.uninavid "$DATA/labels.jsonl" "$DATA/discrete" --scenes "$SCENES"
```

The converter runs a closed-loop controller with 0.25 m forward moves and 30° turns. It aims 1 m ahead along the recorded route. It renders a forward camera before each block of four actions and pads the last block with stop tokens. The mask is recomputed on the resulting trajectory. Only conversions that reach the end region contribute samples. Each sample’s `video_end_frame` restricts its history. The converter outputs `samples.jsonl` and videos for your own training pipeline.
