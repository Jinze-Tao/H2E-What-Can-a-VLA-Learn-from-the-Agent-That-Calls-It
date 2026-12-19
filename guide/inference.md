# Model and evaluation

## Weight bundle

[Download H2E-NavGPT3-8B.zip](https://github.com/Jinze-Tao/H2E-What-Can-a-VLA-Learn-from-the-Agent-That-Calls-It/releases/download/v1.0.0/H2E-NavGPT3-8B.zip). Verify the archive before extraction.

```bash
echo "e51d79055c2cc1f6038ccef8c11a29c40efdabbdd6a0f278665ecd268528d42c  H2E-NavGPT3-8B.zip" | shasum -a 256 -c -
python -m zipfile -e H2E-NavGPT3-8B.zip checkpoints
(cd checkpoints/H2E-NavGPT3-8B && shasum -a 256 -c SHA256SUMS)
```

The final student combines a rank-16 LoRA adapter with a fully trained action head. Load both files from the same directory. The public adapter configuration points to the [base model ID](https://huggingface.co/Metacognition-AI/NavGPT3-8B). The two tensor files are unchanged from evaluation.

| File | Role |
|---|---|
| `adapter_model.safetensors` | LoRA updates to attention and feed-forward projections |
| `adapter_config.json` | PEFT configuration, rank 16 and alpha 32 |
| `action_head.safetensors` | Inference head in bfloat16 |

Use the [NavGPT-3 implementation](https://github.com/metacognitionai/NavGPT-3) on the Python module path. In a clean model environment, install the model dependencies from the repository root with `python -m pip install -e '.[model]'`. The training runs used PyTorch 2.6.0 with CUDA 12.4, Transformers 5.18.0 and PEFT 0.21.2. Select a compatible PyTorch and torchvision build for your hardware. The probe can also run with `--device cpu` if the machine has enough RAM for the 8B model.

## Four-view policy

Use 512 × 512 RGB images from a camera height of 1.25 m with a 120° horizontal field of view. The input order is **front, right, back, left**. Start a new history for every episode.

```python
from h2e.evaluate import Controller, load_policy
from h2e.runtime import load_frame

policy = load_policy("NavGPT3-8B", "checkpoints/H2E-NavGPT3-8B")
policy.reset()
controller = Controller()
images = [load_frame(view + ".png") for view in ("front", "right", "back", "left")]
waypoints = policy.act(images, "Find the armchair by the fireplace.")
command = controller.step(waypoints)
```

Each prediction has eight cumulative (forward metres, left metres, counterclockwise radians) waypoints. The controller executes the second waypoint. It returns `None` to stop after two consecutive predictions whose last waypoint has displacement below 0.25 m and absolute yaw below 30°. A low-motion prediction on its own does not stop the policy. The default uses the unmerged adapter, as in the experiments. Use `--merge` for a separate merged inference configuration.

## Closed-loop evaluation

Use a licensed copy of the scenes, their navigation meshes, a compatible episode file, and the matching ground-truth file. The simulator uses NavGPT-3’s `R2RCEEnv` interface. Follow the upstream [dataset setup](https://github.com/metacognitionai/NavGPT-3/blob/main/docs/DATASETS.md). Both Python environments must import `navgpt` and `h2e`. The simulator process needs Habitat-Sim, NumPy and numpy-quaternion. The optional local pipe bridge supports separate Python environments on POSIX systems. Omit `--sim-python` if the installations share one environment.

```bash
python -m h2e.evaluate run --base "$BASE" --adapter "$ADAPTER" \
    --sim-python "$SIM_PYTHON" --scenes "$SCENES" \
    --episodes "$EPISODES" --gt "$GROUND_TRUTH" \
    --start 0 --count 1 --output first.jsonl
python -m h2e.evaluate summarize first.jsonl
```

Use a fresh output path. Omit `--count` for the remainder of the split. Omit `--adapter` to run the base policy. The controller gets RGB and the instruction. Habitat uses the scene geometry for scoring and movement. No planner is called.

Each episode has a 500-step limit and a 2,400-second time budget. The local runner checks elapsed time between calls. It cannot interrupt a model call that has stalled. A successful stop needs a final geodesic distance of at most 3 m. An oracle success needs only a visit to that region. SR, OSR and SPL are averaged over all episodes and shown as percentages. Mean navigation error uses finite final distances in metres.

The public runner consolidates the policy and scoring logic for local use. Device speed, simulator builds, rendering and history sampling can affect rollouts. The paper reports the original distributed evaluation. The project does not include its episode files.
