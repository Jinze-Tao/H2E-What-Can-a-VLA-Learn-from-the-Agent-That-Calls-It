<p align="center"><img src="docs/mark.svg" alt="An agent teacher and its VLA student" width="104"></p>

<h1 align="center"><a href="https://jinze-tao.github.io/H2E-What-Can-a-VLA-Learn-from-the-Agent-That-Calls-It/">H2E: What Can a VLA Learn from the Agent That Calls It?</a></h1>
<p align="center"><strong>Task-Level Experience Distillation for Embodied Navigation</strong><br>
Harness-to-Executor (H2E)</p>

<p align="center"><a href="https://github.com/Jinze-Tao">Jinze Tao</a> · Yuxiao Han · Kangkang Dong · Yancong Wei · Xiaojun Zhu · Bokui Chen · Houde Liu</p>

<p align="center"><img src="docs/assets/tsinghua.svg" alt="" width="48"><br>
<strong>Tsinghua University</strong><br>
Tsinghua Shenzhen International Graduate School</p>

<p align="center"><a href="https://jinze-tao.github.io/H2E-What-Can-a-VLA-Learn-from-the-Agent-That-Calls-It/"><strong>Project page</strong></a>　·　<a href="https://arxiv.org/abs/2611.16246">Paper</a>　·　<a href="https://jinze-tao.github.io/H2E-What-Can-a-VLA-Learn-from-the-Agent-That-Calls-It/#player">Interactive demos</a>　·　<a href="https://github.com/Jinze-Tao/H2E-What-Can-a-VLA-Learn-from-the-Agent-That-Calls-It/releases/download/v1.0.0/H2E-NavGPT3-8B.zip">Model weights</a></p>

<p align="center"><a href="https://jinze-tao.github.io/H2E-What-Can-a-VLA-Learn-from-the-Agent-That-Calls-It/#player"><img width="548" src="docs/assets/home.webp" alt="A navigation robot sets out to find a blue armchair. Open the project page for recorded routes."></a></p>

**Cross-benchmark generalization. Two SOTA results.** H2E trains a vision-language-action model on successful sessions of an LLM agent. The VLA learns from both its own moves and the planner’s corrections. It then navigates on its own, with **zero planner tokens**.

| Val-unseen | Episodes | Base SR | H2E · round 1 | H2E · round 2 |
|---|---:|---:|---:|---:|
| REVERIE-CE | 3,189 | 35.0% | 44.9% | **50.6%** |
| NavRAG-CE | 6,932 | 21.3% | 31.8% | **32.4%** |

H2E teaches a VLA to reach goals, stop on arrival and recover from wrong turns. **H2E transfers all three skills from REVERIE-CE to NavRAG-CE without further training.** It improves success rates over the base VLA in all 11 unseen NavRAG-CE scenes and sets a new state of the art on both benchmarks. [Explore the results](https://jinze-tao.github.io/H2E-What-Can-a-VLA-Learn-from-the-Agent-That-Calls-It/#results) for path efficiency, navigation error and the gains on Uni-NaVid.

In a separate comparison on 100 held-out episodes, a VLA distilled from 63 sessions achieves 57% success versus its teacher’s 53%. Median episode time falls from 423 to 114 seconds, a **3.7× speedup**.

## Try the method on a CPU

From the repository root, use a Python environment with NumPy.

```bash
python -m pip install -e .
python -m h2e.demo
python -m unittest discover -s tests -v
```

The demo generates a straight corridor with mixed planner and VLA moves. It produces 14 observations from 13 path nodes. The two final targets share node 12. At inference, two consecutive near-stationary predictions trigger a stop.

## Run the released policy

Install [NavGPT-3](https://github.com/metacognitionai/NavGPT-3) and obtain [NavGPT3-8B](https://huggingface.co/Metacognition-AI/NavGPT3-8B) from the original provider. Keep the entire base checkpoint together. Use the H2E adapter **once**, directly on the base model.

```bash
python -m pip install -e '.[model]'
curl -fL -o H2E-NavGPT3-8B.zip https://github.com/Jinze-Tao/H2E-What-Can-a-VLA-Learn-from-the-Agent-That-Calls-It/releases/download/v1.0.0/H2E-NavGPT3-8B.zip
python -m zipfile -e H2E-NavGPT3-8B.zip checkpoints
export BASE=/path/to/NavGPT3-8B
export ADAPTER=checkpoints/H2E-NavGPT3-8B
python -m h2e.infer --base "$BASE" --adapter "$ADAPTER" --probe
```

The probe exercises the full network with blank observations. For a real observation, replace `--probe` with `--views front.png right.png back.png left.png --instruction "Find the armchair by the fireplace."` The output contains eight cumulative waypoints in the robot frame. Use the [evaluation loop](h2e/evaluate.py) to retain history and apply the stopping rule.

[Checkpoint contents, checksums and evaluation](guide/inference.md) · [Training with your own sessions](guide/training.md)

## What is included

| Component | Entry point |
|---|---|
| Session reconstruction, task-level labels, progress masking and end labels | [sessions.py](h2e/sessions.py) · [waypoints.py](h2e/waypoints.py) |
| Four-view rendering and navigation geometry | [simulator.py](h2e/simulator.py) · [geodesic.py](h2e/geodesic.py) |
| Two rounds of distributed LoRA and action-head training | [run.sh](training/run.sh) · [train.py](h2e/train.py) |
| Closed-loop waypoint evaluation and metric aggregation | [evaluate.py](h2e/evaluate.py) |
| Conversion to Uni-NaVid action blocks and observation videos | [uninavid.py](h2e/uninavid.py) |

The weight release contains the **final NavGPT LoRA and inference action head**. Training sessions, images, benchmark files, raw logs, the first-round weights and Uni-NaVid weights are excluded. Training requires your own data. The website includes selected evaluation visualizations.

## Citation

```bibtex
@misc{tao2026h2e,
  title = {What Can a {VLA} Learn from the Agent That Calls It?
           Task-Level Experience Distillation for Embodied Navigation},
  author = {Jinze Tao and Yuxiao Han and Kangkang Dong and Yancong Wei
            and Xiaojun Zhu and Bokui Chen and Houde Liu},
  year = {2026},
  eprint = {2611.16246},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2611.16246}
}
```

## License and attribution

H2E source code is released under [Apache-2.0](LICENSE). The NavGPT weight bundle includes its own AGPL-3.0 license and upstream notices. See [NOTICE](NOTICE) for the research visualizations, paper, fonts and third-party materials. Our navigation experiments use [Matterport3D](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf) for academic research.
