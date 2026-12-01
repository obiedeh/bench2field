# Bench2Field

**The detector fits the robot's frame; the frame doesn't.** On the rover's Jetson Orin NX, YOLOX-s in FP32 answers in **26.9 ms** at the camera's real 26 Hz, inside the 33.3 ms deadline. The whole frame around it, decode to detections, takes **47.8 ms** at the board's default clocks. A benchmark that times the model alone says GO; at default clocks the robot would drop one frame in eight.

**Corrected 2026-11-14:** the original figure was measured at default clocks; see the retest below.

**Retest, 2026-11-11:** with the board's clocks pinned at maximum (`jetson_clocks`, which raises the CPU, GPU and memory clocks together) the same frame takes **21.1 to 21.5 ms** at p95 on the Orin NX, inside the 33.3 ms deadline. At default clocks the GPU sat mostly at 408 of 1,173 MHz and the retest reproduced the original figure (48.6 to 49.3 ms). Pinning cost about 60% more board power at 30 frames per second (8.9 W to 14.5 W). On the Jetson AGX Thor the frame went from about 14 ms to about 7 ms, and board power at 30 frames per second was 24.9 to 25.0 W at default clocks against 28.5 to 29.7 W pinned. Limits: saved image files, not the live camera with the rover's stack running; the three clocks were pinned together, not separated; one test session per board. The same session did not reproduce the thread-spinning frame spikes reported in phase 1. Records and method: [clock and thread-spinning retest](case_studies/01_perception_detector/runs/clock_retest_20261111/README.md).

![Model alone versus the full frame on the RTX 5090, the Jetson AGX Thor and the rover's Jetson Orin NX, against the 33.3 ms deadline](case_studies/01_perception_detector/report/headline.svg)

Bench2Field measures how much of a model optimization survives contact with the robot, and why. v1 measures and diagnoses; v2 (phases 2 to 5 of the case study) will optimize and close the gap.

An EmbodiedEdge project. Apache-2.0.

## What it measures

- **Latency the way a robot sees it**: frames arrive at a fixed rate whether or not the last one is done, and a frame is late relative to when it arrived. Every tier is run at the rate the robot's camera actually delivers, because the same model is 2.6x slower at 26 Hz than at 100 Hz on a Jetson once the GPU drops its clocks between frames.
- **The whole frame, not just the model**: decode, preprocess, copies, inference and postprocess, timed per stage on the same frames on every board.
- **Field retention**: of the speedup an optimization shows on the bench, how much is left on the robot, and where the rest went (thermal, CPU contention, memory bandwidth, GPU sharing).
- **Verdicts** against a budget written before testing: loop deadline, miss rate, power, temperature, accuracy.

Every number comes from a committed run file; `b2f report` builds the page from those files and nothing else.

## The boards

| | role | what it is |
|---|---|---|
| RTX 5090 | bench | development machine; TensorRT and Nsight |
| Jetson AGX Thor | bench | the edge target for the optimization work |
| Jetson Orin NX | field | the rover's own computer, with its SLAM stack and camera |

One report schema across all three, so results compare directly.

## Read the results

- [Case study 01 findings](case_studies/01_perception_detector/PHASE1_FINDINGS.md): what phase 1 measured and what it means.
- [The report](https://obiedeh.github.io/bench2field/case_studies/01_perception_detector/report/index.html): every chart, from the committed runs. GitHub shows an HTML file in a repository as source, so the link goes to the same file served as a page; the file itself is `case_studies/01_perception_detector/report/index.html` and works offline.
- [Case study 02](case_studies/02_alpamayo_av_reasoning/README.md): Alpamayo 1, NVIDIA's 10B driving-reasoning model, measured and profiled on the RTX 5090 and the Jetson AGX Thor.
- [Case study 03](case_studies/03_deepstream_orin/README.md): DeepStream 7.1 on the rover's Jetson Orin NX, YOLOv8n in TensorRT fp16, from the rover's camera and a recorded clip.
- [Case study 04](case_studies/04_isaac_ros/README.md): Isaac ROS 4.5 object detection in a container, measured on the RTX 5090 as a lower bound; the Jetson AGX Thor run is still to come.
- [Case study 05](case_studies/05_cosmos_predict/README.md): Cosmos Predict 2.5, the cost of one video forecast on the 5090 (773.9 s, 30.9 GiB peak), and what admission on the Thor's unified memory revealed.
- [Case study 06](case_studies/06_alpamayo2_edge/README.md): Alpamayo 2 Edge, the 2B-class student, on the 5090 and the Thor in PyTorch: as shipped, with NVIDIA's acceleration, vision reuse on a 10 Hz stream, five steps and FP8; the Thor stream at 0.331 s median, 0.544 s p95.
- [Case study 07](case_studies/07_alpamayo2_edge_edgellm/README.md): Alpamayo 2 Edge with NVIDIA's TensorRT Edge-LLM recipe on the Jetson AGX Thor: FP8 engines at 367 ms median and 427 ms p95 per decision (one candidate, nine clips), NVFP4 W4A16 slower on this stack, trajectories checked across builds, seven issues with fixes. [The report](https://obiedeh.github.io/bench2field/case_studies/07_alpamayo2_edge_edgellm/report/index.html): every chart, from the committed runs.
- [Case study 08](case_studies/08_newton_warp/README.md): Newton and Warp. Isaac Lab 3.0 Lift-Franka throughput on Newton, OV PhysX and Isaac Sim PhysX on the RTX 5090, set beside NVIDIA's reference numbers; a hand-written Warp reward kernel timed against PyTorch on the 5090 and the Jetson AGX Thor; Newton's MPM granular scene on both machines; full training runs and a 3 by 3 policy transfer matrix.
- [Case study 09](case_studies/09_single_node_slurm/README.md): seeded evaluation sweeps as SLURM job arrays on one workstation (single-node SLURM, not a shared cluster): checkpointed tasks killed and requeued mid-run resume to bit-identical results; requeue costs about 2.5 minutes, mostly SLURM's own hold.
- [Methodology](docs/METHODOLOGY.md): the rules every result follows.
- [Changelog](CHANGELOG.md): what changed in each release and what is still unreleased.

## Run one baseline yourself

Needs Python 3.10+ and an NVIDIA GPU. On a Jetson, use its own ONNX Runtime wheel (see `bringup/README.md` for which one worked on each board).

```bash
git clone https://github.com/obiedeh/bench2field.git && cd bench2field
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,tools,nvml]"
.venv/bin/pip install "onnxruntime-gpu[cuda,cudnn]==1.30.0" "tensorrt-cu13==10.16.1.11"   # discrete NVIDIA GPU, CUDA 13 driver; this pair is validated, TensorRT 11 does not load
.venv/bin/pytest                                                   # hardware tests skip where hardware is missing

# the detector used in case study 01: PyTorch first (large download), then YOLOX built against it, then the export
# (downloads the YOLOX-s checkpoint, ~70 MB)
.venv/bin/pip install -r case_studies/01_perception_detector/requirements-export.txt --extra-index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install --no-deps --no-build-isolation "yolox @ git+https://github.com/Megvii-BaseDetection/YOLOX.git@6ddff4824372906469a7fae2dc3206c7aa4bbaee"
.venv/bin/python case_studies/01_perception_detector/export_yolox.py s
git checkout -- case_studies/01_perception_detector/exports.json   # the export rewrites this provenance file; keep the committed one

# one tier at the rover's camera rate, 60 s, TensorRT fp32, threads not spin-waiting
.venv/bin/b2f run models/yolox_s.onnx --name yolox-s --provider tensorrt --precision fp32 --tiers 26 --no-spin --out runs/my_first.json

# the report for case study 01, from its committed runs
.venv/bin/b2f report case_studies/01_perception_detector --out /tmp/report.html
```

If your shell has ROS 2 sourced, prefix every command with `env -u PYTHONPATH`: ROS's `PYTHONPATH` takes precedence over the venv.

Other commands: `b2f sweep` (repeats of several variants, alternated, one process per run), `b2f record-load` (a field-load profile on the robot), `b2f retention`, `b2f attribute`, `b2f validity`, `b2f verdict`. `b2f --help` lists them.

## Status

**v1.0: measure and diagnose.** Bring-up on three boards with real-hardware fixtures, the run contract, repeats and sweeps, the end-to-end profiler, the report, and case study 01 phase 1: FP32 baselines and the full-frame profile on all three boards. Since then: the FP32 baseline's accuracy on a 500-image COCO val2017 subset (person AP 0.796, identical on the CUDA and TensorRT providers) and case studies 02 to 05 on other workloads.

**v2: optimize and close the gap.** Case study 01 phases 2 to 5: the FP16 / INT8 / 2:4-sparsity / distillation ladder with accuracy at every step, a fused preprocessing CUDA kernel with a HIP port, Nsight and MIGraphX runs, and the field-load replay and gap attribution on the rover. Plan in `case_studies/01_perception_detector/PLAN.md`.

## Related work

[ros2_benchmark](https://github.com/NVIDIA-ISAAC-ROS/ros2_benchmark) measures ROS 2 graphs as they are; [RobotPerf](https://arxiv.org/abs/2309.09212) is a vendor-neutral suite across ROS 2 pipelines; [Beyond Benchmarks](https://arxiv.org/abs/2606.17241) reports a 20 to 30% drop from static benchmark to streaming deployment on an Orin Nano. Bench2Field asks a narrower question: whether a specific optimization's gain survives deployment, how much of it, and what took the rest.
