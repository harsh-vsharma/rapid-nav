# Flow routing benchmark (MPI-Sintel)

This benchmark tests whether the frame router (`rapid_nav_perception/frame_route.py`) earns its accuracy. At the same
SEA-RAFT budget, it compares the router with random and fixed-schedule routing, and with an oracle that knows the
ground truth. Every variant runs on the same networks through one executor; only the routing decision differs.

## Protocol

- **Data:** the MPI-Sintel training set, clean and final passes: 23 scenes and 1041 consecutive pairs per pass. Pairs
  run in sequence order per scene, and the routing and streaming state is reset at each scene start.
- **Resolution:** 640×480 is the robot camera's size, and native 1024×436 is reported as well. Frames and ground-truth
  flow are resized bilinearly (pixel centres at half-integers, no antialiasing). The flow is then scaled by the size
  ratio. At native size each network pads its input as it needs and crops the flow back.
- **Metrics:** computed on all pixels, because Sintel training flow has no invalid mask.
  - EPE: the mean over all pixels of all pairs, which equals the mean of per-pair EPE at a fixed size.
  - Fl: error above 3 px and above 5 % of the ground-truth length.
  - EPE by ground-truth magnitude: below 10, 10–40 and above 40 px.
  - Per pair: which networks ran, and the time.
- **Gate:** 10 px of motion on more than 30 % of the pixels, sampled every 4 px, at 640×480. Thresholds scale with the
  width, so 16 px at 1024.
- **Networks:**

  | network | checkpoint | not trained on Sintel |
  |---|---|---|
  | FlowNetS | `flownets_EPE1.951.pth.tar` (FlowNetPytorch, FlyingChairs; sha256 `d98505dc…447d`) | yes |
  | SEA-RAFT-S | `Tartan-C-T432x960-S` (sha256 `494a520b…3951`) | yes |
  | RAFT-Small | torchvision `C_T_V2` (sha256 `01064c6d…0e27`) | yes |

- **Timing:**
  - GPU: fp32 with TF32 off, batch 1, the device synchronised around each pair. The router's gate cost is included.
    The first 10 pairs warm up every network and are not counted.
  - CPU: 8 threads, measured on the timing subset `alley_2, ambush_5, bandage_1, cave_4, market_2, temple_2`
    (294 pairs, clean, 640×480).
  - Accuracy always comes from the GPU run of every pair. CPU and GPU flows agree to within 1.3e-5 px (`agree.py`).

## Variants

| id | variant |
|---|---|
| V1 | FlowNetS on every pair |
| V2 | SEA-RAFT-S on every pair, cold (4 iterations, no warm start) |
| V3 | SEA-RAFT-S streaming on every pair (warm start, 2 iterations, 4 on the first pair) |
| V4 | RAFT-Small on every pair (12 iterations) |
| V5 | NeuFlow v2 (not run: no checkpoint confirmed free of Sintel training) |
| V6 | the router, default settings (recheck gate) |
| V7k2–4 | keyframe schedule: SEA-RAFT on every k-th pair, FlowNetS otherwise |
| V8s0–19 | random routing at V6's SEA-RAFT share per scene, 20 seeds |
| V9m | oracle at V6's share: SEA-RAFT on the pairs where FlowNetS loses most to it |
| V9u | oracle, unconstrained: SEA-RAFT wherever it beats FlowNetS |
| V10 | gate sweep: 5, 7.5, 10, 15 and 20 px × 0.1, 0.2, 0.3 and 0.5 |
| V11a–c | ablations: gate on the previous pair's flow (no recheck); gate on the current FlowNetS flow with cold SEA-RAFT (no stream); router with a stream that never warm-starts |

- **Schedules:** V7, V8 and V9 run SEA-RAFT through the stream. Consecutive SEA-RAFT pairs warm-start exactly as in the
  router.
- **Oracle selection:** V9's choice of pairs uses ground truth, from the per-pair EPE of V1 and V2. The chosen
  schedule is then executed, so its flows and costs are real, but the decision itself is an idealisation.

## Running it

The commands run from the repository root. They need PyTorch, torchvision, numpy and Pillow, plus matplotlib for
`report.py`.

```bash
python bench/flow/run.py --sintel <sintel root> --pass clean --res 640x480 --variants all \
    --device cuda --flownets <flownets_EPE1.951.pth.tar> --searaft <Tartan-C-T432x960-S.safetensors> \
    --raft <raft_small_C_T_V2-01064c6d.pth> --out experiments/flow_bench/gpu_clean_640x480
python bench/flow/run.py ... --pass final --out experiments/flow_bench/gpu_final_640x480
python bench/flow/run.py ... --res native --out experiments/flow_bench/gpu_clean_native   # and final
python bench/flow/run.py ... --scenes timing --device cpu --threads 8 \
    --variants V1,V2,V3,V4,V6,V7,V8s0,V9,V10,V11 --out experiments/flow_bench/cpu_timing
python bench/flow/agree.py --sintel <sintel root> --pairs 20 --flownets ... --raft ... --out agree.json
python bench/flow/report.py --runs experiments/flow_bench
```

- **Outputs:**
  - Each run folder holds `per_pair.csv` (one row per variant and pair), `summary.json` (aggregates per variant) and
    `run.json` (settings, library versions, hardware, checkpoint SHA-256).
  - `report.py` writes `table_main.tex`, `table_main_native.tex`, `table_ablation.tex`, `pareto.pdf`,
    `share_vs_epe.pdf` and `summary_all.json`.
- **Speed:** on a workstation with an RTX A5000, one pass at one resolution with every variant takes about 30 minutes.
  The CPU timing run takes about 40 minutes on 8 threads of an AMD EPYC 7313.
- **Tests:** the routing logic is tested with stub networks, without PyTorch:

```bash
python -m pytest bench/flow -q
```

## Reproducibility

- **CPU runs** are deterministic. The same setting run twice gives identical flows.
- **GPU runs** of streaming SEA-RAFT are not bit-exact: the warm start splats the previous flow with `scatter_add_`,
  whose CUDA atomics add in no fixed order. The feedback through the stream then amplifies these float-level
  differences on hard pairs.
- **Size of the effect:** two identical router settings in the same run route every pair the same way, and their
  aggregate EPE differs by at most 0.04 px. That is below the random-routing seed spread, 0.04–0.09 px.
