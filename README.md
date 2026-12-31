# POSE_Video_DCPose

**PAI-SG Phase 11 `DCPose` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| DCPose | `perception.pose_keypoint` | supervised | from_scratch, S budget | pass | 0.998 | 8 / 8 |

## Method

Heat maps of three frames are merged, combined with their differences and corrected at four dilations (plain dilated convolutions instead of deformable ones). The middle frame is partly occluded. Reference: the mean pose; minimum = reference + 0.20.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Liu et al., Deep dual consecutive network for human pose estimation, CVPR 2021

## Results

Data: synthetic articulated figures, three frames of 128x96, linear motion; 1,024 fixed test clips.

Value: PCK@0.1 (joint within 10 % of the figure height).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `pp_dcpose` | 0.998 | 0.612 | 0.812 | 1.868 -> 0.052 | pass |
| 778 | `pp_dcpose_s778` | 0.998 | 0.609 | 0.809 | 1.913 -> 0.055 | pass |
| 779 | `pp_dcpose_s779` | 0.999 | 0.611 | 0.811 | 2.031 -> 0.051 | pass |
| 780 | `pp_dcpose_s780` | 0.999 | 0.610 | 0.810 | 1.991 -> 0.052 | pass |
| 781 | `pp_dcpose_s781` | 0.999 | 0.610 | 0.810 | 1.834 -> 0.048 | pass |
| 782 | `pp_dcpose_s782` | 0.997 | 0.612 | 0.812 | 1.628 -> 0.047 | pass |
| 783 | `pp_dcpose_s783` | 0.999 | 0.611 | 0.811 | 1.925 -> 0.047 | pass |
| 784 | `pp_dcpose_s784` | 0.999 | 0.611 | 0.811 | 1.966 -> 0.056 | pass |

All 8 finished seeds: mean 0.999, range 0.997 - 0.999 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 2555303 |
| bs | 24 |
| simple_reference | 0.6122 |
| train_min | 5.4 |
| peak_vram_gb | 0.75 |

</details>

Synthetic data only: this says nothing about accuracy on real images or on COCO, BOP or hand benchmarks.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `pp_dcpose_model.pth` (10.3 MB), SHA-256 `a6b6754058ea77115273975f5316db5d1a4b303846f59b91b7f38bffe5cf5bef`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_pose2.py --model dcpose --name pp_dcpose
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
