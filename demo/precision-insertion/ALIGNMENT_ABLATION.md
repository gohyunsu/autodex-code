# Pre-insertion alignment ablation after the Franka relocation

This experiment reuses the four upright key positions that completed the
earlier 12-trial campaign. The old and new hand-eye solutions share the same
camera/world calibration. Preparation reexpresses every old robot-frame point
with T_new_robot_from_old_robot = C2R_new @ inverse(C2R_old). It transforms the
support plane, four key positions, and the 1/3/5 mm socket targets. Original
records remain unchanged.

## Conditions

| Condition | Continuous tracking | Pre-insertion correction |
| --- | --- | --- |
| nominal_direct | none | none; insert from the nominal planned hold |
| sam_half_ellipse | none | Qwen ROI + SAM3 half-ellipse multiview endpoint, 1 mm XY / 1 degree axis convergence |

Both use the same four positions, three repeats per position, table/0/000,
Franka + Robotiq 2F-85, a fresh socket measurement per trial, disabled task
labels, and separate force-limit logging.

## Commands

Preparation and static checks do not move the robot:

    bash demo/precision-insertion/run_alignment_ablation_replay.sh 1 prepare
    bash demo/precision-insertion/run_alignment_ablation_replay.sh 1 check

After installing the socket/key and enabling the Franka daemon and FCI,
commission one physical trial:

    bash demo/precision-insertion/run_alignment_ablation_replay.sh 1 commission nominal_direct
    bash demo/precision-insertion/run_alignment_ablation_replay.sh 1 commission sam_half_ellipse

Resume either condition; the commissioned trial remains credited:

    bash demo/precision-insertion/run_alignment_ablation_replay.sh 1 run nominal_direct
    bash demo/precision-insertion/run_alignment_ablation_replay.sh 1 run sam_half_ellipse

Use both to run the conditions sequentially. Continuous video is off by
default. Set PRECISION_ABLATION_RECORD_VIDEO=1 to opt in. Four-view checkpoint
images and force-quality artifacts remain recorded.
