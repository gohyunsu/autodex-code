# Pre-insertion alignment ablation after the Franka relocation

This experiment reuses the four upright key positions that completed the
earlier 12-trial campaign. The old and new hand-eye solutions share the same
camera/world calibration. Since C2R maps robot coordinates into the common
camera/world frame, preparation reexpresses every old robot-frame point with
T_new_robot_from_old_robot = inverse(C2R_new) @ C2R_old. It transforms the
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

This fixed vertical-socket ablation explicitly uses `table_constrained_body` with the latest Franka hand--eye and the corrected support plane. The general unconstrained 6D socket mode remains available outside this launcher.

## Local-only runtime and commands

Live commission/run never reads or writes NAS. Models, FoundPose
representations, meshes, candidates, calibration, campaign state, snapshots,
timing and force records resolve below `~/precision_insertion_project` (or the
source checkout). Capture frames are transported inline; optional capture4
recordings remain on capture4 local NVMe. NAS publication is a separate
post-run operation.

Refresh the immutable local snapshot once before an experiment. This is the
only action below that reads NAS, and it stages key plus 1/3/5 mm socket
assets on the main PC's NVMe:

    bash demo/precision-insertion/run_alignment_ablation_replay.sh 1 stage-local

Preparation and static checks do not move the robot and do not access NAS:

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
default. Set `PRECISION_ABLATION_RECORD_VIDEO=1` to opt in; that recording also
stays local during the campaign. Four-view checkpoint images and force-quality
artifacts remain recorded. The launcher rejects an active runtime variable or
an absolute path embedded in launch/catalog/robot JSON if it resolves to NAS.
