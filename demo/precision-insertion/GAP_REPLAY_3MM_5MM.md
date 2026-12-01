# 3 mm / 5 mm socket replay

This workflow replays only physically completed upright positions from the
1 mm campaign. It keeps the commissioned table/0/000 Robotiq grasp,
upright pose, position order, three repeats, per-trial socket measurement,
continuous MV-GoTrack, pre-insertion correction, 20 mm insertion, separate
force-limit logging, extraction, and key reset.

It does not reuse a 1 mm socket perception result as a 3/5 mm measurement.
The nominal relocation pose is shared because it is a desired fixture
location in the Franka base frame. The installed socket is measured with its
own gap-specific mesh and FoundPose representation before every trial.

## Prepared evidence

The position catalog is:

/home/hyunsu/precision_insertion_project/campaigns/replay_positions/gap1_upright_executed_positions.json

At preparation time it contains four replayable positions (12 completed
1 mm trials). The dark-frame random target with zero physical trials is not
eligible. Future fully completed random positions are appended automatically
when the 1 mm continuation service runs.

## Commands

No command below runs automatically.

    cd /home/hyunsu/precision-integrate-upright

    # File-only setup; safe before physically swapping the socket.
    bash demo/precision-insertion/run_recorded_gap_replay.sh 3 prepare
    bash demo/precision-insertion/run_recorded_gap_replay.sh 5 prepare

    # After installing one matching socket and turning on workspace lights:
    bash demo/precision-insertion/run_recorded_gap_replay.sh 3 capture-reference
    bash demo/precision-insertion/run_recorded_gap_replay.sh 3 preflight
    bash demo/precision-insertion/run_recorded_gap_replay.sh 3 run

    # Use 5 in all four commands for the 5 mm socket.
    bash demo/precision-insertion/run_recorded_gap_replay.sh 5 status

capture-reference is camera-only. preflight issues no camera or robot
motion. run is the only action that starts the physical campaign. Video is
off by default to preserve capture4 capacity; the ordinary per-phase
snapshots, poses, corrections, timing, and force-quality records remain.
Set PRECISION_REPLAY_RECORD_VIDEO=1 only when full video is wanted.

The campaign refuses to start without its gap-specific reference capture and
an all-position preflight report. This is stage ordering, not a new
perception, force, or task-success threshold.
