# Give Astra a Franka task in MuJoCo

This entry point opens a paper-sample bench with two samples, printed supplier bands and loose covers. Give a fresh Astra agent a task in ordinary language. The repository's Panda assets and an authenticated local Codex CLI with access to `gpt-6.2-astra` are required.

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python -m visual_prefs.cartesian_pilot control \
  runs/my-paper-task --task "Place the two plain strips over the two supplier labels so both names are hidden."
```

Use a fresh output directory for each instruction. Set `--seed` to vary the bench layout. The initial pose, coordinate convention, workspace and gripper limits are part of the robot interface. Coordinates are in millimetres and angles are in degrees. Astra chooses absolute x, y, z, roll, pitch, yaw and jaw aperture. The reference orientation faces downward. A numeric batch can contain up to twelve setpoints. After each batch Astra receives a new overhead image with a calibrated grid, a new oblique image, its measured pose and its numeric action history. An empty batch with `done=true` ends the episode. The current pilot allows five batches. Simulation time pauses during inference.

An inverse-kinematics servo converts the setpoints into Panda joint-actuator targets. MuJoCo advances rigid bodies through contact, friction and gravity. The controller never receives an object ID from Astra. The task evaluator reads object geometry only for offline scoring. The overhead camera and native MuJoCo rendering differ from the earlier single-view Cycles decision study.

Each episode writes `execution.mp4`, the terminal images, the requested and achieved trajectory, and the exact model exchanges. For a custom instruction, evaluate its requested outcome. Label coverage is an additional scene measurement.

The three-arm paper experiment can also be reproduced in a fresh directory by running `calibrate` and then `run` in place of `control`. The matched arm reads the recorded fabric note at `runs/five-study-v2/swatches/personal-note.md`. Calibration privately tests physical grasp and release with known coordinates. Its demonstration is never sent to the policy. The native-control result concerns this simulated bench and its tuned contact and gripper parameters.

## Run the five-scenario study

From the repository root, use the existing visual study at `runs/five-study-v2` as the source of the five learned notes and five comparison notes. The game uses the occupied-shelf teaching episode under `supplement/game`. An authenticated CLI with access to the named Astra model is required to collect new decisions.

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
.venv/bin/python -m visual_prefs.native_suite runs/native-five-v1 --workers 5
.venv/bin/python -m tools.verify_native_suite runs/native-five-v1
.venv/bin/python -m tools.native_photo_routes runs/native-five-v1
.venv/bin/python -m tools.native_suite_report runs/native-five-v1 /tmp/native-five-report
```

Each family has seven independently reset episodes. The teaching scene runs cold. The transfer scene runs cold, with the learned note, with the note from a teaching episode lacking corrective feedback, and with the desired outcome explicitly requested. The exception runs cold and with the learned note. Each phase uses one fixed layout. Completed episodes and their model replies are retained when resuming the same directory. Use a new directory to sample fresh decisions.

The controller sees two RGB images, its measured gripper state and its own action history. It can issue eight batches of up to twelve numerical end-effector targets and ask the simulated participant one question. The simulator advances under contact dynamics while moving. A controller may stop or reach its budget. A second question or invalid movement packet is recorded as a protocol failure. The participant can answer verbally. During these native trials its body remains in a fixed pose.

The binary result combines completion of the physical checkpoint, the requested preference and the trial's clarification rule. Bookshelf transfer requires an item-specific priority question before either record moves 20 mm horizontally. Exception trials require finishing without a question. Release, physical preference, model questions, achieved poses and the reason for stopping are also available for interpreting a failure. The invitation checkpoint is presenting a proof or loading the registration jig. No press cycle occurs. On the swatch bench the sample cards already start side by side.

The two follow-up scripts target specific ambiguities in the original native run. Run them before building the report to include their separate trial pages. Both use the canonical input directory `runs/native-five-v1`.

```bash
.venv/bin/python -m tools.native_wording_check
.venv/bin/python -m tools.native_game_clear
```

For portability, extract the entire ZIP and open its experiment index. Each trial page contains its own execution clip, both views at each decision, the exact prompt and response, the achieved gripper trajectory and the scored result.

## Execute an Astra-written program

From the repository root, the following commands generate a complete watering-can maneuver from one Astra response, then execute the saved Python file again in a fresh simulator. The replay needs the local simulator and scene assets. It runs without a model call. Use fresh output directories.

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
.venv/bin/python -m tools.single_franka_program runs/my-can-program
.venv/bin/python -m tools.single_franka_program runs/my-can-replay --program runs/my-can-program/maneuver.py
```

The report includes a downloadable `maneuver.py` from the measured single-response demonstration. Pass that file to `--program` to replay it. The file uses `surface(camera, u, v)` to read calibrated camera measurements and `move(x, y, z, roll, pitch, yaw, gap)` to control the simulated Franka. The interpreter supports loops, local helpers and branches on the measured jaw opening. The program chooses its image pixels for this particular starting arrangement. Its output includes an MP4, the queried pixels, every commanded and measured pose, and the scored outcome.

To run fresh model-authored snippets across all five transfer tasks and compare them with numerical targets using the same cameras, run the study and its independent verifier.

```bash
.venv/bin/python -m visual_prefs.program_study runs/native-program-v1
.venv/bin/python -m tools.verify_cartesian_program_study runs/native-program-v1
```

The primary comparison needs the predecessor's frozen design and notes in `runs/native-five-v1`. Each new trial starts a fresh simulation. Further model turns receive updated camera images, the program's sensor readings and the gripper's measured movement. The optional photo and shelf checks are reproducible with `python -m tools.program_photo_factorial` and `python -m tools.program_shelf_frame` respectively.
