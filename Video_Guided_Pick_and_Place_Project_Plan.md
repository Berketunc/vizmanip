# Video-Guided Robotic Pick-and-Place

> **Project name:** To be decided. This document uses a descriptive title.
> **Purpose:** Personal robotics project.
> **Status:** Planning only; implementation has not started.
> **Main outcome:** A simulated robotic arm picks up a mouse-shaped object, carries it along a route extracted from a personally recorded demonstration, and places it on a target pad.

## 1. Project idea

Record a real demonstration of picking up a white computer mouse from a black mousepad, carrying it through the air, and putting it down on an orange mousepad. Recover the object's movement from the recording and use it to guide a simulated robotic arm performing the same task.

The physical activity consists of recording demonstrations. The robot, gripper, table, object, and manipulation all run in simulation; no physical robot is required.

The first goal is a complete, understandable end-to-end demonstration. Performance comparisons, research claims, and trained policies can be considered after that works.

## 2. Current decisions

| Topic | Decision |
| --- | --- |
| Project name | Undecided |
| Motivation | Personal interest and learning |
| Schedule | Milestone-based, with no deadline |
| Main task | Pick up, carry, and put down; pushing is not the main task |
| Real input | Personally recorded demonstrations using a mouse and two pads |
| Execution | A fully simulated articulated arm and gripper |
| Tracking aid | A small printed marker attached to the mouse is acceptable |
| Initial priority | Make recorded movement drive a complete simulated task |
| Performance evaluation | A later milestone |
| Current authorization | Prepare the plan; do not begin implementation yet |

## 3. Proposed technical defaults

These are recommended starting choices rather than additional decisions already confirmed by the user.

| Component | Proposed choice | Reason |
| --- | --- | --- |
| Language | Python | Convenient for vision, numerical processing, and simulation integration |
| Vision | OpenCV with an ArUco marker | Recover a known marker's pose using calibrated camera geometry |
| Numerical tools | NumPy; SciPy where useful | Transformations, filtering, and interpolation |
| Simulator | MuJoCo | Articulated robot simulation with contact dynamics |
| Arm | Existing Franka Panda model from MuJoCo Menagerie | Reuse an established model instead of modelling an arm from scratch |
| Gripper | Parallel-jaw gripper supplied with the arm | A consistent grasp for the first task |
| Simulated mouse | Simple collision geometry with approximately matching dimensions | Prioritize a stable grasp before visual detail |
| Runtime feedback | Object and robot state read directly from the simulator | Keep demonstration extraction and robot execution separable |
| Action segmentation | Manually label the first demonstrations | Avoid requiring automatic grasp/release recognition initially |

## 4. First finished version

The first finished version should:

1. Load one recorded demonstration and its calibration.
2. Recover and visualize a plausible three-dimensional object trajectory.
3. Start with the simulated object resting on the black pad.
4. Move the arm into a suitable grasp pose and close the gripper.
5. Lift the object and carry it along the demonstration-derived route.
6. Lower it onto the orange pad, open the gripper, and withdraw.
7. Show the source recording and simulated execution together.

Begin with one fixed workspace, one starting pose, one destination, a clear carrying route, and an approximately level object. Reproducing arbitrary object rotation is a later extension.

The robot can execute more slowly than the person. The demonstrated route should visibly influence the carrying motion, while robot-specific approach, grasp, release, and withdrawal motions may be engineered.

## 5. What comes from data, and what is engineered

| Demonstration-derived information | Robot-specific logic |
| --- | --- |
| Object position over time | Reachable grasp pose and gripper opening |
| Lift, transport, and lowering route | Arm joint commands and feedback control |
| Approximate pickup and placement events, initially labelled by hand | Contact checks and grasp confirmation |
| Object orientation estimates, retained for inspection | Initially constrained grasp orientation |
| Start and destination locations | Speed limits, clearance checks, and failure handling |

The initial method is demonstration-guided motion transfer. Extracting and retargeting a trajectory does not itself train a policy or a machine-learning model.

The object must move through the robot's physical interaction with it. Directly setting its position during execution would bypass the grasping task. Setting initial object poses during scene resets is expected.

## 6. Recording and calibration

### 6.1 Equipment

- Phone camera and a stable mount.
- White mouse, black mousepad, and orange mousepad.
- Printed square marker mounted on a small flat, rigid surface attached to the mouse.
- Printed camera-calibration pattern.
- Fixed tabletop reference marker or board with known geometry.
- Ruler and a few objects with measured heights for validation.

A marker bent around the mouse's curved shell is unsuitable for the intended flat-marker geometry. Its mount must remain rigid relative to the mouse.

### 6.2 Camera setup

- Choose a fixed view that shows the workspace and leaves the marker visible during the grasp and carry. It need not be directly overhead.
- Keep the same lens, resolution, zoom, and recording configuration for calibration and demonstrations.
- Lock focus where possible and avoid settings that change the image crop or camera geometry during recording.
- Use sufficient light and move slowly enough to limit motion blur.
- Calibrate lens intrinsics and distortion using a pattern captured at varied positions and orientations.
- Establish the camera's relationship to the tabletop using the fixed reference board.

An ordinary tabletop homography is not sufficient for the lifted part of this task. Marker pose estimation uses known marker geometry and camera calibration to estimate position and orientation relative to the camera. Its accuracy still needs measurement, especially for height.

### 6.3 Validate before collecting the dataset

Record the marker stationary at several measured tabletop locations and heights. Check scale, axis direction, height error, jitter, and discontinuities in estimated pose.

Choose an acceptable tracking error based on the intended lift clearance and grasp tolerances. If the error is too large, improve marker size, visibility, lighting, camera angle, or calibration before collecting more footage. A second view is a fallback if a single-camera setup cannot provide useful trajectories.

### 6.4 Demonstration procedure

1. Hold the mouse stationary on the black pad briefly.
2. Grasp it from the sides while leaving the marker visible.
3. Lift it clearly off the pad.
4. Carry it smoothly toward the orange pad, keeping it approximately level.
5. Lower it until it rests on the orange pad.
6. Release and move the hand away.
7. Leave a short stationary segment at the end.

Start with one validation clip, then a small set of roughly 3–5 usable demonstrations. A larger dataset can wait until the extraction pipeline is reliable.

## 7. Coordinate frames and trajectory processing

### 7.1 Frames that must be defined

| Frame | Role |
| --- | --- |
| Camera | Where marker pose is initially estimated |
| Table | Shared reference for the real workspace |
| Marker | Frame attached to the printed marker |
| Object | Chosen reference point and axes of the mouse |
| Simulation world | Where the robot executes the transferred route |
| Gripper | Frame used to command the robot end-effector |

Document axes, units, rotation conventions, and quaternion ordering. Use metres and seconds internally.

The marker centre is not automatically the object centre, and the object centre is not the gripper centre. Measure or define those offsets explicitly.

The object reference point also has a nonzero resting height above the tabletop. A zero tabletop height does not imply that the object's centre should be commanded to zero height.

### 7.2 Processing steps

1. Read video frames with their timestamps.
2. Detect marker corners and estimate marker pose.
3. Transform the pose into the table frame and apply the marker-to-object offset.
4. Flag missing detections, implausible jumps, and unreliable estimates.
5. Interpolate only short gaps; reject or manually repair longer failures.
6. Smooth the position trajectory without erasing pickup, lowering, or intentional route shape.
7. Label the action phases and retain the original estimates for inspection.
8. Resample for execution and apply safe timing limits.
9. Align the real workspace with the simulated workspace.

Use frame timestamps rather than assuming that every phone-video frame is separated by exactly the nominal frame interval.

Store full pose estimates where available, even if the first robot controller uses position with a constrained orientation. Do not linearly average quaternion components without an appropriate rotation treatment.

### 7.3 Suggested saved data

| File | Contents |
| --- | --- |
| `camera_calibration.npz` | Intrinsics, distortion, image size, and calibration details |
| `workspace_calibration.json` | Camera/table and table/simulation transformations |
| `object_metadata.json` | Dimensions, marker size, and marker/object offset |
| `demo_001_raw_pose.csv` | Timestamps, raw poses, detection validity, and quality diagnostics |
| `demo_001_processed.npz` | Filtered object trajectory and execution reference |
| `demo_001_phases.json` | Manually labelled pickup, transport, placement, and release events |

These are proposed outputs, not files that already exist. Detection quality measures should be described accurately rather than presented as calibrated confidence probabilities.

## 8. Simulation and grasping

### 8.1 Scene

Create a table, coloured start/target zones, a mouse-sized rigid body, and an articulated arm with a gripper. Begin with a clear workspace and a simple object orientation.

Check that the gripper opens far enough, its fingers can reach the chosen contact surfaces, and the object can be grasped without colliding with the table. If necessary, simplify the collision shape while retaining a recognizable visual appearance.

Choose plausible mass, inertia, friction, and actuator settings. The initial project does not require identifying the real mouse's exact dynamics from video.

### 8.2 Grasp verification

Before using a recorded trajectory, make the arm perform a simple lift-and-hold with an engineered motion. Confirm that:

- The fingers make contact on suitable opposing surfaces.
- The object rises clear of the table.
- It remains supported during a short hold.
- It does not visibly slip during a slow transfer.
- It settles on the destination before the gripper opens.

The finished grasp should be maintained by contact and friction. A temporary artificial attachment can help debug arm motion, but it would need to be removed before calling the contact-based pick-and-place milestone complete.

### 8.3 Converting the carried route into arm motion

Once grasped, the object and gripper have a relative pose. Convert desired object poses into desired gripper poses using that relationship; do not command the gripper centre to the object centre.

Use inverse kinematics or Cartesian control to produce joint commands. Check joint limits, table clearance, and continuity. A reachable end-effector point does not by itself guarantee that every arm link is collision-free.

Pause trajectory progress when necessary, slow abrupt motion, and stop on an unrecoverable grasp or reachability failure. Automatically recovering every failed grasp is outside the first version.

## 9. Execution phases

| Phase | Robot action | Condition for continuing |
| --- | --- | --- |
| Approach | Move above the initial object | Pre-grasp pose reached |
| Align | Open fingers and descend into grasp position | Grasp pose reached with suitable clearance |
| Grasp | Close fingers with bounded commands | Contact and closure are plausible; otherwise stop |
| Lift | Raise the object clear of the table | Object lifts and remains held |
| Carry | Follow the demonstration-derived carrying route | Placement approach reached without losing the object |
| Lower | Bring the object toward the target surface | Object is supported by the destination surface |
| Release | Open the fingers | Object remains on the target |
| Withdraw | Move the gripper away | Object stays in place |

The demonstration supplies phase information and the object route; simulation feedback determines whether the robot is ready to continue. Human-video timestamps should not force release before the robot has placed the object.

## 10. Milestones and acceptance checks

Milestones describe outcomes rather than deadlines. All are currently pending. The vision and simulation branches can be developed independently before integration.

| Milestone | Work | Acceptance check |
| --- | --- | --- |
| M0 — Tracking feasibility | Mount the marker, calibrate the camera, record measured positions and heights | A short clip produces stable, sensibly scaled pose estimates with measured errors |
| M1 — Demonstration extraction | Process one complete pickup/carry/place clip | A 3D plot and video overlay show a believable lift, carry, and lowering trajectory |
| M2 — Data preparation | Save transforms, trajectory, and phase labels; align with simulation | The saved route can be reloaded and displayed at the intended scale and height |
| M3 — Simulated arm control | Load the scene and command pre-grasp, grasp, and safe waypoints | Arm motion is continuous and respects the scene's intended limits and clearance |
| M4 — Physical grasp | Perform an engineered pickup, hold, transfer, and release | The object is physically held and placed without artificial attachment |
| M5 — Demonstration-driven carry | Convert the recorded object route into gripper targets | Changing the loaded demonstration visibly changes the robot's carrying route |
| M6 — Complete first version | Connect phases, add stop conditions, record the demonstration | One command reproduces a complete video-guided pick-and-place from saved input |
| M7 — Placement adaptation | Retarget a working route to modest changes in start and goal | New placements work within a documented, reachable range |
| M8 — Optional evaluation | Add matched baselines, trial sets, and robustness variations | Report measured performance and explain failures |

**The first finished version is complete at M6.** M7 and M8 extend it rather than block it.

Visualizing a trajectory is an intermediate diagnostic. M5 and M6 require the simulated arm to manipulate the object using that data.

## 11. Definition of done for the first version

- [ ] One usable personally recorded pick-and-place demonstration exists.
- [ ] Calibration and measured tracking checks are saved.
- [ ] The lifted motion is reconstructed in 3D with documented limitations.
- [ ] Pickup and placement phases are labelled.
- [ ] The simulation loads the processed demonstration from disk.
- [ ] The arm grasps and lifts the object through contact.
- [ ] The carried route depends on the recorded demonstration.
- [ ] The arm places, releases, and withdraws while the object remains on the orange pad.
- [ ] Basic failure states stop execution and explain what went wrong.
- [ ] Run instructions and a short recording make the pipeline understandable.

Repeated successful demonstrations are useful for debugging, but a benchmark or a claim of superiority is not required for this milestone.

## 12. Main risks and responses

| Risk | Response |
| --- | --- |
| Hand hides the marker | Adjust grip, marker placement, and camera angle; reject long occlusions |
| Marker bends or shifts | Use a rigid flat mount and check its object offset |
| Height estimates are noisy | Validate at known heights; improve setup before collecting more clips |
| Pose flips or jumps | Inspect temporal continuity and reject implausible estimates |
| Camera configuration changes | Keep capture settings consistent and recalibrate when necessary |
| Mouse shape is awkward for the gripper | Verify dimensions and simplify collision geometry initially |
| Object slips during transport | Diagnose contact placement, grip force, friction, and acceleration |
| Recorded motion is unreachable | Align and scale the workspace, constrain the recording area, and check the full arm path |
| Video timing is too fast | Retime the route while preserving its shape and phase order |
| Release happens too early | Gate release on simulated placement/support rather than video time alone |

## 13. Learning roadmap

Learn each topic to the point needed for its milestone. Existing programming and linear algebra knowledge can be reused; completing an entire robotics curriculum is unnecessary before beginning.

| Order | Topic | What to understand | Small learning exercise | Used in |
| --- | --- | --- | --- | --- |
| 1 | 3D coordinate frames | Rotations, rigid transforms, inverse/composition, camera/table/object/gripper frames | Transform a known point between two frames and back | M0–M5 |
| 2 | Camera calibration | Intrinsics, distortion, image resolution, reprojection error versus real spatial accuracy | Calibrate a camera and check measured stationary points | M0 |
| 3 | Marker pose estimation | ArUco detection, known marker size, PnP, marker-to-object offset, camera-to-table transformation | Plot a marker held at several known heights | M0–M1 |
| 4 | Trajectory processing | Timestamps, outlier rejection, gap handling, filtering, interpolation, phase labels | Turn a noisy pose sequence into a smooth route without losing lift/lower events | M1–M2 |
| 5 | MuJoCo fundamentals | MJCF models, bodies, joints, sites, actuators, simulation state, stepping, contacts | Load an arm and command a joint while observing state | M3 |
| 6 | Manipulator kinematics | Forward kinematics, Jacobians, inverse kinematics, joint limits, singularities | Move the end-effector to several reachable Cartesian poses | M3–M5 |
| 7 | Feedback and trajectory execution | Joint position/PD control, Cartesian error, speed/acceleration limits, progress gating | Follow a slow route and plot commanded versus actual positions | M3–M5 |
| 8 | Grasping and contact | Finger geometry, friction, normal force, slip, object mass/inertia, placement support | Pick up, hold, and place a simple object reliably | M4 |
| 9 | Phase-based task execution | Finite-state machines, transition conditions, timeouts, failure reporting | Complete approach/grasp/lift/place with observable transitions | M4–M6 |
| 10 | Reproducibility | Configurations, calibration metadata, saved inputs, logging, dependency versions | Reproduce a demonstration from a clean start using saved files | M2–M6 |
| Later | Retargeting and evaluation | Start/goal adaptation, geometric feasibility, matched baselines, error metrics | Adapt one working route and explain its failure cases | M7–M8 |

Prioritize coordinate frames, camera geometry, kinematics, and contact debugging. Reinforcement learning, VLA training, automatic human-hand reconstruction, and detailed mouse modelling can wait until there is a working complete task.

## 14. Open implementation choices

These can be resolved when implementation begins:

- Exact simulator, arm model, and dependency versions.
- Marker size, mounting position, and recording viewpoint.
- Measured object dimensions and gripper compatibility.
- Initial grasp position and orientation.
- Acceptable tracking error and minimum lift clearance.
- Controller choice and execution speed.
- Amount of demonstrated orientation to reproduce after position transfer works.

## 15. Reference material

- [OpenCV: ArUco marker detection and pose estimation](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html)
- [OpenCV: Camera calibration and 3D reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
- [MuJoCo: Modeling](https://mujoco.readthedocs.io/en/stable/modeling.html)
- [MuJoCo: Simulation](https://mujoco.readthedocs.io/en/stable/programming/simulation.html)
- [MuJoCo Menagerie: Franka Panda model](https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_emika_panda/README.md)
- [Modern Robotics: Inverse kinematics and links to related chapters](https://modernrobotics.northwestern.edu/chapters/chapter6/)

This document records the intended design and pending milestones. It does not describe an implemented system or measured project results.
