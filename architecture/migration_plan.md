# Migration inventory
|Source capability|Destination and acceptance|
|---|---|
|workers/robot.py dual SDK, status, timestamps|Piper adapter, injected SDK response tests|
|workers/controller_tcp.py MOVE_P; config/tcp.json|EndPoseCtrl with explicit endpoint frame, units and rigid TCP transform|
|workers/control_session.py GripperCtrl|Independent width and effort command|
|workers/rgb.py; workers/cameras.py|On-demand timestamped wrist and top observations|
|state, observe, observe_views, frames, compare_frames|Device/observation tools, bounded evidence references|
|triangulate_point, project_top_pixel, estimate_depth_approach|Geometry with source calibration, explicit assumed heights and residuals|
|events, episodes, plan, judge, model_result|Session and episode storage; independently sourced physical evaluation|
|judge_and_move_tcp, gripper|Separate raw movement, feedback, episode evaluation|
|move_arm, judge_and_move; recover_tcp_hold, recheck_hold_views|Exclude legacy IK, policy-gated motion and recovery orchestration|
|select_views, handoff_review, post_action_review, estimate_depth_approach, task_archive|Adapt procedural knowledge with provenance and applicability; retire automatic homing|
|Old prompt profiles, agent, GUI, rules, URDF|Exclude; CLI, gateway and general agent belong to Hermes|

Phase 0 checked source paths, tool signatures, licenses and dependency direction. Next phases separately land generic shell, device adapters, tool schemas and Skills, evidence learning, then offline tests. Treat all migrated skills as candidates until independently matched physical evidence exists.
