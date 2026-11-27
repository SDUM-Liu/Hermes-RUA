# Robot backends

Implement state(arm), submit(arm,kind,target), feedback(action), stop(arm,kind), and image(role). Backends may additionally implement acquire/release for device leases. The fake backend has independent arm state and deterministic images and requires no hardware or model credential.

Piper uses a persistent SDK subprocess, with direct can_init=False and piper_init=False connections. Passive reads close their short-lived device connection. Write ownership holds both port locks through release. The source callback groups coherent CAN pose/joint fragments. State returns joint radians, joint6 pose, SDK timestamps, gripper width/effort, controller mode and faults. Transport and SDK failures are conveyed to callers.

Site configuration specifies the SDK interpreter, CAN names, cooperating lock directories, TCP transforms, camera serials, camera Python and topic names. Installations elsewhere must supply their own calibration and interface names. A left TCP inherited from the right calibration is recorded in the site provenance.
