# Motion control

move takes the desired TCP XYZ in metres followed by XYZ Euler angles in degrees in the chosen arm base. The backend uses the inverse rigid joint6-to-TCP transform, encodes the endpoint in SDK micrometres and millidegrees, and calls the native controller MOVE_P mode and EndPoseCtrl. The controller solves the motion. The tool speed uses the controller percentage.

grip accepts width in metres and effort in N·m, converts units and calls GripperCtrl independently. Query progress by action ID. Arrival checks use newer source samples and endpoint/width tolerances. Grip force or aperture alone is insufficient to confirm an object is held. Native motion, gripper and cancellation packets are tested with SDK doubles. Live motion acceptance is pending.
