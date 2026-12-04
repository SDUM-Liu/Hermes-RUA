# Third-party sources

Hermes Agent v0.23.4, Nous Research, MIT, is installed as a pinned dependency. Its original packaging and dependency lock are retained in the isolated installation. See licenses/Hermes.txt.

The coherent CAN frame collector, pose encoding, USB color-node selection, photogeometry, calibrated-depth primitives, hashing and selected synthetic geometry fixtures are adapted from local Piper-Craft-family source. The source implementation used for these functions is under pika_ros/quickstart/astra_VLA. The reference Git repository SDUM-Liu/piper-craft carries the MIT license reproduced in licenses/Piper-Craft.txt. The archive metadata contains digests and scoped facts; images, videos and low-level motion trajectories are not distributed.

OpenAI, MCP, NumPy, SciPy, OpenCV, cryptography, PyAV and the Piper SDK retain their respective upstream licenses. The site SDK and ROS environments are external dependencies.

The optional RoboWild adapter uses the upstream Python APIs. RoboWild and RoboWild-Harness are separate Apache-2.0 checkouts. The xlangai/RoboWild dataset carries its own LICENSE and NOTICE, including third-party asset provenance. Isaac Lab and Isaac Sim are installed separately. Pinned revisions and download locations are in [the deployment guide](docs/robowild.md).

The ten PiPER STL assets match the blobs in [agilexrobotics/piper_ros](https://github.com/agilexrobotics/piper_ros/tree/ac41fcbcdda598f01b51cf6175ed9a24d0dacadc/src/piper_description/meshes). Its upstream MIT notice is in licenses/piper_ros.txt. The site description includes its BSD package declaration. The shuttlecock and tube are procedural MuJoCo geometry.
