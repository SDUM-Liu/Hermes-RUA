# Phase ledger

The historical rows below describe the initial November release. On December 1 the device API changed to independent command dispatch and raw feedback. The current contract is in docs/embodied-runtime.md.
|Phase|Added or reused|Migrated|Check performed|Remaining at the boundary|
|---|---|---|---|---|
|0|Hermes v0.23.4 source audit and local device inventory|Source mapping only|Release commit, actual registry/agent signatures, license, Git and working-tree comparison|Runtime implementation|
|1|Upstream CLI, provider selection, Hermes SessionDB and independent episode storage|No legacy agent code|Python compilation, pinned package import|Full tool round trip|
|2|Backend contract, paired holder, feedback and terminal receipts|Native SDK units, MOVE_P, gripper, TCP and RGB workers|Compiled adapters; SDK doubles and device smoke subsequently rerun in Phase 5|Physical writes untested|
|3|Hermes tool registration, shared broker and on-demand views|Bounded source geometry, calibration, depth estimation and procedural methods|Input/error paths, synthetic geometry and real calibrated image reads|No live depth acquisition or SAM2 inference in this release|
|4|Versioned candidates, offline predicate replay, independent signed physical review|Five local method cards plus two methods linked to historical field cases|Revision creation, failed evidence rejection, success fixture, activation and rollback|No physically accepted revision in the new runtime|
|5|Hermes and MCP client fixtures, command-submission races, two-client broker test, cross-session recovery|Coherent frame parser and read-only field checks|See docs/evaluation.md for actual suite and physical results|Live motion campaign and external client/provider acceptance|

The generic model loop, provider protocol, conversation compression, tools for delegation and standard client interfaces remain upstream. The generic agent imports no Piper SDK. Field artifacts, installed dependencies, credentials and SQLite records remain outside Git.
