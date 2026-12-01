#!/usr/bin/env bash
set -eu
p="$(cd "$(dirname "$0")" && pwd)"
: "${ISAACSIM45_ROOT:?Set ISAACSIM45_ROOT to the Isaac Sim 4.5 distribution}"
: "${ISAACLAB45_ROOT:?Set ISAACLAB45_ROOT to the Isaac Lab 2.0.2 checkout}"
: "${ASSETS_DIR:?Set ASSETS_DIR to the pinned RoboWild asset checkout}"
export ASSETS_DIR PYTHONNOUSERSITE=1
export PYTHONPATH="$p:$p/deps:${ROBOWILD45_PYTHON_DEPS:+$ROBOWILD45_PYTHON_DEPS:}$ISAACLAB45_ROOT/source/isaaclab:$ISAACLAB45_ROOT/source/isaaclab_tasks"
if [ -r /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/nvidia_icd.json}}"
    export VK_DRIVER_FILES="${VK_DRIVER_FILES:-$VK_ICD_FILENAMES}"
fi
unset CONDA_PREFIX VIRTUAL_ENV PYTHONEXE PYTHONHOME
if [ "${1:-}" = worker ]; then
    shift
    EAF_ROOT="${EAF_ROOT:-$PWD}"
    if [ ! -f "$EAF_ROOT/embodied/robowild_worker.py" ]; then
        echo "Set EAF_ROOT to the embodied-agent-framework source directory." >&2
        exit 2
    fi
    export PYTHONPATH="$EAF_ROOT:$PYTHONPATH"
    exec "$ISAACSIM45_ROOT/python.sh" -m embodied.robowild_worker --isaac45 "$@"
fi
# Kit can exit its interpreter with status zero while unwinding an exception.
# Treat completion of this invocation's requested stage as the success signal.
ROBOWILD45_RESULT_MARKER="$(mktemp)"
export ROBOWILD45_RESULT_MARKER
trap 'rm -f -- "$ROBOWILD45_RESULT_MARKER"' EXIT
"$ISAACSIM45_ROOT/python.sh" "$p/task45.py" "$@"
test -s "$ROBOWILD45_RESULT_MARKER"
