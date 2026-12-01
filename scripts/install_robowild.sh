#!/usr/bin/env bash
# Run on a compatible Linux GPU host. All project downloads live under the workspace.
set -euo pipefail
root=$(realpath -m "${1:?usage: bash scripts/install_robowild.sh WORKSPACE}")
src="$root/RoboWild"
assets=${ASSETS_DIR:-"$root/assets"}
sim_rev=c947884b3b449db225cb0afc76ffa8876c41cdda
harness_rev=1d899e3638b7da35004d804b424b66201b69ca43
asset_rev=40a24c8f22fe567da47de49a8cddba7c51ae5560
mkdir -p "$root"
checkout() {
    local url=$1 dir=$2 revision=$3
    if [[ ! -e "$dir" ]]; then
        GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --no-checkout "$url" "$dir"
        GIT_LFS_SKIP_SMUDGE=1 git -C "$dir" checkout --detach "$revision"
    fi
    if [[ $(git -C "$dir" rev-parse HEAD) != "$revision" ]]; then
        echo "Revision mismatch in $dir; select a workspace containing $revision." >&2
        return 1
    fi
}
checkout https://github.com/xlang-ai/RoboWild.git "$src" "$sim_rev"
git -C "$src" submodule update --init --checkout -- robowild-harness
test "$(git -C "$src/robowild-harness" rev-parse HEAD)" = "$harness_rev"
checkout https://huggingface.co/datasets/xlangai/RoboWild "$assets" "$asset_rev"
git -C "$assets" lfs install --local
git -C "$assets" lfs pull
git -C "$assets" lfs fsck
if git -C "$assets" lfs ls-files | awk '$2 == "-" {pointer=1} END {exit !pointer}'; then
    echo "Asset checkout still contains LFS pointers" >&2
    exit 1
fi
ASSETS_DIR="$(realpath "$assets")" bash "$src/scripts/install_simulator.sh" "$root"
