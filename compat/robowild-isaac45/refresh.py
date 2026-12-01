"""Refresh the patch from an isolated port without including simulator data.

Run on the deployment host, or pass --ssh HOST to read its source via SSH.
"""

import argparse
import difflib
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile


ROBOWILD = "c947884b3b449db225cb0afc76ffa8876c41cdda"
LAB3 = "354168560f6fd25a3983126fab05f632d858c5d1"
HELPERS = ("pose45.py", "runtime45.py", "scene45.py", "task45.py",
           "audit_assets.py", "audit_uv_geometry.py")
EXPORTS = (*HELPERS, "run45.sh", "port.patch", "manifest.json", "LICENSE-RoboWild", "LICENSE-IsaacLab")


def git(repo, *args):
    return subprocess.check_output(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-C", str(repo), *args])


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def portable_runner(source):
    # Keep the invocation, success marker and any future diagnostic behavior.
    # Replace only the known server-specific directory and driver setup.
    start = 'rw45="$(dirname "$p")"\n'
    end = 'unset CONDA_PREFIX VIRTUAL_ENV PYTHONEXE PYTHONHOME\n'
    launch = '"$rw45/engine/python.sh"'
    if ('"${ISAACSIM45_ROOT:?Set ISAACSIM45_ROOT' in source and
            'exec "$ISAACSIM45_ROOT/python.sh" -m embodied.robowild_worker' in source):
        return source.encode()
    if source.count(start) != 1 or source.count(end) != 1 or source.count(launch) != 1:
        raise ValueError("Review the changed deployment launcher before refreshing.")
    head, rest = source.split(start)
    config, tail = rest.split(end)
    expected_settings = {"PYTHONNOUSERSITE", "ASSETS_DIR", "VK_ICD_FILENAMES", "VK_DRIVER_FILES", "PYTHONPATH"}
    if {line.split("=", 1)[0].partition("export ")[2] for line in config.splitlines()} != expected_settings:
        raise ValueError("Review the changed environment variables before refreshing.")
    portable = ''': "${ISAACSIM45_ROOT:?Set ISAACSIM45_ROOT to the Isaac Sim 4.5 distribution}"
: "${ISAACLAB45_ROOT:?Set ISAACLAB45_ROOT to the Isaac Lab 2.0.2 checkout}"
: "${ASSETS_DIR:?Set ASSETS_DIR to the pinned RoboWild asset checkout}"
export ASSETS_DIR PYTHONNOUSERSITE=1
export PYTHONPATH="$p:$p/deps:${ROBOWILD45_PYTHON_DEPS:+$ROBOWILD45_PYTHON_DEPS:}$ISAACLAB45_ROOT/source/isaaclab:$ISAACLAB45_ROOT/source/isaaclab_tasks"
if [ -r /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/nvidia_icd.json}}"
    export VK_DRIVER_FILES="${VK_DRIVER_FILES:-$VK_ICD_FILENAMES}"
fi
'''
    worker = '''if [ "${1:-}" = worker ]; then
    shift
    EAF_ROOT="${EAF_ROOT:-$PWD}"
    if [ ! -f "$EAF_ROOT/embodied/robowild_worker.py" ]; then
        echo "Set EAF_ROOT to the embodied-agent-framework source directory." >&2
        exit 2
    fi
    export PYTHONPATH="$EAF_ROOT:$PYTHONPATH"
    exec "$ISAACSIM45_ROOT/python.sh" -m embodied.robowild_worker --isaac45 "$@"
fi
'''
    return (head + portable + end + worker + tail.replace(launch, '"$ISAACSIM45_ROOT/python.sh"')).encode()


def base_sources(repo):
    data = git(repo, "archive", ROBOWILD + ":source/robowild/robowild", "--", "*.py")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}


def make_snapshot(repo, lab3, port):
    before = base_sources(repo)
    tree = port / "robowild"
    after = {p.relative_to(tree).as_posix(): p.read_bytes() for p in tree.rglob("*.py")}
    if set(before) != set(after):
        raise ValueError(f"Review added or removed source files: {set(before) ^ set(after)}")
    changes = []
    for path in sorted(after):
        if before[path] != after[path]:
            changes.extend(difflib.unified_diff(
                before[path].decode().splitlines(True), after[path].decode().splitlines(True),
                "a/robowild/" + path, "b/robowild/" + path,
            ))
    blobs = {name: (port / name).read_bytes() for name in HELPERS}
    old = (b'    checkout = Path(__file__).resolve().parents[2] / "rw" / "IsaacLab"\n'
           b'    source = checkout / "source/isaaclab/isaaclab/sim/utils/transforms.py"')
    new = b'    source = Path(__file__).with_name("usd_transforms45.py")'
    if blobs["scene45.py"].count(old) != 1 and blobs["scene45.py"].count(new) != 1:
        raise ValueError("Review the new scene45 transform-module lookup before refreshing.")
    blobs["scene45.py"] = blobs["scene45.py"].replace(old, new)
    blobs["run45.sh"] = portable_runner((port / "run45.sh").read_text())
    blobs["port.patch"] = "".join(changes).encode()
    blobs["LICENSE-RoboWild"] = git(repo, "show", ROBOWILD + ":LICENSE")
    blobs["LICENSE-IsaacLab"] = git(lab3, "show", LAB3 + ":LICENSE")
    transforms = git(lab3, "show", LAB3 + ":source/isaaclab/isaaclab/sim/utils/transforms.py")
    manifest = {
        "robowild": ROBOWILD, "isaaclab_usd_utils": LAB3,
        "isaaclab_runtime": "b5fa0eb031a2413c182eeb54fa3a9295e8fd867c",
        "asset_revision": "40a24c8f22fe567da47de49a8cddba7c51ae5560",
        "package_sha256": {name: checksum(data) for name, data in sorted(blobs.items())},
        "usd_transforms45_sha256": checksum(transforms),
        "python_sha256": {name: checksum(after[name]) for name in sorted(after)},
    }
    blobs["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in blobs.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("robowild", "lab3", "port"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--ssh", help="SSH destination for the deployment host")
    parser.add_argument("--emit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.ssh:
        # Paths are interpreted on the remote host, including when the workstation runs Windows.
        argv = ["python3", "-", "--emit"]
        for name in ("robowild", "lab3", "port"):
            argv += ["--" + name, getattr(args, name).as_posix()]
        data = subprocess.run(["ssh", "-o", "BatchMode=yes", args.ssh, shlex.join(argv)],
                              input=Path(__file__).read_bytes(), stdout=subprocess.PIPE, check=True).stdout
    else:
        data = make_snapshot(args.robowild, args.lab3, args.port)
    if args.emit:
        sys.stdout.buffer.write(data)
        return
    dest = Path(__file__).resolve().parent
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        if set(archive.getnames()) != set(EXPORTS):
            raise ValueError("Unexpected files in source snapshot")
        for name in EXPORTS:
            (dest / name).write_bytes(archive.extractfile(name).read())
    print("Refreshed", dest)


if __name__ == "__main__":
    main()
