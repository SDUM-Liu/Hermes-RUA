"""Install RoboWild ALOHA compatibility sources into a new directory."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


def git(repo, *args):
    return subprocess.check_output(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-C", str(repo), *args])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_tree(root, manifest):
    tree = root / "robowild"
    files = {p.relative_to(tree).as_posix(): digest(p.read_bytes()) for p in tree.rglob("*.py")}
    expected = manifest["python_sha256"]
    bad = [name for name in sorted(set(files) | set(expected)) if files.get(name) != expected.get(name)]
    if bad:
        raise ValueError(f"Installed Python source differs from the verified port: {bad}")
    for name, expected_digest in manifest["package_sha256"].items():
        if name != "port.patch" and digest((root / name).read_bytes()) != expected_digest:
            raise ValueError(f"Installed file differs from its manifest: {name}")
    if digest((root / "usd_transforms45.py").read_bytes()) != manifest["usd_transforms45_sha256"]:
        raise ValueError("The Isaac Lab USD transform source does not match its pinned revision.")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robowild", type=Path, help="Official RoboWild Git clone")
    parser.add_argument("--lab3", type=Path, help="IsaacLab Git clone containing the USD helper commit")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Verify an existing installation")
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["package_sha256"].items():
        if digest((package / name).read_bytes()) != expected:
            raise ValueError(f"Unexpected content in {name}")
    dest = args.dest.resolve()
    if args.verify:
        print(f"Verified {verify_tree(dest, manifest)} Python sources and the port helpers in {dest}")
        return
    if not args.robowild or not args.lab3:
        parser.error("--robowild and --lab3 are required when installing")
    if dest.exists():
        parser.error(f"Choose a fresh installation directory, or use --verify: {dest}")
    rev = manifest["robowild"]
    # Read only committed text and task metadata. The vendored physics plug-ins target
    # Isaac Sim 6 / CPython 3.12. Task 01-01 has no native particle-set requirement.
    archive_data = git(args.robowild, "archive", rev + ":source/robowild/robowild", "--",
                       "*.py", "*.yaml", "*.json", "*.txt", "*.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".robowild45-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "port"
        tree = stage / "robowild"
        tree.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(archive_data)) as archive:
            for member in archive:
                if member.isfile():
                    target = tree / member.name
                    if tree not in target.resolve().parents:
                        raise ValueError(f"Unexpected archive member: {member.name}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.extractfile(member).read())
        # Installing below a user's existing repository must not make git apply
        # interpret patch paths relative to that outer working tree.
        patch_env = os.environ.copy()
        for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            patch_env.pop(variable, None)
        patch_env["GIT_CEILING_DIRECTORIES"] = str(stage.parent)
        subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "apply",
                        "--no-index", "--whitespace=nowarn", str(package / "port.patch")],
                       cwd=stage, env=patch_env, check=True)
        for name in (*manifest["package_sha256"], "PORT-NOTICE.md"):
            if name != "port.patch":
                shutil.copyfile(package / name, stage / name)
        (stage / "run45.sh").chmod(0o755)
        source = manifest["isaaclab_usd_utils"] + ":source/isaaclab/isaaclab/sim/utils/transforms.py"
        (stage / "usd_transforms45.py").write_bytes(git(args.lab3, "show", source))
        count = verify_tree(stage, manifest)
        stage.rename(dest)
    print(f"Installed and verified {count} Python sources and the port helpers in {dest}")


if __name__ == "__main__":
    main()
