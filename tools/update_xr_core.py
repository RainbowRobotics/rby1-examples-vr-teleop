"""Refreshes python/rby1_xr_teleop, the unmodified copy of the teleoperation core of rby1-lerobot, and its tests.

    python tools/update_xr_core.py /path/to/rby1-lerobot <commit>

Reads the commit from the clone's history: nothing in the clone changes, and its uncommitted files are not used.
The tests of the copy then show what a new core changes for this program: python -m pytest -q tests
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
REPOSITORY = "https://github.com/RainbowRobotics/rby1-lerobot"
MANIFEST = "python/rby1_xr_teleop.json"
PACKAGE = "python/rby1_xr_teleop"
# Path there: path here. The tests keep their distance to the snapshot, so that they too run unmodified.
SOURCES = {
    "rby1-xr-teleop/rby1_xr_teleop": PACKAGE,
    "rby1-xr-teleop/tests": "tests/xr_core",
    "tests/snapshots/isaac_scenario_trace.json": "tests/snapshots/isaac_scenario_trace.json",
}


def git(clone, *arguments):
    return subprocess.run(["git", "-C", str(clone), *arguments], check=True, stdout=subprocess.PIPE).stdout


def read_commit(clone, commit):
    """{path here: content} of every copied file."""
    files = {}
    for source, target in SOURCES.items():
        names = git(clone, "ls-tree", "-r", "-z", "--name-only", "--full-tree", commit, "--", source).decode()
        if not names:
            raise SystemExit(f"{source} does not exist in {commit}")
        for name in names.rstrip("\0").split("\0"):
            files[target + name[len(source):]] = git(clone, "cat-file", "blob", f"{commit}:{name}")
    return files


def read_manifest(root=ROOT):
    return json.loads((root / MANIFEST).read_text(encoding="utf-8"))


def differences(root=ROOT):
    """What was edited, added or removed since the copy was made. Empty for an unmodified copy."""
    expected = read_manifest(root)["files"]
    found = {path.relative_to(root).as_posix() for path in (root / PACKAGE).rglob("*")
             if path.is_file() and "__pycache__" not in path.parts}
    problems = [f"added: {name}" for name in sorted(found - expected.keys())]
    for name, sha256 in expected.items():
        path = root / name
        if not path.is_file():
            problems.append(f"removed: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            problems.append(f"edited: {name}")
    return problems


def update(clone, commit, root=ROOT):
    commit = git(clone, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    date = git(clone, "show", "-s", "--format=%cI", commit).decode().strip()
    files = read_commit(clone, commit)

    previous = read_manifest(root)["files"] if (root / MANIFEST).exists() else {}
    own = [name for name in files
           if name not in previous and not name.startswith(f"{PACKAGE}/") and (root / name).exists()]
    if own:
        raise SystemExit(f"Would overwrite files that are not part of the copy: {', '.join(own)}")

    shutil.rmtree(root / PACKAGE, ignore_errors=True)
    for name in previous.keys() - files.keys():
        (root / name).unlink(missing_ok=True)
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(content)
    manifest = {
        "repository": REPOSITORY,
        "commit": commit,
        "date": date,
        "license": "Apache-2.0",
        "files": {name: hashlib.sha256(files[name]).hexdigest() for name in sorted(files)},
    }
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Refresh the copy of the teleoperation core of rby1-lerobot")
    parser.add_argument("clone", type=Path, help="local clone of rby1-lerobot")
    parser.add_argument("commit", help="commit, tag or branch to copy")
    args = parser.parse_args()
    manifest = update(args.clone, args.commit)
    print(f"{len(manifest['files'])} files of {manifest['commit']} ({manifest['date']})")


if __name__ == "__main__":
    main()
