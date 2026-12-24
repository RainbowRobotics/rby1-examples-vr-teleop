"""python/rby1_xr_teleop is a copy that nobody edits here, and tools/update_xr_core.py renews it."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).parents[1] / "tools"))
from update_xr_core import MANIFEST, PACKAGE, ROOT, SOURCES, differences, read_manifest, update  # noqa: E402

TRACE = "tests/snapshots/isaac_scenario_trace.json"


def test_the_copy_is_unmodified():
    assert differences() == [], "see python/rby1_xr_teleop.md"


@pytest.fixture
def copy(tmp_path):
    for name in [MANIFEST, *read_manifest()["files"]]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    assert differences(tmp_path) == []
    return tmp_path


@pytest.mark.parametrize("name", [f"{PACKAGE}/core.py", "tests/xr_core/scenario.py", TRACE])
def test_an_edited_or_removed_file_is_noticed(copy, name):
    with (copy / name).open("ab") as file:
        file.write(b"\n")
    assert differences(copy) == [f"edited: {name}"]
    (copy / name).unlink()
    assert differences(copy) == [f"removed: {name}"]


def test_an_added_file_is_noticed_but_not_byte_code(copy):
    (copy / PACKAGE / "__pycache__").mkdir()
    (copy / PACKAGE / "__pycache__/core.cpython-310.pyc").touch()
    assert differences(copy) == []
    (copy / PACKAGE / "patch.py").touch()
    assert differences(copy) == [f"added: {PACKAGE}/patch.py"]


@pytest.fixture
def clone(tmp_path_factory):
    """A small repository with the layout of rby1-lerobot."""
    path = tmp_path_factory.mktemp("clone")
    for source in SOURCES:
        file = path / source if source.endswith(".json") else path / source / "core.py"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"line\r\n")
    commit(path)
    return path


def commit(clone):
    for arguments in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "test"]):
        subprocess.run(["git", "-C", clone, "-c", "user.name=test", "-c", "user.email=test@example.com",
                        "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *arguments], check=True)


def test_a_refresh_replaces_every_file(copy, clone):
    (copy / PACKAGE / "patch.py").touch()
    (clone / "rby1-xr-teleop/rby1_xr_teleop/core.py").write_text("not committed")
    manifest = update(clone, "HEAD", copy)
    assert differences(copy) == [] and read_manifest(copy) == manifest
    assert len(manifest["commit"]) == 40
    assert set(manifest["files"]) == {f"{PACKAGE}/core.py", "tests/xr_core/core.py", TRACE}
    assert (copy / PACKAGE / "core.py").read_bytes() == b"line\r\n"
    assert [path.name for path in (copy / "tests/xr_core").iterdir()] == ["core.py"]


def test_a_refresh_leaves_files_of_this_repository_alone(copy, clone):
    (copy / "tests/xr_core/conftest.py").write_text("ours")
    (clone / "rby1-xr-teleop/tests/conftest.py").write_text("theirs")
    commit(clone)
    with pytest.raises(SystemExit, match="tests/xr_core/conftest.py"):
        update(clone, "HEAD", copy)
    assert (copy / "tests/xr_core/conftest.py").read_text() == "ours" and differences(copy) == []


def test_a_wrong_clone_changes_nothing(copy, clone):
    shutil.rmtree(clone / "rby1-xr-teleop/tests")
    commit(clone)
    with pytest.raises(SystemExit, match="rby1-xr-teleop/tests does not exist"):
        update(clone, "HEAD", copy)
    assert differences(copy) == []
