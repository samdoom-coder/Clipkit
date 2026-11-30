import argparse
from types import SimpleNamespace

import pytest

from clipkit.cli import _pair_arg, _resolve_clip_arg
from clipkit.util import parse_track_pair


def _workspace(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    return SimpleNamespace(root=tmp_path, clips_dir=clips)


def test_resolve_clip_accepts_a_clip_id(tmp_path):
    ws = _workspace(tmp_path)
    target = ws.clips_dir / "clip_002.mp4"
    target.write_bytes(b"x")
    assert _resolve_clip_arg(ws, "clip_002") == target


def test_resolve_clip_accepts_a_workspace_relative_path(tmp_path):
    ws = _workspace(tmp_path)
    target = ws.clips_dir / "clip_002.mp4"
    target.write_bytes(b"x")
    assert _resolve_clip_arg(ws, "clips/clip_002.mp4") == target


def test_pair_arg_parses_two_track_ids():
    assert parse_track_pair("7, 8") == (7, 8)
    assert _pair_arg("7,8") == (7, 8)


@pytest.mark.parametrize("value", ["7", "7,8,9", "a,8", "7,7", "-1,8"])
def test_pair_arg_rejects_invalid_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        _pair_arg(value)
