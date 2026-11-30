from clipkit.models import (
    Candidate,
    Features,
    MediaInfo,
    RenderOptions,
    Segment,
    Transcript,
    Word,
)
from clipkit.pipeline import ShotLayout, render_candidates
from clipkit.reframe import ReframePlan
from clipkit.workspace import Workspace


def _workspace(tmp_path, *, scene_changes=None):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    ws = Workspace.create(tmp_path / "ws", source)

    transcript = Transcript(
        language="en",
        segments=[
            Segment(
                start=0.0,
                end=4.0,
                text="crop shot split shot",
                words=[
                    Word(text="crop", start=0.2, end=0.6),
                    Word(text="shot", start=0.6, end=1.0),
                    Word(text="split", start=2.0, end=2.4),
                    Word(text="shot", start=2.4, end=2.8),
                ],
            )
        ],
    )
    ws.store("transcript.json", transcript.model_dump(mode="json"))
    ws.stage_begin("transcribe")
    ws.stage_done("transcribe", [ws.root / "transcript.json"])

    features = Features(duration=4.0, scene_changes=scene_changes or [])
    ws.store("features.json", features.model_dump(mode="json"))
    ws.stage_begin("features")
    ws.stage_done("features", [ws.root / "features.json"])
    return ws


def _media(ws):
    return MediaInfo(
        path=str(ws.source_path),
        duration=4.0,
        width=640,
        height=360,
        has_audio=True,
    )


def test_render_writes_split_caption_position(monkeypatch, tmp_path):
    ws = _workspace(tmp_path)
    media = _media(ws)
    monkeypatch.setattr("clipkit.pipeline.ensure_probe", lambda *a, **k: media)
    monkeypatch.setattr(
        "clipkit.pipeline.plan_reframe",
        lambda *a, **k: ReframePlan(
            layout="split",
            panel_boxes=[[0, 0, 405, 360], [235, 0, 405, 360]],
        ),
    )
    monkeypatch.setattr("clipkit.pipeline._render_single_clip", lambda *a, **k: None)
    monkeypatch.setattr("clipkit.pipeline.probe_media", lambda *a, **k: media)

    candidate = Candidate(
        id="c1", rank=1, start=0.0, end=4.0, duration=4.0, text="crop shot split shot"
    )
    results = render_candidates(
        ws,
        [candidate],
        options=RenderOptions(layout="split", captions=True, normalize_audio=False),
    )

    ass = (ws.root / results[0].ass_path).read_text(encoding="utf-8")
    assert ass.count("\\pos(540,1600)") == 4
    assert "\\pos(540,1450)" not in ass


def test_render_forwards_panel_pair_and_disables_per_shot(monkeypatch, tmp_path):
    ws = _workspace(tmp_path, scene_changes=[2.0])
    media = _media(ws)
    seen = {}

    def fake_plan_reframe(*args, **kwargs):
        seen.update(kwargs)
        return ReframePlan(
            layout="split",
            panel_boxes=[[0, 0, 405, 360], [235, 0, 405, 360]],
        )

    def fail_plan_shot_layout(*args, **kwargs):
        raise AssertionError("panel_pair must disable per-shot layout")

    monkeypatch.setattr("clipkit.pipeline.ensure_probe", lambda *a, **k: media)
    monkeypatch.setattr("clipkit.pipeline.plan_reframe", fake_plan_reframe)
    monkeypatch.setattr("clipkit.pipeline.plan_shot_layout", fail_plan_shot_layout)
    monkeypatch.setattr("clipkit.pipeline._render_single_clip", lambda *a, **k: None)
    monkeypatch.setattr("clipkit.pipeline.probe_media", lambda *a, **k: media)

    candidate = Candidate(
        id="c1", rank=1, start=0.0, end=4.0, duration=4.0, text="crop shot split shot"
    )
    results = render_candidates(
        ws,
        [candidate],
        options=RenderOptions(
            layout="auto",
            captions=True,
            normalize_audio=False,
            panel_pair=(3, 7),
        ),
    )

    assert seen["panel_pair"] == (3, 7)
    assert seen["layout"] == "split"
    assert results[0].layout == "split"
    ass = (ws.root / results[0].ass_path).read_text(encoding="utf-8")
    assert "\\pos(540,1600)" in ass


def test_render_uses_each_shot_layout_for_captions(monkeypatch, tmp_path):
    ws = _workspace(tmp_path, scene_changes=[2.0])
    media = _media(ws)
    monkeypatch.setattr("clipkit.pipeline.ensure_probe", lambda *a, **k: media)
    monkeypatch.setattr(
        "clipkit.pipeline.plan_shot_layout",
        lambda *a, **k: [
            ShotLayout(0.0, 2.0, "crop", ReframePlan(layout="center")),
            ShotLayout(
                2.0,
                4.0,
                "split",
                ReframePlan(
                    layout="split",
                    panel_boxes=[[0, 0, 405, 360], [235, 0, 405, 360]],
                ),
            ),
        ],
    )
    monkeypatch.setattr("clipkit.pipeline._render_shot_layout", lambda *a, **k: None)
    monkeypatch.setattr("clipkit.pipeline.probe_media", lambda *a, **k: media)

    candidate = Candidate(
        id="c1", rank=1, start=0.0, end=4.0, duration=4.0, text="crop shot split shot"
    )
    results = render_candidates(
        ws,
        [candidate],
        options=RenderOptions(layout="auto", captions=True, normalize_audio=False),
    )

    ass = (ws.root / results[0].ass_path).read_text(encoding="utf-8")
    assert ass.count("\\pos(540,1450)") == 2
    assert ass.count("\\pos(540,1600)") == 2
    assert results[0].layout == "per-shot"
