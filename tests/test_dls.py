"""DL Streamer runner pieces that don't need GStreamer: command line, quoting, summary, shared core."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.config import Config, DlsConfig
from src.pipeline import EmergencyPipeline
from src.runners.dls import encoder_chain, gst_quote, pipeline_argv, summarize


def cfg(**dls) -> Config:
    # Classifier off so the test needs no CLIP model; convert fixed so no GStreamer lookup.
    base = Config()
    return replace(base, classifier=replace(base.classifier, enabled=False),
                   dls=DlsConfig(convert="videoconvert", **dls))


def argv(c: Config, video: str = "/in/clip.mp4") -> list[str]:
    return pipeline_argv(c, "openh264enc", Path(video), Path("/out/clip_annotated.mp4"),
                         {"config": "config.yaml", "video": video})


def elements(args: list[str]) -> list[str]:
    """First token after each '!' (plus the first element)."""
    toks = args[2:]
    return [toks[0]] + [toks[i + 1] for i, t in enumerate(toks) if t == "!"]


def test_pipeline_order_with_our_tracker() -> None:
    args = argv(cfg())
    assert "dec.video_0" in args
    els = elements(args)
    assert els[:5] == ["filesrc", "decodebin3", "queue", "gvadetect", "queue"]
    assert "gvatrack" not in els
    assert els.index("gvapython") < els.index("gvafpscounter") < els.index("openh264enc")
    assert els[-2:] == ["mp4mux", "filesink"]


def test_gvatrack_is_inserted_when_selected() -> None:
    els = elements(argv(cfg(tracker="gvatrack")))
    assert els.index("gvadetect") < els.index("gvatrack") < els.index("gvapython")


def test_paths_with_spaces_and_quotes_stay_one_token() -> None:
    video = '/in/my "odd" clip (1).mp4'
    args = argv(cfg(), video)
    loc = next(a for a in args if a.startswith("location=") and "odd" in a)
    assert loc == 'location="/in/my \\"odd\\" clip (1).mp4"'
    kw = next(a for a in args if a.startswith("kwarg="))
    inner = kw[len('kwarg="'):-1].replace('\\"', '"').replace("\\\\", "\\")
    assert json.loads(inner)["video"] == video


def test_gst_quote_escapes_backslashes() -> None:
    assert gst_quote('a\\b"c') == '"a\\\\b\\"c"'


def test_encoder_chains() -> None:
    assert encoder_chain("vah264enc", 8000).endswith("h264parse")
    assert "bitrate=8000000" in encoder_chain("openh264enc", 8000)


def test_summarize(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    rows = [False, False, True, True, False]
    p.write_text("".join(json.dumps({"emergency_active": a, "vehicles": []}) + "\n" for a in rows))
    assert summarize(p, 10.0) == "frames=5 alert_frames=2 first_alert_frame=2 (0.20 s)"


def test_shared_core_counts_and_gvatrack_path() -> None:
    pipe = EmergencyPipeline(cfg(), 30.0, (640, 360))
    frame = np.zeros((360, 640, 3), np.uint8)
    pipe.step(frame, [(100, 100, 300, 250)])        # detector frame -> our tracker
    pipe.step(frame, None)                          # skipped frame -> Kalman prediction
    r = pipe.step(frame, tracked=([(100, 100, 300, 250)], [7]))  # gvatrack ids used as-is
    assert [v.track_id for v in r.all_tracks] == [7]
    assert pipe.frame_idx == 3 and pipe.alert_frames == 0 and pipe.first_alert is None
    pipe.close()


# --- live audio branch -------------------------------------------------------------------

def test_audio_branch_is_a_second_decodebin_output() -> None:
    from src.runners.dls import audio_branch

    c = cfg()
    args = pipeline_argv(c, "openh264enc", Path("/in/clip.mp4"), Path("/out/x.mp4"), {},
                         audio_branch(c, Path("/tmp/proc.json"), Path("config.yaml")))
    assert args.index("dec.video_0") < args.index("dec.audio_0")
    audio = args[args.index("dec.audio_0"):]
    assert "gvaaudiodetect" in audio and "16000" in " ".join(audio)
    assert any(a.endswith("gva_audio_callback.py") for a in audio)
    assert "dec.audio_0" not in argv(c)  # no audio branch unless asked for


def test_siren_model_proc_lists_only_siren_classes() -> None:
    from src.runners.dls import siren_model_proc

    c = Config()
    labels = siren_model_proc(c)["output_postproc"][0]["labels"]
    assert [lab["label"] for lab in labels] == list(c.siren.classes)
    assert all(isinstance(lab["index"], int) for lab in labels)


def test_live_siren_never_uses_future_audio() -> None:
    from src.audio.live import LiveSiren
    from src.config import SirenConfig

    board = LiveSiren()
    board.configure(SirenConfig(on_threshold=0.25, off_threshold=0.12, hold_s=0.0))
    assert not board.heard_at(5.0)                # nothing published yet
    board.publish(1.0, 0.05)
    board.publish(1.5, 0.9)                       # siren from the window ending at 1.5 s
    assert not board.heard_at(1.4)                # a frame at 1.4 s can't know about it
    assert board.heard_at(1.5) and board.heard_at(3.0)
    assert board.publish(1.5, 0.0)                # repeated window ignored, still heard
    board.publish(2.0, 0.0)
    assert not board.heard_at(2.0)


def test_pipeline_reads_live_siren_source() -> None:
    class Always:
        def heard_at(self, t: float) -> bool:
            return t > 0.05

    pipe = EmergencyPipeline(cfg(), 30.0, (640, 360), siren=Always())
    frame = np.zeros((360, 640, 3), np.uint8)
    results = [pipe.step(frame, []) for _ in range(3)]
    assert [r.siren for r in results] == [False, True, True]
    assert pipe.siren_status.startswith("siren: on")
