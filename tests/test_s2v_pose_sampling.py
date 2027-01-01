from unittest.mock import patch

import pytest

from wan.speech2video import WanS2V


def sample_frames(fps, total_frames, n_frames, reverse=True):
    with patch("wan.speech2video.VideoReader") as reader:
        video = reader.return_value
        video.get_avg_fps.return_value = fps
        video.__len__.return_value = total_frames
        sampler = WanS2V.__new__(WanS2V)
        sampler.read_last_n_frames(
            "pose.mp4", n_frames=n_frames, target_fps=16, reverse=reverse
        )
        return video.get_batch.call_args.args[0]


@pytest.mark.parametrize("fps", [8, 16, 24, 30000 / 1001, 30, 32])
def test_pose_video_covers_five_seconds(fps):
    indices = sample_frames(fps, total_frames=round(5 * fps), n_frames=80)
    assert len(indices) == 80
    for i, index in enumerate(indices):
        assert index / fps <= i / 16 < (index + 1) / fps


def test_short_pose_video_stops_at_its_duration():
    assert sample_frames(24, total_frames=6, n_frames=80) == [0, 1, 3, 4]


def test_sampling_from_end_keeps_last_frame():
    assert sample_frames(24, total_frames=12, n_frames=4, reverse=False) == [
        7,
        8,
        10,
        11,
    ]


def test_missing_source_rate_keeps_sequential_frames():
    assert sample_frames(0, total_frames=6, n_frames=4) == [0, 1, 2, 3]
