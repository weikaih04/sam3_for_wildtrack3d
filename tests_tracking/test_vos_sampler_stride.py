from types import SimpleNamespace

import numpy as np

from training.dataset.vos_sampler import RandomUniformSampler


def test_random_uniform_sampler_supports_feasible_temporal_stride(monkeypatch):
    frames = [SimpleNamespace(frame_idx=i) for i in range(40)]
    video = SimpleNamespace(video_name='synthetic', frames=frames)
    loader = SimpleNamespace(load=lambda _idx: {0: np.ones((2, 2), dtype=bool)})
    sampler = RandomUniformSampler(num_frames=8, max_num_objects=1, max_frame_stride=4)
    # Force the largest stride to make the geometry of the sampled clip explicit.
    monkeypatch.setattr('training.dataset.vos_sampler.random.randint', lambda _a, _b: 4)
    monkeypatch.setattr('training.dataset.vos_sampler.random.randrange', lambda *_args: 0)
    sample = sampler.sample(video, loader)
    assert [f.frame_idx for f in sample.frames] == list(range(0, 32, 4))


def test_temporal_stride_falls_back_when_clip_is_too_short(monkeypatch):
    frames = [SimpleNamespace(frame_idx=i) for i in range(8)]
    video = SimpleNamespace(video_name='synthetic', frames=frames)
    loader = SimpleNamespace(load=lambda _idx: {0: np.ones((2, 2), dtype=bool)})
    sampler = RandomUniformSampler(num_frames=8, max_num_objects=1, max_frame_stride=4)
    monkeypatch.setattr('training.dataset.vos_sampler.random.randint', lambda _a, _b: 1)
    monkeypatch.setattr('training.dataset.vos_sampler.random.randrange', lambda *_args: 0)
    sample = sampler.sample(video, loader)
    assert [f.frame_idx for f in sample.frames] == list(range(8))
