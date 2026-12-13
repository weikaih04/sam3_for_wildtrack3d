from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training.trainer import Trainer
from training.utils.data_utils import BatchedVideoDatapoint, BatchedVideoMetaData


@pytest.mark.parametrize("num_videos", [1, 2])
def test_step_counts_videos_without_changing_loss_average(num_videos):
    num_frames = 5
    mapping = torch.zeros(num_frames, num_videos, 2, dtype=torch.long)
    mapping[:, :, 0] = torch.arange(num_frames)[:, None]
    mapping[:, :, 1] = torch.arange(num_videos)[None, :]
    batch = BatchedVideoDatapoint(
        img_batch=torch.zeros(num_frames, num_videos, 3, 2, 2),
        masks=torch.ones(num_frames, num_videos, 2, 2, dtype=torch.bool),
        obj_to_frame_idx=mapping,
        metadata=BatchedVideoMetaData(
            unique_objects_identifier=torch.zeros(num_frames, num_videos, 3, dtype=torch.long),
            frame_orig_size=torch.full((num_frames, num_videos, 2), 2),
            batch_size=[num_frames],
        ),
        dict_key="all",
        batch_size=[num_frames],
    )
    trainer = object.__new__(Trainer)
    trainer.loss = {"all": lambda prediction, target: {"core_loss": prediction.square()}}
    trainer.logging_conf = SimpleNamespace(log_scalar_frequency=1)
    trainer.logger = Mock()
    trainer.steps = {"train": 0}
    trainer.meters = {}
    predictions = torch.arange(1., num_videos + 1, requires_grad=True)
    # Exercise both the legacy single-video and per-video distillation branches.
    outputs = predictions[0] if num_videos == 1 else [
        (prediction, batch.masks[:, i:i + 1])
        for i, prediction in enumerate(predictions)
    ]
    loss_dict, sample_count, details = trainer._step(batch, lambda _: outputs, "train")
    loss = loss_dict["Losses/train_all_loss"]
    assert sample_count == num_videos
    assert sample_count != num_frames
    torch.testing.assert_close(loss, predictions.square().mean())
    torch.testing.assert_close(details["Losses/train_all_core_loss"], loss)
    loss.backward()
    torch.testing.assert_close(predictions.grad, 2 * predictions.detach() / num_videos)
