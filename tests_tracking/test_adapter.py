import numpy as np
import torch
from hydra import initialize_config_module, compose
from training.model.sam3_multiplex_train import _SAM2ToSAM3InputAdapter, _split_single_video
from training.utils.data_utils import BatchedVideoDatapoint, BatchedVideoMetaData
from training.loss_fns import MultiStepMultiMasksAndIous, CORE_LOSS_KEY


def test_batch_split_and_admission_preserve_gt():
    t, o = 2, 3
    mapping = torch.zeros(t, o, 2, dtype=torch.long)
    mapping[:, :, 0] = torch.arange(t)[:, None]
    mapping[:, 2, 1] = 1
    batch = BatchedVideoDatapoint(
        img_batch=torch.zeros(t, 2, 3, 4, 4), masks=torch.ones(t, o, 4, 4, dtype=torch.bool),
        obj_to_frame_idx=mapping,
        metadata=BatchedVideoMetaData(unique_objects_identifier=torch.zeros(t,o,3,dtype=torch.long),
            frame_orig_size=torch.full((t,o,2),4),batch_size=[t]), dict_key='all',batch_size=[t])
    one = _split_single_video(batch, 0)
    assert one.masks.shape[1] == 2
    other = _split_single_video(batch, 1)
    assert other.masks.shape[1] == 1
    assert other.obj_to_frame_idx[:,:,1].sum() == 0
    adapted = _SAM2ToSAM3InputAdapter(one)
    original = one.masks.clone()
    adapted.prepare_object_admission(init_cond_frames=[0], start_frame_idx=0,
        prob_all=0.,ratio=1.,random_count=True,rng=np.random.default_rng(1))
    assert len(adapted.visible_objects_per_frame[0]) == 1
    assert torch.equal(one.masks, original)
    assert len(adapted.physical_visible_objects_per_frame[0]) == 2


def test_sav_config():
    with initialize_config_module(config_module='training.configs',version_base=None):
        cfg = compose(config_name='sam3_multiplex/sam31_sav_baseline')
    ds = cfg.trainer.data.train.datasets[0].dataset.datasets[0].video_dataset
    assert ds.ann_every == 4
    assert cfg.trainer.model.freeze_image_encoder
    assert cfg.trainer.model.prob_condition_all_objects_on_init_for_train == 1.


def test_tracker_loss_backpropagates():
    loss = MultiStepMultiMasksAndIous(
        weight_dict=dict(loss_mask=20,loss_dice=1,loss_iou=1,loss_class=1),pred_obj_scores=True)
    mask = torch.randn(2,3,4,4,requires_grad=True)
    iou = torch.zeros(2,3,requires_grad=True)
    score = torch.zeros(2,1,requires_grad=True)
    target = torch.ones(1,2,4,4,dtype=torch.bool); target[:,1]=False
    out = dict(multistep_pred_multimasks_high_res=[mask],multistep_pred_ious=[iou],
               multistep_object_score_logits=[score])
    result = loss([out], target)
    result[CORE_LOSS_KEY].backward()
    for x in [mask,iou,score]:
        assert x.grad is not None and torch.isfinite(x.grad).all()
    assert score.grad[0] < 0 and score.grad[1] > 0
