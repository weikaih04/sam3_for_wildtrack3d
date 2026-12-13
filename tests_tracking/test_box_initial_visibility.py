from types import SimpleNamespace
from unittest.mock import patch
import torch
import pytest
from training.dataset.box_vos_dataset import retain_initial_visible_objects,InitialBoxVOSDataset


def clip(initial,later):
    def frame(visible):
        return SimpleNamespace(objects=[SimpleNamespace(object_id=i,segment=torch.tensor([[v]],dtype=torch.bool)) for i,v in zip([17,32],visible)])
    return SimpleNamespace(video_id=7,frames=[frame(initial),frame(later)])


def test_prunes_post_resize_invisible_id_in_every_frame_without_renumbering():
    c=clip([True,False],[False,True])
    assert retain_initial_visible_objects(c)
    assert [[o.object_id for o in f.objects] for f in c.frames]==[[17],[17]]
    assert not c.frames[1].objects[0].segment.any() # retained object's later absence is a target


def test_all_invisible_returns_false_without_fabricating_box():
    c=clip([False,False],[True,True])
    assert not retain_initial_visible_objects(c)


def test_training_resamples_all_invisible_clip():
    d=object.__new__(InitialBoxVOSDataset);d.training=True;d.video_dataset=[0,1]
    good=clip([False,True],[True,False])
    with patch('training.dataset.vos_dataset.VOSDataset._get_datapoint',side_effect=[clip([False,False],[True,True]),good]) as get:
        result=d._get_datapoint(0)
    assert get.call_count==2 and result is good
    assert result.frames[1].objects[0].object_id==32


def test_evaluation_does_not_silently_resample():
    d=object.__new__(InitialBoxVOSDataset);d.training=False
    with patch('training.dataset.vos_dataset.VOSDataset._get_datapoint',return_value=clip([False,False],[True,True])):
        with pytest.raises(ValueError,match='No visible initial'):d._get_datapoint(0)
